from functools import partial
from typing import Optional, Sequence, Tuple, Union, Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from agents.base import Agent
from networks.model import Model
from networks.critics import EnsembleQ
from networks.mlp import MLP
from networks.resnet import MLPResNet
from networks.updates import ema_update
from networks.encoders import encoder_modules
from networks.types import InfoDict, Params, PRNGKey, Batch

EPS = 1e-6


def mish(x):
    return x * jnp.tanh(nn.softplus(x))


class FlowVectorField(nn.Module):
    """
    v(s, x_t, t) -> R^{action_dim}
    If encoder is provided, observations are encoded first.
    """
    hidden_dims: Sequence[int]
    action_dim: int
    activations: Callable[[jnp.ndarray], jnp.ndarray] = mish
    layer_norm: bool = False
    dropout_rate: Optional[float] = None
    encoder: Optional[nn.Module] = None

    @nn.compact
    def __call__(self,
                 observations: jnp.ndarray,
                 actions_or_noises: jnp.ndarray,
                 time: jnp.ndarray,
                 training: bool = False) -> jnp.ndarray:
        obs = observations
        if self.encoder is not None:
            obs = self.encoder(obs)

        inputs = jnp.concatenate([obs, actions_or_noises, time], axis=-1)
        return MLP(
            (*self.hidden_dims, self.action_dim),
            activations=self.activations,
            layer_norm=self.layer_norm,
            dropout_rate=self.dropout_rate,
            activate_final=False,
        )(inputs, training=training)


class OneStepFlowPolicy(nn.Module):
    """
    mu(s, z) -> action
    If encoder is provided, observations are encoded first.
    """
    hidden_dims: Sequence[int]
    action_dim: int
    activations: Callable[[jnp.ndarray], jnp.ndarray] = mish
    layer_norm: bool = False
    dropout_rate: Optional[float] = None
    encoder: Optional[nn.Module] = None

    @nn.compact
    def __call__(self,
                 observations: jnp.ndarray,
                 noises: jnp.ndarray,
                 training: bool = False) -> jnp.ndarray:
        obs = observations
        if self.encoder is not None:
            obs = self.encoder(obs)

        inputs = jnp.concatenate([obs, noises], axis=-1)
        return MLP(
            (*self.hidden_dims, self.action_dim),
            activations=self.activations,
            layer_norm=self.layer_norm,
            dropout_rate=self.dropout_rate,
            activate_final=False,
        )(inputs, training=training)


@partial(jax.jit, static_argnames=("flow_steps", "clip_sampler"))
def _jit_compute_flow_actions(actor_bc_flow: Model,
                              observations: jnp.ndarray,
                              noises: jnp.ndarray,
                              flow_steps: int,
                              clip_sampler: bool) -> jnp.ndarray:
    actions = noises
    batch_size = actions.shape[0]

    for i in range(flow_steps):
        t = jnp.full((batch_size, 1), i / flow_steps)
        vels = actor_bc_flow(observations, actions, t, training=False)
        actions = actions + vels / flow_steps

    if clip_sampler:
        actions = jnp.clip(actions, -1.0, 1.0)
    return actions


@partial(jax.jit, static_argnames=("flow_steps", "clip_sampler"))
def _jit_update_critic(rng: PRNGKey,
                       critic: Model,
                       critic_tar: Model,
                       actor_onestep_flow: Model,
                       discount: float,
                       tau: float,
                       batch: Batch,
                       flow_steps: int,
                       clip_sampler: bool):
    del flow_steps  # not used in critic update, kept for interface symmetry
    rng, noise_key = jax.random.split(rng)
    noises = jax.random.normal(noise_key, batch.actions.shape)
    next_actions = actor_onestep_flow(batch.next_observations, noises, training=False)
    if clip_sampler:
        next_actions = jnp.clip(next_actions, -1.0, 1.0)

    next_qs = critic_tar(batch.next_observations, next_actions)
    next_q = next_qs.mean(axis=0)
    target_q = batch.rewards + discount * batch.masks * next_q

    def critic_loss_fn(critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        qs = critic.apply(critic_params, batch.observations, batch.actions)
        critic_loss = jnp.square(qs - target_q).mean()
        return critic_loss, {
            "critic_loss": critic_loss,
            "q_mean": qs.mean(),
            "q_max": qs.max(),
            "q_min": qs.min(),
        }

    new_critic, info = critic.apply_gradient(critic_loss_fn)
    new_critic_tar = ema_update(new_critic, critic_tar, tau)
    return rng, new_critic, new_critic_tar, info


@partial(jax.jit, static_argnames=("flow_steps", "clip_sampler"))
def _jit_update_actor_bc_flow(rng: PRNGKey,
                              actor_bc_flow: Model,
                              batch: Batch,
                              flow_steps: int,
                              clip_sampler: bool):
    del flow_steps, clip_sampler
    rng, x_rng, t_rng, drop_key = jax.random.split(rng, 4)
    batch_size, action_dim = batch.actions.shape

    x0 = jax.random.normal(x_rng, (batch_size, action_dim))
    x1 = batch.actions
    t = jax.random.uniform(t_rng, (batch_size, 1))
    xt = (1.0 - t) * x0 + t * x1
    vel = x1 - x0

    def actor_loss_fn(actor_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        pred = actor_bc_flow.apply(
            actor_params,
            batch.observations,
            xt,
            t,
            rngs={"dropout": drop_key},
            training=True,
        )
        bc_flow_loss = jnp.mean((pred - vel) ** 2)
        return bc_flow_loss, {"bc_flow_loss": bc_flow_loss}

    new_actor_bc_flow, info = actor_bc_flow.apply_gradient(actor_loss_fn)
    return rng, new_actor_bc_flow, info


@partial(jax.jit, static_argnames=("flow_steps", "clip_sampler", "normalize_q_loss"))
def _jit_update_actor_onestep(rng: PRNGKey,
                              actor_onestep_flow: Model,
                              actor_bc_flow: Model,
                              critic: Model,
                              batch: Batch,
                              alpha: float,
                              flow_steps: int,
                              clip_sampler: bool,
                              normalize_q_loss: bool):
    rng, noise_rng, drop_key = jax.random.split(rng, 3)
    noises = jax.random.normal(noise_rng, batch.actions.shape)
    target_flow_actions = _jit_compute_flow_actions(
        actor_bc_flow,
        batch.observations,
        noises,
        flow_steps,
        clip_sampler,
    )

    def actor_loss_fn(actor_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        actor_actions = actor_onestep_flow.apply(
            actor_params,
            batch.observations,
            noises,
            rngs={"dropout": drop_key},
            training=True,
        )
        distill_loss = jnp.mean((actor_actions - target_flow_actions) ** 2)

        actor_actions = jnp.clip(actor_actions, -1.0, 1.0) if clip_sampler else actor_actions
        qs = critic(batch.observations, actor_actions)
        q = jnp.mean(qs, axis=0)
        q_loss = -q.mean()
        if normalize_q_loss:
            lam = jax.lax.stop_gradient(1.0 / (jnp.abs(q).mean() + EPS))
            q_loss = lam * q_loss

        actor_loss = alpha * distill_loss + q_loss
        mse = jnp.mean((actor_actions - batch.actions) ** 2)
        return actor_loss, {
            "actor_loss": actor_loss,
            "distill_loss": distill_loss,
            "q_loss": q_loss,
            "q": q.mean(),
            "mse": mse,
        }

    new_actor_onestep_flow, info = actor_onestep_flow.apply_gradient(actor_loss_fn)
    return rng, new_actor_onestep_flow, info


class FQLLearner(Agent):
    """
    FQL adapter with the same interface as NSPG:
      - __init__(observations, actions, **config)
      - update(batch)
      - sample_actions(observations, temperature=None, batch_act=False, prior_fn=None)

    It plugs into your current trainer and replay/eval code.
    """
    name = "fql"
    model_names = ["actor_bc_flow", "actor_onestep_flow", "critic", "critic_tar"]

    def __init__(self,
                 observations: jnp.ndarray,
                 actions: jnp.ndarray,
                 seed: int,
                 lr: Union[float, optax.Schedule] = 3e-4,
                 batch_size: int = 256,
                 actor_hidden_dims: Sequence[int] = (512, 512, 512, 512),
                 value_hidden_dims: Sequence[int] = (512, 512, 512, 512),
                 hidden_dims: Optional[Sequence[int]] = None,
                 layer_norm: bool = True,
                 actor_layer_norm: bool = False,
                 discount: float = 0.99,
                 tau: float = 0.005,
                 alpha: float = 10.0,
                 flow_steps: int = 10,
                 normalize_q_loss: bool = False,
                 encoder: Optional[str] = None,
                 encoder_latent_dim: int = 512,
                 dropout_rate: Optional[float] = None,
                 clip_grad_norm: float = 1.0,
                 clip_sampler: bool = True,
                 actor_path: Optional[str] = None,
                 num_qs: int = 2,
                 resnet: bool = False,
                 temperature: float = 0.0,
                 **kwargs):
        del batch_size, hidden_dims, kwargs

        rng = jax.random.PRNGKey(seed)
        rng, actor_bc_key, actor_onestep_key, critic_key = jax.random.split(rng, 4)

        self.obs_ndim = observations.ndim - 1
        self.act_dim = actions.shape[-1]
        self.discount = discount
        self.tau = tau
        self.alpha = alpha
        self.flow_steps = flow_steps
        self.normalize_q_loss = normalize_q_loss
        self.clip_sampler = clip_sampler
        self.temperature = temperature

        actor_encoder = None
        critic_encoder = None
        if encoder is not None:
            if encoder not in encoder_modules:
                raise ValueError(f"Unknown encoder '{encoder}'. Available: {list(encoder_modules.keys())}")
            encoder_cls = encoder_modules[encoder]
            actor_encoder = encoder_cls(latent_dim=encoder_latent_dim)
            critic_encoder = encoder_cls(latent_dim=encoder_latent_dim)

        if resnet:
            actor_hidden_dims = (actor_hidden_dims[0],)
            actor_backbone = partial(
                MLPResNet,
                num_blocks=2,
                hidden_dim=actor_hidden_dims[0],
                out_dim=self.act_dim,
                activations=mish,
                layer_norm=True,
                dropout_rate=dropout_rate,
            )
            # ResNet path not used directly below; kept for future extension.
            del actor_backbone

        actor_bc_flow_def = FlowVectorField(
            hidden_dims=actor_hidden_dims,
            action_dim=self.act_dim,
            activations=mish,
            layer_norm=actor_layer_norm,
            dropout_rate=dropout_rate,
            encoder=actor_encoder,
        )
        actor_onestep_flow_def = OneStepFlowPolicy(
            hidden_dims=actor_hidden_dims,
            action_dim=self.act_dim,
            activations=mish,
            layer_norm=actor_layer_norm,
            dropout_rate=dropout_rate,
            encoder=actor_encoder,
        )
        critic_def = EnsembleQ(
            hidden_dims=value_hidden_dims,
            activations=mish,
            layer_norm=layer_norm,
            dropout_rate=dropout_rate,
            num_qs=num_qs,
            encoder=critic_encoder,
        )

        tx = optax.adamw(learning_rate=lr, weight_decay=1e-4)

        self.actor_bc_flow = Model.create(
            actor_bc_flow_def,
            inputs=[actor_bc_key, observations, actions, jnp.zeros((1, 1))],
            optimizer=tx,
            clip_grad_norm=clip_grad_norm,
        )
        self.actor_onestep_flow = Model.create(
            actor_onestep_flow_def,
            inputs=[actor_onestep_key, observations, actions],
            optimizer=tx,
            clip_grad_norm=clip_grad_norm,
        )
        self.critic = Model.create(
            critic_def,
            inputs=[critic_key, observations, actions],
            optimizer=tx,
            clip_grad_norm=clip_grad_norm,
        )
        self.critic_tar = Model.create(
            critic_def,
            inputs=[critic_key, observations, actions],
        )

        if actor_path is not None:
            self.load_actor(actor_path)

        self.rng = rng
        self._n_training_steps = 0

    def load_actor(self, actor_path):
        self.actor_bc_flow = self.actor_bc_flow.load(actor_path)
        self.actor_onestep_flow = self.actor_onestep_flow.load(actor_path)
        print(f"Successfully loaded FQL actor weights from {actor_path}")

    def update(self, batch: Batch) -> InfoDict:
        info = {}

        self.rng, self.critic, self.critic_tar, critic_info = _jit_update_critic(
            self.rng,
            self.critic,
            self.critic_tar,
            self.actor_onestep_flow,
            self.discount,
            self.tau,
            batch,
            self.flow_steps,
            self.clip_sampler,
        )
        info.update(critic_info)

        self.rng, self.actor_bc_flow, bc_info = _jit_update_actor_bc_flow(
            self.rng,
            self.actor_bc_flow,
            batch,
            self.flow_steps,
            self.clip_sampler,
        )
        info.update(bc_info)

        self.rng, self.actor_onestep_flow, actor_info = _jit_update_actor_onestep(
            self.rng,
            self.actor_onestep_flow,
            self.actor_bc_flow,
            self.critic,
            batch,
            self.alpha,
            self.flow_steps,
            self.clip_sampler,
            self.normalize_q_loss,
        )
        info.update(actor_info)

        self._n_training_steps += 1
        return info

    def sample_actions(self,
                       observations: jnp.ndarray,
                       temperature=None,
                       batch_act=False,
                       prior_fn: Callable = None) -> jnp.ndarray:
        del temperature
        observations = jnp.asarray(observations)
        if observations.ndim == self.obs_ndim:
            observations = observations[jnp.newaxis, ...]

        self.rng, noise_key = jax.random.split(self.rng)
        if prior_fn is not None:
            noises = prior_fn(noise_key, (observations.shape[0], self.act_dim))
        else:
            noises = jax.random.normal(noise_key, (observations.shape[0], self.act_dim))

        actions = self.actor_onestep_flow(observations, noises, training=False)
        if self.clip_sampler:
            actions = jnp.clip(actions, -1.0, 1.0)

        if batch_act:
            return actions
        return actions[0]
