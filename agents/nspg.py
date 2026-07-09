from functools import partial
from typing import Optional, Sequence, Tuple, Union, Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
import time
from networks.model import Model
from networks.critics import EnsembleQ
from networks.mlp import MLP
from networks.resnet import MLPResNet
from networks.updates import ema_update
from diffusions.diffusion import DDPM, ddpm_sampler, ddim_sampler  # keep existing action sampling
from diffusions.utils import FourierFeatures, cosine_beta_schedule, vp_beta_schedule
from networks.types import InfoDict, Params, PRNGKey, Batch
from agents.base import Agent
from networks.encoders import encoder_modules

EPS = 1e-6


def mish(x):
    return x * jnp.tanh(nn.softplus(x))


# -----------------------------
# NSPG helpers: reverse sampling FROM (x_t, t) and noisy-space gradient estimate
# -----------------------------

def _predict_x0_from_eps(x_t: jnp.ndarray, eps: jnp.ndarray, alpha_hat_t: jnp.ndarray) -> jnp.ndarray:
    # x0 = (x_t - sqrt(1-a_hat)*eps) / sqrt(a_hat)
    return (x_t - jnp.sqrt(1.0 - alpha_hat_t) * eps) / (jnp.sqrt(alpha_hat_t) + EPS)


def _ddpm_reverse_step(rng: PRNGKey,
                       x_t: jnp.ndarray,
                       eps_pred: jnp.ndarray,
                       t: jnp.ndarray,
                       betas: jnp.ndarray,
                       alphas: jnp.ndarray,
                       alpha_hats: jnp.ndarray) -> Tuple[PRNGKey, jnp.ndarray]:
    """
    Standard DDPM reverse step (vectorized across batch):
      p(x_{t-1} | x_t) = N(mean, var)
    Using the model-predicted eps and implied x0 estimate.
    """
    # t shape: (B,1). Convert to (B,) int indices
    t_idx = t[:, 0].astype(jnp.int32)

    beta_t = betas[t_idx]                      # (B,)
    alpha_t = alphas[t_idx]                    # (B,)
    a_hat_t = alpha_hats[t_idx]                # (B,)
    a_hat_prev = alpha_hats[t_idx - 1]         # (B,)

    # reshape for broadcasting over action dims
    beta_t = beta_t[:, None]
    alpha_t = alpha_t[:, None]
    a_hat_t = a_hat_t[:, None]
    a_hat_prev = a_hat_prev[:, None]

    x0_hat = _predict_x0_from_eps(x_t, eps_pred, a_hat_t)

    # Posterior mean from DDPM derivation:
    # mean = (sqrt(a_hat_prev)*beta_t/(1-a_hat_t))*x0_hat + (sqrt(alpha_t)*(1-a_hat_prev)/(1-a_hat_t))*x_t
    mean = (jnp.sqrt(a_hat_prev) * beta_t / (1.0 - a_hat_t + EPS)) * x0_hat + \
           (jnp.sqrt(alpha_t) * (1.0 - a_hat_prev) / (1.0 - a_hat_t + EPS)) * x_t

    # Posterior variance:
    # var = beta_t * (1-a_hat_prev)/(1-a_hat_t)
    var = beta_t * (1.0 - a_hat_prev) / (1.0 - a_hat_t + EPS)
    std = jnp.sqrt(var + EPS)

    rng, noise_key = jax.random.split(rng)
    z = jax.random.normal(noise_key, x_t.shape)

    # If t==1 -> x_0 (no noise). Else sample.
    # Note: t in [1..T]. For t=1, produce x0 deterministically.
    is_last = (t_idx == 1)[:, None]
    x_prev = jnp.where(is_last, mean, mean + std * z)
    return rng, x_prev


def ddpm_sampler_from_xt(rng: PRNGKey,
                         model_apply_fn: Callable,
                         params: Params,
                         start_t: jnp.ndarray,            # (B,1), in [1..T]
                         observations: jnp.ndarray,       # (B, obs_dim)
                         x_t: jnp.ndarray,                # (B, act_dim), this is the *given* noisy action at step t
                         betas: jnp.ndarray,
                         alphas: jnp.ndarray,
                         alpha_hats: jnp.ndarray,
                         clip_sampler: bool = True) -> Tuple[jnp.ndarray, PRNGKey]:
    """
    Sample executed action a ~ pi(.|s, x_t, start_t) by running reverse diffusion
    starting at (x_t, start_t) down to step 0.
    This is the missing primitive DAC doesn't need, but NSPG requires.
    """
    def body_fn(carry, _):
        rng_i, x_i, t_i = carry
        safe_t_i = jnp.maximum(t_i, 1)
        # model predicts eps at this (s, x_t, t)
        eps_pred = model_apply_fn(params, observations, x_i, safe_t_i, training=False)

        rng_i, x_prev = _ddpm_reverse_step(rng_i, x_i, eps_pred, safe_t_i, betas, alphas, alpha_hats)

        # decrement t
        t_prev = (t_i - 1).astype(jnp.int32)
        t_prev = jnp.maximum(t_prev, 0)
        return (rng_i, x_prev, t_prev), None

    # Iterate exactly start_t steps (variable per batch is awkward in scan).
    # We handle this by scanning a fixed max length and masking updates past each sample's start_t.
    # Approach: run T steps but only "activate" steps while current t > 0 and <= start_t.
    # We initialize internal t_cur = start_t and run exactly start_t_max times, masking for samples with smaller start_t.
    t0 = start_t.astype(jnp.int32)
    max_steps = int(alpha_hats.shape[0] - 1)  # T
    # Build a fixed scan length and mask inside by checking t_cur > 0
    def masked_body(carry, _):
        rng_i, x_i, t_cur = carry
        do_step = (t_cur[:, 0] > 0)  # (B,)
        safe_t_cur = jnp.maximum(t_cur, 1)

        eps_pred = model_apply_fn(params, observations, x_i, safe_t_cur, training=False)
        rng_i, x_prev = _ddpm_reverse_step(rng_i, x_i, eps_pred, safe_t_cur, betas, alphas, alpha_hats)

        # apply only when do_step, else keep x as-is
        x_next = jnp.where(do_step[:, None], x_prev, x_i)
        t_next = jnp.where(do_step[:, None], t_cur - 1, t_cur)
        t_next = jnp.maximum(t_next, 0)
        return (rng_i, x_next, t_next), None

    (rng_out, x_out, _), _ = jax.lax.scan(masked_body, (rng, x_t, t0), xs=None, length=max_steps)
    a = jnp.clip(x_out, -1.0, 1.0) if clip_sampler else x_out
    return a, rng_out


def _nspg_grad_xt_q_noisy(rng: PRNGKey,
                          actor_apply_fn: Callable,
                          actor_params: Params,
                          critic_tar: Model,
                          observations: jnp.ndarray,   # (B, obs_dim)
                          x_t: jnp.ndarray,            # (B, act_dim)
                          t: jnp.ndarray,              # (B,1)
                          alpha_hats: jnp.ndarray,
                          betas: jnp.ndarray,
                          alphas: jnp.ndarray,
                          num_mc: int,
                          clip_sampler: bool) -> Tuple[PRNGKey, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Returns:
      rng, grad_xt_Q_noisy (B, act_dim), Q_noisy (B,), Q_std (B,)
    """
    B, act_dim = x_t.shape

    # Repeat (s, x_t, t) num_mc times to vectorize decoding
    obs_rep = jnp.repeat(observations, repeats=num_mc, axis=0)          # (B*K, obs_dim)
    xt_rep = jnp.repeat(x_t, repeats=num_mc, axis=0)                    # (B*K, act_dim)
    t_rep = jnp.repeat(t, repeats=num_mc, axis=0)                       # (B*K, 1)

    # For stochasticity, split rng per rollout batch (still vectorized inside sampler)
    rng, dec_key = jax.random.split(rng)

    # Sample a_i ~ pi(.|s, x_t, t) by running reverse from (x_t,t) to 0
    a_rep, _ = ddpm_sampler_from_xt(dec_key,
                                    actor_apply_fn,
                                    actor_params,
                                    t_rep,
                                    obs_rep,
                                    xt_rep,
                                    betas,
                                    alphas,
                                    alpha_hats,
                                    clip_sampler=clip_sampler)  # (B*K, act_dim)

    # Critic on executed actions only
    q_rep = critic_tar(obs_rep, a_rep).mean(axis=0)  # (B*K,)
    q = q_rep.reshape(B, num_mc)                     # (B, K)

    q_noisy = q.mean(axis=1)                         # (B,)
    q_std = q.std(axis=1)                            # (B,)

    # score: ∇_{x_t} log q_t(x_t|a) = -(x_t - sqrt(a_hat_t) a) / (1 - a_hat_t)
    t_idx = t[:, 0].astype(jnp.int32)
    a_hat_t = alpha_hats[t_idx]                      # (B,)
    sqrt_a_hat_t = jnp.sqrt(a_hat_t)[:, None]        # (B,1)
    denom = (1.0 - a_hat_t + EPS)[:, None]           # (B,1)

    a_samples = a_rep.reshape(B, num_mc, act_dim)    # (B, K, act_dim)
    xt_exp = x_t[:, None, :]                         # (B, 1, act_dim)

    score = -(xt_exp - sqrt_a_hat_t[:, None, :] * a_samples) / denom[:, None, :]  # (B,K,act_dim)

    adv = (q - q_noisy[:, None])[:, :, None]         # (B,K,1)
    grad = (adv * score).mean(axis=1)                # (B,act_dim)

    return rng, grad, q_noisy, q_std, adv


# -----------------------------
# NSPG actor update (jit)
# -----------------------------

@partial(jax.jit, static_argnames=('T', 'Q_guidance', 'use_guidance_loss', 'ema_tau', 'need_ema',
                                   'eta_min', 'eta_max', 'eta_lr', 'bc_threshold', 'action_decoder',
                                   'num_nspg_samples', 'clip_sampler'))
def jit_update_actor(rng: PRNGKey,
                     actor: Model,
                     actor_tar: Model,
                     critic_tar: Model,
                     T,
                     alpha_hats,
                     betas,
                     alphas,
                     eta,  # learnable, thus not static float
                     eta_min: float,
                     eta_max: float,
                     eta_lr,
                     bc_threshold,
                     Q_guidance: str,
                     use_guidance_loss: bool,
                     ema_tau: float,
                     need_ema: bool,
                     batch: Batch,
                     action_decoder: Callable,  # retained for interface parity; not used by NSPG guidance
                     num_nspg_samples: int,
                     guidance_strength,
                     clip_sampler: bool,
                     ) -> Tuple[PRNGKey, float, Model, Model, InfoDict]:
    rng, t_key, noise_key, dropout_key, nspg_key = jax.random.split(rng, 5)
    batch_size = batch.observations.shape[0]

    t = jax.random.randint(t_key, (batch_size,), 1, T + 1)[:, jnp.newaxis]
    eps_sample = jax.random.normal(noise_key, batch.actions.shape)

    noise_level = jnp.sqrt(1 - alpha_hats[t])  # (B,1) after indexing, broadcastable
    noisy_actions = jnp.sqrt(alpha_hats[t]) * batch.actions + noise_level * eps_sample  # x_t

    # Q normalization signal (keep same scaling convention as DAC)
    q_on_data = critic_tar(batch.observations, batch.actions)
    Q_norm = jnp.abs(q_on_data).mean()

    if use_guidance_loss:
        # NSPG guidance: ∇_{x_t} Q_noisy(s, x_t, t)
        nspg_key, g_key = jax.random.split(nspg_key)
        rng, grad_xt, q_noisy, q_std, adv = _nspg_grad_xt_q_noisy(
            g_key,
            actor.apply,
            actor.params,
            critic_tar,
            batch.observations,
            noisy_actions,
            t,
            alpha_hats,
            betas,
            alphas,
            num_mc=num_nspg_samples,
            clip_sampler=clip_sampler,
        )
        Q_grad = grad_xt #/ (Q_norm + EPS)  # (B, act_dim)
    else:
        Q_grad = jnp.zeros_like(noisy_actions)
        q_noisy = jnp.zeros((batch_size,))
        q_std = jnp.zeros((batch_size,))

    def actor_loss_fn(actor_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        pred_eps = actor.apply(actor_params,
                               batch.observations,
                               noisy_actions,
                               t,
                               rngs={'dropout': dropout_key},
                               training=True)

        bc_loss = ((pred_eps - eps_sample) ** 2).mean()

        # Keep DAC-style "soft/hard" toggles to preserve your config interface.
        # NSPG theoretically maps most cleanly to the "soft" form:
        #   eta*||eps_theta-eps||^2 + sqrt(1-a_hat_t) * <eps_theta, ∇_{x_t}Q_noisy>
        if Q_guidance == 'soft':
            guidance_loss = (noise_level * Q_grad * pred_eps).mean()
        elif Q_guidance == 'hard':
            guidance_loss = (Q_grad * pred_eps).mean()
        else:
            raise ValueError(f'For NSPG, Q_guidance={Q_guidance} is not supported. Use soft/hard.')

        actor_loss = eta * bc_loss + guidance_strength * guidance_loss

        return actor_loss, {
            'actor_loss': actor_loss,
            'bc_loss': bc_loss,
            'guidance_loss': guidance_loss,
            "guidance_strength": guidance_strength,
            'eta': eta,
            'Q_norm': Q_norm,
            'adv': jnp.abs(adv).mean(),
            'Q_noisy_mean': q_noisy.mean(),
            'Q_noisy_std': q_std.mean(),
            'Q_grad_mean': Q_grad.mean(),
            'Q_grad_abs': jnp.abs(Q_grad).mean(),
            'nspg_num_samples': num_nspg_samples,
        }

    new_actor, info = actor.apply_gradient(actor_loss_fn)

    # update eta with dual gradient ascent (keep DAC behavior)
    if eta_lr > 0 and use_guidance_loss:
        eps_new = actor(batch.observations,
                        noisy_actions,
                        t,
                        rngs={'dropout': dropout_key},
                        training=False)
        new_bc_loss = ((eps_new - eps_sample) ** 2).mean()
        eta += eta_lr * (new_bc_loss - bc_threshold).clip(-1, 1)
        eta = jnp.clip(eta, eta_min, eta_max)

    new_actor_tar = ema_update(new_actor, actor_tar, ema_tau) if need_ema else actor_tar
    return rng, eta, new_actor, new_actor_tar, info


# -----------------------------
# Critic update + action sampling remain unchanged (same as DAC)
# -----------------------------

@partial(jax.jit, static_argnames=('act_dim', 'discount', 'ema_tau', 'action_decoder', 'rho', 'temperature',
                                   'num_samples', 'clip_sampler', 'q_tar', 'maxQ'))
def _jit_update_critic(rng: PRNGKey,
                       critic: Model,
                       critic_tar: Model,
                       actor_tar: Model,
                       act_dim: int,
                       discount: float,
                       ema_tau: float,
                       action_decoder: Callable,
                       rho: float,
                       temperature: float,
                       num_samples: int,
                       clip_sampler: bool,
                       batch: Batch,
                       q_tar: str,
                       maxQ: bool
                       ):
    batch_size = batch.observations.shape[0]
    input_size = batch_size * num_samples

    next_obs = batch.next_observations.repeat(num_samples, axis=0)

    rng, key = jax.random.split(rng, 2)
    prior = jax.random.normal(key, (input_size, act_dim))
    next_actions, rng = action_decoder(rng, actor_tar.apply, actor_tar.params, next_obs, prior,
                                       temperature, clip_sampler)

    next_v = critic_tar(next_obs, next_actions).reshape(-1, batch_size, num_samples)

    if maxQ:
        next_v = next_v.max(axis=-1)
    else:
        next_v = next_v.mean(axis=-1)

    if q_tar == 'min':
        next_v = next_v.min(axis=0)
    elif q_tar == 'convex':
        next_v = rho * next_v.min(axis=0) + (1 - rho) * next_v.max(axis=0)
    elif q_tar == 'lcb':
        next_v = next_v.mean(axis=0) - rho * next_v.std(axis=0)
    elif q_tar == 'rand_convex':
        alpha_key, _ = jax.random.split(key)
        alphas_mix = jax.random.uniform(alpha_key, next_v.shape)
        alphas_mix /= (alphas_mix.sum(axis=0, keepdims=True) + EPS)
        next_v = (next_v * alphas_mix).sum(axis=0)
    else:
        raise NotImplementedError(f'Unrecognized Q-target type={q_tar}')

    target_q = batch.rewards + discount * batch.masks * next_v

    def critic_loss_fn(critic_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        qs = critic.apply(critic_params, batch.observations, batch.actions)
        critic_loss = ((qs - target_q) ** 2).mean()
        return critic_loss, {
            'critic_loss': critic_loss,
            'qs': qs.mean(),
            'qs_std': qs.std(axis=0).mean(),
        }

    new_critic, info = critic.apply_gradient(critic_loss_fn)
    new_target_critic = ema_update(new_critic, critic_tar, ema_tau)
    return rng, new_critic, new_target_critic, info


@partial(jax.jit, static_argnames=('act_model_apply_fn', 'critic_tar_apply_fn', 'action_decoder',
                                  'act_dim', 'batch_act', 'num_samples', 'temperature', 'clip_sampler'))
def _jit_sample_actions(rng: PRNGKey,
                        act_model_apply_fn: Callable,
                        act_params: Params,
                        critic_tar_apply_fn: Callable,
                        critic_tar_params: Params,
                        prior: jnp.ndarray,
                        temperature: float,
                        observations: jnp.ndarray,
                        act_dim: int,
                        action_decoder: Callable,
                        batch_act: bool,
                        num_samples: int,
                        clip_sampler: bool) -> [PRNGKey, jnp.ndarray]:
    print("before action_decoder", flush=True)
    actions, rng = action_decoder(rng, act_model_apply_fn, act_params, observations, prior, 1, clip_sampler)
    rng, key = jax.random.split(rng)
    print("before jit sample", flush=True)
    qs = critic_tar_apply_fn(critic_tar_params, observations, actions).mean(axis=0).reshape(-1, num_samples)
    if temperature <= 0:
        selected_indices = qs.argmax(axis=-1)
    else:
        qs = qs / (jnp.abs(qs) + EPS)
        selected_indices = jax.random.categorical(key, logits=qs / (EPS + temperature), axis=-1)

    actions = actions.reshape(-1, num_samples, act_dim)[jnp.arange(qs.shape[0]), selected_indices]
    if batch_act:
        return rng, actions
    return rng, actions[0]


class NSPGLearner(Agent):
    """
    NSPG: Noisy-Space Policy Gradient for Diffusion Policies in Offline RL
    - Keeps DAC-style agent interface for d4rl evaluation compatibility.
    - Main swap: actor update guidance uses ∇_{x_t} Q_noisy(s, x_t, t) via Monte Carlo,
      never differentiating critic on noisy inputs.
    """
    name = "nspg"
    model_names = ["actor", "actor_tar", "critic", "critic_tar"]

    def __init__(self,
                 observations: jnp.ndarray,
                 actions: jnp.ndarray,
                 seed: int,
                 actor_lr: Union[float, optax.Schedule] = 3e-3,
                 critic_lr: Union[float, optax.Schedule] = 3e-3,
                 hidden_dims: Sequence[int] = (256, 256, 256, 256),
                 clip_grad_norm: float = 1.,
                 dropout_rate: Optional[float] = 0,
                 layer_norm: bool = True,
                 discount: float = 0.99,
                 ema_tau: float = 0.005,
                 update_ema_every: int = 5,
                 step_start_ema: int = 1000,
                 eta: float = 1.,
                 eta_min: float = 0.001,
                 eta_max: float = 100.,
                 eta_lr: float = 0.,
                 rho: float = 1,
                 bc_threshold: float = 0.1,
                 T: int = 5,
                 ddim_step: int = 5,
                 num_q_samples: int = 10,
                 num_action_samples: int = 10,
                 # Keep the old flag to avoid breaking configs; for NSPG only "soft"/"hard" are supported here.
                 Q_guidance: str = "soft",
                 use_guidance_loss: bool = True,
                 act_with_q_guid: bool = False,   # DAC-specific sampling guidance; keep for compatibility (defaults False)
                 num_last_repeats: int = 0,
                 clip_sampler: bool = True,
                 time_dim: int = 16,
                 beta_schedule: str = 'vp',
                 lr_decay_steps: Optional[int] = 0,
                 sampler: str = "ddpm",
                 action_prior: Union[str, Callable[[PRNGKey, tuple], jnp.ndarray]] = 'normal',
                 temperature: float = 0.,
                 actor_path: str = None,
                 num_qs: int = 2,
                 q_tar: str = 'lcb',
                 maxQ: bool = False,
                 resnet: bool = False,
                 # NEW: MC samples for NSPG noisy-space gradient estimation
                 num_nspg_samples: int = 4,
                 guidance_strength: int = 10,
                 encoder: Optional[str] = None,
                 encoder_latent_dim: int = 512,
                 **kwargs,
                 ):

        rng = jax.random.PRNGKey(seed)
        rng, actor_key, critic_key = jax.random.split(rng, 3)
        act_dim = actions.shape[-1]

        time_embedding = partial(FourierFeatures, output_size=time_dim, learnable=False)
        time_processor = partial(MLP, hidden_dims=(32, 32), activations=mish, activate_final=False)

        # third = lr_decay_steps // 3

        # lr_schedule = optax.piecewise_constant_schedule(
        #     init_value=actor_lr,
        #     boundaries_and_scales={
        #         third: 1.0 / 3.0,
        #         2 * third: 1.0 / 9.0,
        #     },
        # )

        # actor_lr = lr_schedule
        # critic_lr = optax.piecewise_constant_schedule(
        #     init_value=critic_lr,
        #     boundaries_and_scales={
        #         third: 1.0 / 3.0,
        #         2 * third: 1.0 / 9.0,
        #     },
        # )


        if lr_decay_steps == 0:
           self.actor_lr = optax.constant_schedule(actor_lr)
           self.critic_lr = optax.constant_schedule(critic_lr)            
        else:
           self.actor_lr = optax.cosine_decay_schedule(actor_lr, lr_decay_steps, alpha=1e-5)
           self.critic_lr = optax.cosine_decay_schedule(critic_lr, lr_decay_steps, alpha=3e-5)

        # encoder_def = None
        # if encoder is not None:
        #     if encoder not in encoder_modules:
        #         raise ValueError(f"Unknown encoder '{encoder}'. Available: {list(encoder_modules.keys())}")
        #     encoder_cls = encoder_modules[encoder]
        #     encoder_def = partial(encoder_cls, latent_dim=encoder_latent_dim)

        encoder_module = None
        if encoder is not None:
            if encoder not in encoder_modules:
                raise ValueError(f"Unknown encoder '{encoder}'. Available: {list(encoder_modules.keys())}")
            encoder_cls = encoder_modules[encoder]
            encoder_module = encoder_cls(latent_dim=encoder_latent_dim)

        if resnet:
            noise_model = partial(
                MLPResNet,
                num_blocks=2,
                hidden_dim=hidden_dims[0],
                out_dim=act_dim,
                activations=mish,
                layer_norm=True,
                dropout_rate=dropout_rate
            )
        else:
            noise_model = partial(
                MLP,
                hidden_dims=(*hidden_dims, act_dim),
                activations=mish,
                layer_norm=layer_norm,
                dropout_rate=dropout_rate,
                activate_final=False
            )

        self.obs_ndim = observations.ndim - 1
        # actor_def = DDPM(time_embedding=time_embedding,
        #                  time_processor=time_processor,
        #                  noise_predictor=noise_model)
        actor_def = DDPM(
            time_embedding=time_embedding,
            time_processor=time_processor,
            noise_predictor=noise_model,
            encoder=encoder_module,
        )

        actor = Model.create(actor_def,
                             inputs=[actor_key, observations, actions, jnp.zeros((1, 1))],
                             optimizer=optax.adamw(learning_rate=self.actor_lr, weight_decay=1e-4),
                             clip_grad_norm=clip_grad_norm)
        actor_tar = Model.create(actor_def,
                                 inputs=[actor_key, observations, actions, jnp.zeros((1, 1))])

        #critic_def = EnsembleQ(hidden_dims=hidden_dims, activations=mish, num_qs=num_qs)
        critic_def = EnsembleQ(
            hidden_dims=hidden_dims,
            activations=mish,
            num_qs=num_qs,
            encoder=encoder_module if encoder_module is not None else None,
        )
        critic = Model.create(critic_def,
                              inputs=[critic_key, observations, actions],
                              optimizer=optax.adamw(learning_rate=self.critic_lr, weight_decay=1e-4),
                              clip_grad_norm=clip_grad_norm)
        critic_tar = Model.create(critic_def,
                                  inputs=[critic_key, observations, actions])

        self.actor = actor
        self.actor_tar = actor_tar
        self.critic = critic
        self.critic_tar = critic_tar

        if actor_path is not None:
            self.load_actor(actor_path)

        self.action_prior = action_prior
        self.sampler = sampler
        self.temperature = temperature

        # diffusion schedule
        if beta_schedule == 'cosine':
            betas = jnp.array(cosine_beta_schedule(T))
        elif beta_schedule == 'linear':
            betas = jnp.linspace(1e-4, 2e-2, T)
        elif beta_schedule == 'vp':
            betas = jnp.array(vp_beta_schedule(T))
        else:
            raise ValueError(f'Invalid beta schedule: {beta_schedule}')

        # Add beta[0]=0 so alpha_hat[0]=1, consistent with existing code.
        self.betas = jnp.concatenate([jnp.zeros((1,)), betas])
        self.alphas = 1.0 - self.betas
        self.alpha_hats = jnp.cumprod(self.alphas)
        self.sqrt_alpha_hat_T = jnp.sqrt(self.alpha_hats[-1])

        assert T >= ddim_step, f"timestep {T} should >= ddim_step {ddim_step}"
        self.T = T
        self.ddim_step = ddim_step

        self.num_q_samples = num_q_samples
        self.num_action_samples = num_action_samples
        self.num_last_repeats = num_last_repeats
        self.act_with_q_guid = act_with_q_guid  # kept for compatibility; NSPG doesn’t require it
        self.act_dim = act_dim
        self.clip_sampler = clip_sampler
        self.discount = discount
        self.ema_tau = ema_tau
        self.update_ema_every = update_ema_every
        self.step_start_ema = step_start_ema
        self.q_tar = q_tar
        self.maxQ = maxQ

        self.eta = jnp.array(eta)
        self.eta_min, self.eta_max = eta_min, eta_max
        self.eta_lr = eta_lr
        self.rho = rho
        self.bc_threshold = bc_threshold
        self.Q_guidance = Q_guidance
        self.use_guidance_loss = use_guidance_loss

        self.num_nspg_samples = num_nspg_samples
        self.guidance_strength = guidance_strength
        
        self.rng = rng
        self._n_training_steps = 0
        

    def load_actor(self, actor_path):
        self.actor = self.actor.load(actor_path)
        self.actor_tar = self.actor_tar.load(actor_path)
        print(f"Successfully load pre-trained dbc from {actor_path}")

    def action_decoder(self, key: PRNGKey, model_apply_fn: Callable, params: Params, obs: jnp.array, prior: jnp.array,
                       temperature: float, clip_sampler: bool):
        # Keep DAC's action decoding pathways for evaluation comparability.
        if self.sampler == 'ddim':
            return ddim_sampler(key, model_apply_fn, params, self.T, obs, self.alphas,
                                self.alpha_hats, temperature, self.num_last_repeats, clip_sampler, prior,
                                self.ddim_step)
        elif self.sampler == 'ddpm':
            print("obs shape in action_decoder:", obs.shape, flush=True)
            print("prior shape in action_decoder:", prior.shape, flush=True)
            return ddpm_sampler(key, model_apply_fn, params, self.T, obs, self.alphas,
                                self.alpha_hats, temperature, self.num_last_repeats, clip_sampler, prior)
        else:
            raise ValueError(f"{self.sampler} not in ['ddpm', 'ddim'] for NSPG")

    def update(self, batch: Batch) -> InfoDict:
        info = {}

        actor_need_ema = ((self._n_training_steps % self.update_ema_every == 0) and
                          (self._n_training_steps > self.step_start_ema))
        
        for _ in range(1):
            # Critic update unchanged
            self.rng, self.critic, self.critic_tar, q_info = _jit_update_critic(
                self.rng,
                self.critic,
                self.critic_tar,
                self.actor_tar,
                self.act_dim,
                self.discount,
                self.ema_tau,
                self.action_decoder,
                self.rho,
                1,  # diffusion noise scale
                self.num_q_samples,
                self.clip_sampler,
                batch,
                self.q_tar,
                self.maxQ
            )
        q_info.update({"critic_lr": float(self.critic_lr(self._n_training_steps))})
        info.update(q_info)

        #step_start_t = time.time()
        # Actor update: NSPG guidance
        self.rng, self.eta, self.actor, self.actor_tar, act_info = jit_update_actor(
            self.rng,
            self.actor,
            self.actor_tar,
            self.critic_tar,
            self.T,
            self.alpha_hats,
            self.betas,
            self.alphas,
            self.eta,
            self.eta_min,
            self.eta_max,
            self.eta_lr,
            self.bc_threshold,
            self.Q_guidance,
            self.use_guidance_loss,
            self.ema_tau,
            actor_need_ema,
            batch,
            self.action_decoder,     # kept to preserve signature; NSPG guidance uses ddpm_sampler_from_xt internally
            self.num_nspg_samples,
            self.guidance_strength,
            self.clip_sampler,
        )
        # Force completion before reading the clock
        #jax.block_until_ready(act_info["actor_loss"])
        #act_info.update({"PerStep": jnp.float32((time.time() - step_start_t) * 1000)})

        act_info.update({"actor_lr": float(self.actor_lr(self._n_training_steps))})
        info.update(act_info)

        

        self._n_training_steps += 1
        return info

    # def sample_actions(self,
    #                    observations: jnp.ndarray,
    #                    temperature=None,
    #                    batch_act=False,
    #                    prior_fn: Callable = None) -> jnp.ndarray:
    #     # Keep DAC semantics for action sampling + selection across num_action_samples
    #     if len(observations.shape) == 1:
    #         observations = observations[jnp.newaxis, :]

    #     observations = jax.device_put(observations)
    #     observations = observations.repeat(self.num_action_samples, axis=0)

    #     self.rng, key = jax.random.split(self.rng)
    #     if self.action_prior == 'zeros':
    #         prior = jnp.zeros((observations.shape[0], self.act_dim))
    #     elif self.action_prior == 'normal':
    #         prior = jax.random.normal(key, (observations.shape[0], self.act_dim))
    #     elif callable(self.action_prior):
    #         prior = self.action_prior(key, (observations.shape[0], self.act_dim))
    #     else:
    #         raise NotImplementedError(f"self.action_prior={self.action_prior} not implemented")

    #     self.rng, action = _jit_sample_actions(
    #         self.rng,
    #         self.actor.apply,
    #         self.actor.params,
    #         self.critic_tar.apply,
    #         self.critic_tar.params,
    #         prior,
    #         self.temperature if temperature is None else temperature,
    #         observations,
    #         self.act_dim,
    #         self.action_decoder,
    #         batch_act=batch_act,
    #         num_samples=self.num_action_samples,
    #         clip_sampler=self.clip_sampler
    #     )
    #     return action

    def sample_actions(self,
                   observations: jnp.ndarray,
                   temperature=None,
                   batch_act=False,
                   prior_fn: Callable = None) -> jnp.ndarray:
        observations = jnp.asarray(observations)

        # Add batch dim for a single observation, including images
        if observations.ndim == self.obs_ndim:
            observations = observations[jnp.newaxis, ...]

        observations = jax.device_put(observations)
        observations = jnp.repeat(observations, self.num_action_samples, axis=0)

        self.rng, key = jax.random.split(self.rng)
        if self.action_prior == 'zeros':
            prior = jnp.zeros((observations.shape[0], self.act_dim))
        elif self.action_prior == 'normal':
            prior = jax.random.normal(key, (observations.shape[0], self.act_dim))
        elif callable(self.action_prior):
            prior = self.action_prior(key, (observations.shape[0], self.act_dim))
        else:
            raise NotImplementedError(f"self.action_prior={self.action_prior} not implemented")

        self.rng, action = _jit_sample_actions(
            self.rng,
            self.actor.apply,
            self.actor.params,
            self.critic_tar.apply,
            self.critic_tar.params,
            prior,
            self.temperature if temperature is None else temperature,
            observations,
            self.act_dim,
            self.action_decoder,
            batch_act=batch_act,
            num_samples=self.num_action_samples,
            clip_sampler=self.clip_sampler
        )
        return action
