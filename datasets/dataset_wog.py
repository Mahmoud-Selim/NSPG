from functools import partial
from typing import Tuple, Union, Optional

import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from utils import sample_n_k
from networks.types import Batch


def compute_returns(traj):
    episode_return = 0
    for _, _, rew, _, _, _ in traj:
        episode_return += rew
    return episode_return


def split_into_trajectories(observations, actions, rewards, masks, dones_float,
                            next_observations):
    trajs = [[]]
    returns = []
    episode_return = 0

    for i in tqdm(range(len(observations)), desc='split to trajectories'):
        trajs[-1].append((observations[i], actions[i], rewards[i], masks[i],
                          dones_float[i], next_observations[i]))
        episode_return += rewards[i]
        if dones_float[i] == 1.0 and i + 1 < len(observations):
            trajs.append([])
            returns.append(episode_return)
            episode_return = 0

    if len(trajs[-1]) > 0:
        returns.append(episode_return)

    return trajs, returns


def merge_trajectories(trajs):
    observations = []
    actions = []
    rewards = []
    masks = []
    dones_float = []
    next_observations = []

    for traj in trajs:
        for (obs, act, rew, mask, done, next_obs) in traj:
            observations.append(obs)
            actions.append(act)
            rewards.append(rew)
            masks.append(mask)
            dones_float.append(done)
            next_observations.append(next_obs)

    return np.stack(observations), np.stack(actions), np.stack(
        rewards), np.stack(masks), np.stack(dones_float), np.stack(
        next_observations)


@partial(jax.jit, static_argnames=('padding',))
def random_crop(img, crop_from, padding):
    padded_img = jnp.pad(img, ((padding, padding), (padding, padding), (0, 0)), mode='edge')
    return jax.lax.dynamic_slice(padded_img, crop_from, img.shape)


@partial(jax.jit, static_argnames=('padding',))
def batched_random_crop(imgs, crop_froms, padding):
    return jax.vmap(random_crop, (0, 0, None))(imgs, crop_froms, padding)


class Dataset(object):
    """
    mask = 1 - terminal, which is used for Q <- r + mask*(discount*Q_next)
    """

    def __init__(self,
                 observations: np.ndarray,
                 actions: np.ndarray,
                 rewards: np.ndarray,
                 masks: np.ndarray,
                 dones_float: np.ndarray,
                 next_observations: np.ndarray,
                 size: int,
                 scanning: bool = False,
                 frame_stack: Optional[int] = None,
                 p_aug: Optional[float] = None,
                 seed: Optional[int] = None,
                 rng: Optional[np.random.Generator] = None):
        self.observations = observations
        self.actions = actions
        self.rewards = rewards
        self.masks = masks
        self.dones_float = dones_float
        self.next_observations = next_observations
        self.size = size
        self.rng = rng if rng is not None else np.random.default_rng(seed)

        self.scanning = scanning

        self.frame_stack = frame_stack
        self.p_aug = p_aug

        self._refresh_episode_boundaries()
        self._reset_scanning_order()

    def _refresh_episode_boundaries(self) -> None:
        self.terminal_locs = np.nonzero(self.dones_float > 0)[0]
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1]) if len(self.terminal_locs) > 0 else np.array([0])

    def _reset_scanning_order(self) -> None:
        if self.scanning:
            self.scanning_indices = np.arange(self.size)
            self.rng.shuffle(self.scanning_indices)
            self.batch_idx = 0

    @classmethod
    def from_dict(cls,
                  data: dict,
                  scanning: bool = False,
                  frame_stack: Optional[int] = None,
                  p_aug: Optional[float] = None,
                  seed: Optional[int] = None,
                  rng: Optional[np.random.Generator] = None):
        terminals = np.asarray(data['terminals']).astype(np.float32)
        return cls(
            observations=np.asarray(data['observations']),
            actions=np.asarray(data['actions']).astype(np.float32),
            rewards=np.asarray(data['rewards']).astype(np.float32),
            masks=1.0 - terminals,
            dones_float=terminals,
            next_observations=np.asarray(data['next_observations']),
            size=len(data['observations']),
            scanning=scanning,
            frame_stack=frame_stack,
            p_aug=p_aug,
            seed=seed,
            rng=rng,
        )

    def _next_seed(self) -> int:
        return int(self.rng.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32))

    def sample(self, batch_size: int) -> Batch:
        if self.scanning:
            indices = self.scanning_indices[self.batch_idx:self.batch_idx + batch_size]
            self.batch_idx += batch_size
            if self.batch_idx >= self.size:
                self.rng.shuffle(self.scanning_indices)
                self.batch_idx = 0
        else:
            indices = sample_n_k(self.size, batch_size, rng=self.rng)

        if self.frame_stack is not None and self.frame_stack > 1:
            observations, next_observations = self._stack_frames(indices)
        else:
            observations = self.observations[indices]
            next_observations = self.next_observations[indices]

        if self.p_aug is not None and self.rng.random() < self.p_aug:
            observations, next_observations = self._augment_images(observations, next_observations)

        return Batch(observations=observations,
                     actions=self.actions[indices],
                     rewards=self.rewards[indices],
                     masks=self.masks[indices],
                     next_observations=next_observations)

    def _stack_frames(self, idxs):
        initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side='right') - 1]
        obs = []
        next_obs = []

        for i in reversed(range(self.frame_stack)):
            cur_idxs = np.maximum(idxs - i, initial_state_idxs)
            obs.append(self.observations[cur_idxs])
            if i != self.frame_stack - 1:
                next_obs.append(self.observations[cur_idxs])

        next_obs.append(self.next_observations[idxs])

        observations = np.concatenate(obs, axis=-1)
        next_observations = np.concatenate(next_obs, axis=-1)
        return observations, next_observations

    def _augment_images(self, observations, next_observations):
        padding = 3
        batch_size = len(observations)
        crop_froms = self.rng.integers(0, 2 * padding + 1, (batch_size, 2))
        crop_froms = np.concatenate([crop_froms, np.zeros((batch_size, 1), dtype=np.int64)], axis=1)

        if observations.ndim == 4:
            observations = np.array(batched_random_crop(observations, crop_froms, padding))
        if next_observations.ndim == 4:
            next_observations = np.array(batched_random_crop(next_observations, crop_froms, padding))

        return observations, next_observations

    def get_initial_states(
            self,
            and_action: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        states = []
        if and_action:
            actions = []
        trajs, _ = split_into_trajectories(self.observations, self.actions,
                                           self.rewards, self.masks,
                                           self.dones_float,
                                           self.next_observations)

        trajs.sort(key=compute_returns)

        for traj in trajs:
            states.append(traj[0][0])
            if and_action:
                actions.append(traj[0][1])

        states = np.stack(states, 0)
        if and_action:
            actions = np.stack(actions, 0)
            return states, actions
        else:
            return states

    def get_future_mc_return(self, discount: float, avg_credit_assign: bool = False) -> np.ndarray:
        trajs, _ = split_into_trajectories(self.observations, self.actions,
                                           self.rewards, self.masks,
                                           self.dones_float,
                                           self.next_observations)
        mc_returns = []
        for traj in trajs:
            mc_return = 0.0
            for i, (_, _, reward, _, _, _) in enumerate(traj[::-1]):
                mc_return = reward + discount * mc_return
                scale = i + 1 if avg_credit_assign else 1
                mc_returns.append(mc_return / scale)
        return np.asarray(mc_returns[::-1])

    def get_traj_wise_mc_return(self, discount: float, avg_credit_assign: bool) -> np.ndarray:
        trajs, _ = split_into_trajectories(self.observations, self.actions,
                                           self.rewards, self.masks,
                                           self.dones_float,
                                           self.next_observations)
        mc_returns = []
        for traj in trajs:
            mc_return = 0.0
            for i, (_, _, reward, _, _, _) in enumerate(traj):
                mc_return += reward * (discount ** i)
            if avg_credit_assign:
                mc_return /= len(traj)
            mc_returns += [mc_return] * len(traj)
        return np.asarray(mc_returns)

    def get_episode_returns(self) -> np.ndarray:
        _, returns = split_into_trajectories(self.observations, self.actions,
                                             self.rewards, self.masks,
                                             self.dones_float,
                                             self.next_observations)
        return np.asarray(returns)

    def take_top(self, percentile: float = 100.0):
        assert percentile > 0.0 and percentile <= 100.0

        trajs, _ = split_into_trajectories(self.observations, self.actions,
                                           self.rewards, self.masks,
                                           self.dones_float,
                                           self.next_observations)

        trajs.sort(key=compute_returns)

        N = int(len(trajs) * percentile / 100)
        N = max(1, N)

        trajs = trajs[-N:]

        (self.observations, self.actions, self.rewards, self.masks,
         self.dones_float, self.next_observations) = merge_trajectories(trajs)

        self.size = len(self.observations)
        self._refresh_episode_boundaries()
        self._reset_scanning_order()

    def take_random(self, percentage: float = 100.0):
        assert percentage > 0.0 and percentage <= 100.0

        trajs, _ = split_into_trajectories(self.observations, self.actions,
                                           self.rewards, self.masks,
                                           self.dones_float,
                                           self.next_observations)
        self.rng.shuffle(trajs)

        N = int(len(trajs) * percentage / 100)
        N = max(1, N)

        trajs = trajs[-N:]

        (self.observations, self.actions, self.rewards, self.masks,
         self.dones_float, self.next_observations) = merge_trajectories(trajs)

        self.size = len(self.observations)
        self._refresh_episode_boundaries()
        self._reset_scanning_order()

    def train_validation_split(self,
                               train_fraction: float = 0.8
                               ) -> Tuple['Dataset', 'Dataset']:
        trajs, _ = split_into_trajectories(self.observations, self.actions,
                                           self.rewards, self.masks,
                                           self.dones_float,
                                           self.next_observations)
        train_size = int(train_fraction * len(trajs))

        self.rng.shuffle(trajs)

        (train_observations, train_actions, train_rewards, train_masks,
         train_dones_float,
         train_next_observations) = merge_trajectories(trajs[:train_size])

        (valid_observations, valid_actions, valid_rewards, valid_masks,
         valid_dones_float,
         valid_next_observations) = merge_trajectories(trajs[train_size:])

        train_dataset = Dataset(train_observations,
                                train_actions,
                                train_rewards,
                                train_masks,
                                train_dones_float,
                                train_next_observations,
                                size=len(train_observations),
                                frame_stack=self.frame_stack,
                                p_aug=self.p_aug,
                                seed=self._next_seed())
        valid_dataset = Dataset(valid_observations,
                                valid_actions,
                                valid_rewards,
                                valid_masks,
                                valid_dones_float,
                                valid_next_observations,
                                size=len(valid_observations),
                                frame_stack=self.frame_stack,
                                p_aug=self.p_aug,
                                seed=self._next_seed())

        return train_dataset, valid_dataset
