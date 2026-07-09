from typing import Tuple, Callable, Optional

import gym
import numpy as np
import os

from datasets.d4rl_dataset import D4RLDataset
from datasets.dataset_wog import Dataset
from utils import traj_return_normalize
import wrappers
import collections
import gymnasium
from gymnasium.spaces import Box


def _seed_space(space, seed: int) -> None:
    try:
        space.seed(seed)
    except Exception:
        pass


def _seed_env(env, seed: int) -> None:
    _seed_space(getattr(env, "action_space", None), seed)
    _seed_space(getattr(env, "observation_space", None), seed)

    try:
        env.reset(seed=seed)
        return
    except TypeError:
        pass
    except Exception:
        return

    if hasattr(env, "seed"):
        try:
            env.seed(seed)
        except Exception:
            pass

    try:
        env.reset()
    except Exception:
        pass

class FrameStackWrapper(gymnasium.Wrapper):
    def __init__(self, env, num_stack):
        super().__init__(env)
        self.num_stack = num_stack
        self.frames = collections.deque(maxlen=num_stack)

        low = np.concatenate([self.observation_space.low] * num_stack, axis=-1)
        high = np.concatenate([self.observation_space.high] * num_stack, axis=-1)
        self.observation_space = Box(low=low, high=high, dtype=self.observation_space.dtype)

    def get_observation(self):
        assert len(self.frames) == self.num_stack
        return np.concatenate(list(self.frames), axis=-1)

    def reset(self, **kwargs):
        ob, info = self.env.reset(**kwargs)
        for _ in range(self.num_stack):
            self.frames.append(ob)
        return self.get_observation(), info

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(ob)
        return self.get_observation(), reward, terminated, truncated, info
    

class GymnasiumEpisodeMonitor:
    def __init__(self, env, filter_regexes=None):
        self.env = env
        self.filter_regexes = filter_regexes or []
        self.total_timesteps = 0
        self._reset_stats()

    def _reset_stats(self):
        import time
        self.reward_sum = 0.0
        self.episode_length = 0
        self.start_time = time.time()

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *args, **kwargs):
        self._reset_stats()
        return self.env.reset(*args, **kwargs)

    def step(self, action):
        import re
        import time

        observation, reward, terminated, truncated, info = self.env.step(action)

        for filter_regex in self.filter_regexes:
            for key in list(info.keys()):
                if re.match(filter_regex, key) is not None:
                    del info[key]

        self.reward_sum += reward
        self.episode_length += 1
        self.total_timesteps += 1
        info['total'] = {'timesteps': self.total_timesteps}

        if terminated or truncated:
            info['episode'] = {}
            info['episode']['final_reward'] = reward
            info['episode']['return'] = self.reward_sum
            info['episode']['length'] = self.episode_length
            info['episode']['duration'] = time.time() - self.start_time

            if hasattr(self.env.unwrapped, 'get_normalized_score'):
                info['episode']['normalized_return'] = (
                    self.env.unwrapped.get_normalized_score(info['episode']['return']) * 100.0
                )

        return observation, reward, terminated, truncated, info


def _clip_dataset_actions(dataset: Dataset, eps: float = 1e-5):
    lim = 1.0 - eps
    dataset.actions = np.clip(dataset.actions, -lim, lim).astype(np.float32)
    return dataset


def _ogbench_singletask_names(dataset_name: str) -> Tuple[str, str]:
    splits = dataset_name.split('-')
    pos = splits.index('singletask')
    env_name = '-'.join(splits[: pos - 1] + splits[pos:])
    dataset_name = '-'.join(splits[:pos] + splits[-1:])
    return env_name, dataset_name


def _make_seeded_ogbench_singletask_dataset(dataset_name: str, seed: int):
    import ogbench  # noqa: F401 - registers environments.
    from ogbench.relabel_utils import relabel_dataset
    from ogbench.utils import DEFAULT_DATASET_DIR, download_datasets, load_dataset

    env_name, ogbench_dataset_name = _ogbench_singletask_names(dataset_name)
    env = gymnasium.make(env_name)
    _seed_env(env, seed)

    dataset_dir = os.path.expanduser(DEFAULT_DATASET_DIR)
    download_datasets([ogbench_dataset_name], dataset_dir)

    ob_dtype = np.uint8 if ('visual' in env_name or 'powderworld' in env_name) else np.float32
    action_dtype = np.int32 if 'powderworld' in env_name else np.float32

    train_dataset = load_dataset(
        os.path.join(dataset_dir, f'{ogbench_dataset_name}.npz'),
        ob_dtype=ob_dtype,
        action_dtype=action_dtype,
        compact_dataset=False,
        add_info=True,
    )
    val_dataset = load_dataset(
        os.path.join(dataset_dir, f'{ogbench_dataset_name}-val.npz'),
        ob_dtype=ob_dtype,
        action_dtype=action_dtype,
        compact_dataset=False,
        add_info=True,
    )

    relabel_dataset(env_name, env, train_dataset)
    relabel_dataset(env_name, env, val_dataset)

    for key in ['qpos', 'qvel', 'button_states']:
        train_dataset.pop(key, None)
        val_dataset.pop(key, None)

    return env, train_dataset, val_dataset


def _make_seeded_ogbench_env(dataset_name: str, seed: int):
    import ogbench  # noqa: F401 - registers environments.

    env_name, _ = _ogbench_singletask_names(dataset_name)
    env = gymnasium.make(env_name)
    _seed_env(env, seed)
    return env


def make_env_and_dataset(env_name: str,
                         seed: int,
                         dataset_name: str,
                         video_save_folder: str = None,
                         reward_tune: str = 'no',
                         episode_return: bool = False,
                         scanning: bool = True,
                         frame_stack: Optional[int] = None,
                         p_aug: Optional[float] = None):

    if 'singletask' in env_name:
        env, train_dataset, val_dataset = _make_seeded_ogbench_singletask_dataset(env_name, seed)
        eval_env = _make_seeded_ogbench_env(env_name, seed + 1)

        env = GymnasiumEpisodeMonitor(env, filter_regexes=['.*privileged.*', '.*proprio.*'])
        eval_env = GymnasiumEpisodeMonitor(eval_env, filter_regexes=['.*privileged.*', '.*proprio.*'])

        if frame_stack is not None and frame_stack > 1:
            env = FrameStackWrapper(env, frame_stack)
            eval_env = FrameStackWrapper(eval_env, frame_stack)

        train_dataset = Dataset.from_dict(
            train_dataset,
            scanning=scanning,
            frame_stack=frame_stack,
            p_aug=p_aug,
            seed=seed,
        )
        val_dataset = Dataset.from_dict(
            val_dataset,
            scanning=False,
            frame_stack=frame_stack,
            p_aug=None,
            seed=seed + 1,
        )
        print("inside before _clip_dataset_actions", flush=True)
        train_dataset = _clip_dataset_actions(train_dataset)
        val_dataset = _clip_dataset_actions(val_dataset)
        print("after before _clip_dataset_actions", flush=True)

        return env, train_dataset, None, eval_env, val_dataset

    env = gym.make(env_name)
    env = wrappers.EpisodeMonitor(env)
    env = wrappers.SinglePrecision(env)

    if video_save_folder is not None:
        env = gym.wrappers.RecordVideo(env, video_save_folder)

    env.seed(seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)

    dataset = D4RLDataset(env, scanning=scanning)

    if reward_tune == 'antmaze100':
        def tune_fn(r):
            return r * 100
    elif reward_tune == 'iql_locomotion':
        tune_fn = traj_return_normalize(dataset, scale=1000.)
    elif reward_tune == 'traj_normalize':
        tune_fn = traj_return_normalize(dataset, scale=None)
    elif reward_tune == 'reward_normalize':
        r_mean, r_std = dataset.rewards.mean(), dataset.rewards.std()

        def tune_fn(r):
            return (r - r_mean) / r_std
    elif reward_tune == 'iql_antmaze':
        def tune_fn(r):
            return r - 1.0
    elif reward_tune == 'cql_antmaze':
        def tune_fn(r):
            return (r - 0.5) * 4.0
    elif reward_tune == 'antmaze':
        def tune_fn(r):
            return (r - 0.25) * 2.0
    else:
        tune_fn = None

    if episode_return:
        dataset.episode_returns = env.get_normalized_score(dataset.get_episode_returns()) * 100.

    if tune_fn is not None:
        dataset.rewards = tune_fn(dataset.rewards)

    assert 'd4rl' in dataset_name, "Only support d4rl dataset right now"

    return env, dataset, tune_fn, None, None
