"""Small helpers for resetting/stepping envs and dataset example batches."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import numpy as np


def _reset_env(env, seed: Optional[int] = None):
    if seed is None:
        out = env.reset()
    else:
        for space_name in ("action_space", "observation_space"):
            space = getattr(env, space_name, None)
            if space is not None:
                try:
                    space.seed(int(seed))
                except Exception:
                    pass
        try:
            out = env.reset(seed=int(seed))
        except TypeError:
            if hasattr(env, "seed"):
                env.seed(int(seed))
            out = env.reset()

    if isinstance(out, tuple):
        return out[0]
    return out


def _step_env(env, action):
    out = env.step(action)

    if isinstance(out, tuple) and len(out) == 5:
        next_observation, reward, terminated, truncated, info = out
        done = bool(terminated or truncated)
        mask = 1.0 - float(terminated)
        return next_observation, reward, done, mask, info

    if isinstance(out, tuple) and len(out) == 4:
        next_observation, reward, done, info = out
        if (not done) or ("TimeLimit.truncated" in info):
            mask = 1.0
        else:
            mask = 0.0
        return next_observation, reward, bool(done), mask, info

    raise ValueError("Unsupported env.step(...) return signature")


def _call_preserving_agent_rng(agent, fn):
    if not hasattr(agent, "rng"):
        return fn()

    rng = agent.rng
    try:
        return fn()
    finally:
        agent.rng = rng


def _get_example_batch(dataset):
    indices = np.array([0], dtype=np.int64)

    if getattr(dataset, "frame_stack", None) is not None and dataset.frame_stack > 1:
        observations, _ = dataset._stack_frames(indices)
    else:
        observations = dataset.observations[indices]

    return SimpleNamespace(
        observations=observations,
        actions=dataset.actions[indices],
    )
