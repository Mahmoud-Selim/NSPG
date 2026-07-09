"""Policy evaluation loop (renamed/cleaned-up copy of the legacy eval_wog.py)."""

import os
from typing import Dict, Optional

import gym
import numpy as np

STATISTICS = ["mean", "median", "std", "min", "max"]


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
        observation, reward, terminated, truncated, info = out
        done = terminated or truncated
        return observation, reward, done, info

    if isinstance(out, tuple) and len(out) == 4:
        observation, reward, done, info = out
        return observation, reward, done, info

    raise ValueError("Unsupported environment step signature.")


def evaluate(
    agent,
    env: gym.Env,
    num_episodes: int,
    raw_results: bool = False,
    seed: Optional[int] = None,
) -> Dict:
    returns, lengths, info = [], [], {}
    successes = []

    for episode_idx in range(num_episodes):
        reset_seed = None if seed is None else int(seed) + episode_idx
        observation, done = _reset_env(env, seed=reset_seed), False
        episode_success = 0.0

        while not done:
            action = agent.sample_actions(observation, temperature=0)
            observation, reward, done, info = _step_env(env, np.clip(action, -1, 1))
            episode_success = max(episode_success, float(info.get("success", 0)))

        returns.append(info['episode']['return'])
        lengths.append(info['episode']['length'])
        successes.append(episode_success)

    if raw_results:
        return {
            'returns': returns,
            'lengths': lengths,
            'successes': successes,
        }

    return {
        'mean': np.mean(returns),
        'median': np.median(returns),
        'std': np.std(returns),
        'min': np.min(returns),
        'max': np.max(returns),
        'success_rate': 100.0 * np.mean(successes),
        'length': np.mean(lengths),
    }


def eval_agent(step, agent, env, summary_writer, save_dir, seed, eval_episodes, eval_seed: Optional[int] = None):
    eval_stats = evaluate(agent, env, eval_episodes, seed=eval_seed)

    if summary_writer is not None:
        for k, v in eval_stats.items():
            summary_writer.add_scalar(f'evaluation/average_{k}s', v, step)
        summary_writer.flush()

    with open(os.path.join(save_dir, f"seed_{seed}.txt"), "a+") as f:
        stats = [step] + [eval_stats[_] for _ in STATISTICS]
        print("\t".join([str(round(_, 2)) for _ in stats]), file=f)
    return eval_stats
