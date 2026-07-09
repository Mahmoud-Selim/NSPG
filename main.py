#!/usr/bin/env python3
"""
Offline RL training entrypoint (offline -> optional online fine-tuning) with:
- Config-file driven parameters (YAML/JSON)
- Minimal CLI surface + optional overrides
- Backwards-compatible `FLAGS.<attr>` access pattern
- TensorBoard logging (optional)
- Weights & Biases logging (optional) with per-seed runs (Ray-friendly)

Usage
-----
# Run from inside this directory, same as the original main.py:
cd nspg

# Basic run
python main.py --config configs/config.yaml

# Enable W&B + TensorBoard from CLI without touching file
python main.py --config configs/config.yaml --set use_wandb=true --set use_tensorboard=true

# Override any config key (repeatable)
python main.py --config configs/config.yaml --set batch_size=512 --set eta_lr=0.001

# Override common routing knobs (highest priority)
python main.py --config configs/config.yaml --gpu "0,1" --seed 123 --agent nspg
"""

from __future__ import annotations

import os
import random
from collections import deque
from typing import Any, Dict

import numpy as np
import ray

from jax_runtime import configure_jax_runtime_env, setup_runtime

# Must run before importing datasets/agents/networks, since those modules import JAX.
configure_jax_runtime_env()

# Local project imports (kept as-is)
from plots import plot_curve
from utils import make_env
from utils import prepare_output_dir, MBars
from datasets import make_env_and_dataset, ReplayBuffer

from config import parse_args_and_config, build_tag
from env_utils import _reset_env, _step_env, _call_preserving_agent_rng, _get_example_batch
from evaluation import eval_agent, STATISTICS
from logging_utils import maybe_init_tensorboard, maybe_init_wandb, log_metrics
from video import maybe_log_eval_video_to_wandb


# -----------------------------------------------------------------------------
# Training core
# -----------------------------------------------------------------------------

def _seed_run(
    learner,
    config: Dict[str, Any],
    save_dir: str,
    pbar=None,
    idx: int = 0,
    buffer_size: int = int(1e6),
):
    """
    One seed execution: offline training until finetune_step, then online fine-tuning.
    This is the "real work" function (can be Ray remote or local for test mode).
    """

    local_seed = int(config["seed"]) * 100 + int(idx)
    random.seed(local_seed)
    np.random.seed(local_seed)

    # Persist per-seed statistics header
    with open(os.path.join(save_dir, f"seed_{local_seed}.txt"), "w") as f:
        print("\t".join(["steps"] + STATISTICS), file=f)

    # Logging toggles (default: keep TensorBoard on, W&B off unless specified)
    use_tensorboard = bool(config.get("use_tensorboard", True))
    use_wandb = bool(config.get("use_wandb", False))

    # Optional video output
    video_save_folder = None
    if bool(config.get("save_video", False)):
        video_save_folder = os.path.join(save_dir, "video", "eval")

    # Checkpoint output
    ckpt_save_folder = os.path.join(save_dir, "ckpt")

    # Init TensorBoard
    summary_writer = maybe_init_tensorboard(save_dir, local_seed, use_tensorboard)

    # Init W&B (per seed)
    # Recommended grouping: same experiment folder, different seeds
    wandb_group = config.get("wandb_group")
    wandb_tags = config.get("wandb_tags", None) + [str(config["seed"])]
    if isinstance(wandb_tags, str):
        wandb_tags = [wandb_tags]
    run_name = config.get("run_name")

    wandb_run = maybe_init_wandb(
        config=config,
        save_dir=save_dir,
        run_name=run_name,
        group=wandb_group,
        tags=wandb_tags,
        use_wandb=use_wandb,
    )

    # -------------------------------------------------------------------------
    # Environments & dataset
    # -------------------------------------------------------------------------
    dataset_env, dataset, reward_fn, eval_env, val_dataset = make_env_and_dataset(
        config["env"],
        local_seed,
        config["dataset_name"],
        reward_tune=config.get("reward_tune", None),
        scanning=not bool(config.get("rand_batch", False)),
        frame_stack=config.get("frame_stack", None),
        p_aug=config.get("p_aug", None),
    )
    is_ogbench = 'singletask' in str(config["env"])

    if is_ogbench:
        env = eval_env
    else:
        env = make_env(config["env"], local_seed, video_save_folder)

    # Optional dataset sub-sampling controls
    if float(config.get("percentage", 100.0)) < 100.0:
        dataset.take_random(float(config["percentage"]))

    if float(config.get("percentile", 100.0)) < 100.0:
        dataset.take_top(float(config["percentile"]))

    replay_buffer = None
    finetune_env = None
    observation, done = None, False

    if is_ogbench and int(config["finetune_step"]) < int(config["max_steps"]):
        raise ValueError(
            "OGBench visual tasks are currently supported only for offline training in this repo. "
            "Set finetune_step == max_steps."
        )

    if int(config["finetune_step"]) < int(config["max_steps"]):
        replay_buffer = ReplayBuffer(env.observation_space, env.action_space, capacity=int(buffer_size))
        replay_buffer.initialize_with_dataset(dataset, num_samples=int(buffer_size))
        replay_buffer.reward_fn = reward_fn

        finetune_env = make_env(config["env"], local_seed + 100, video_save_folder)
        observation = _reset_env(finetune_env)

    # -------------------------------------------------------------------------
    # Agent creation
    # -------------------------------------------------------------------------
    a_config = dict(config)
    a_config["seed"] = local_seed  # seed per run
    example_batch = _get_example_batch(dataset)

    agent = learner(
        example_batch.observations,
        example_batch.actions,
        **a_config,
    )

    last_window_mean_return = deque(maxlen=5)

    # -------------------------------------------------------------------------
    # Train loop
    # -------------------------------------------------------------------------
    try:
        running_max_return = float("-inf")

        for i in range(int(config["max_steps"])):

            # Periodic evaluation
            if i % int(config["eval_interval"]) == 0:
                eval_res = _call_preserving_agent_rng(
                    agent,
                    lambda: eval_agent(
                        i,
                        agent,
                        env,
                        summary_writer,  # eval_agent can write to TB if provided
                        save_dir,
                        local_seed,
                        int(config["n_eval_episodes"]),
                        eval_seed=local_seed,
                    ),
                )
                last_window_mean_return.append(eval_res["mean"])

                # W&B eval logging (mirror TB semantics; step-indexed)
                log_metrics(
                    use_wandb=use_wandb,
                    wandb_run=wandb_run,
                    step=i,
                    metrics={f"eval/{k}": v for k, v in eval_res.items()},
                )

                _call_preserving_agent_rng(
                    agent,
                    lambda: maybe_log_eval_video_to_wandb(
                        use_wandb=use_wandb,
                        wandb_run=wandb_run,
                        agent=agent,
                        env=env,
                        step=i,
                        config=config,
                        seed=local_seed + 10_000,
                    ),
                )

                if eval_res["mean"] > running_max_return:
                    running_max_return = eval_res["mean"]
                    if bool(config.get("save_ckpt", False)):
                        agent.save_ckpt(prefix=f"{idx}_best_", ckpt_folder=ckpt_save_folder, silence=True)

                if bool(config.get("save_ckpt", False)):
                    agent.save_ckpt(prefix=f"{idx}_eval_", ckpt_folder=ckpt_save_folder, silence=True)

            # Data source: offline dataset vs online fine-tuning
            if i < int(config["finetune_step"]):
                batch = dataset.sample(batch_size=int(config["batch_size"]))
            else:
                action = agent.sample_actions(observation, temperature=float(config.get("temperature", 0)))
                next_observation, reward, done, mask, info = _step_env(finetune_env, np.clip(action, -1, 1))

                replay_buffer.insert(observation, action, reward, mask, float(done), next_observation)
                observation = next_observation

                if done:
                    observation = _reset_env(finetune_env)
                    done = False

                batch = replay_buffer.sample(batch_size=int(config["batch_size"]))

            # One gradient step
            update_info = agent.update(batch)

            # Logging
            if i % int(config["log_interval"]) == 0:

                # TensorBoard logging (if enabled)
                if summary_writer is not None:
                    for k, v in update_info.items():
                        if hasattr(v, "ndim") and v.ndim == 0:
                            summary_writer.add_scalar(f"training/{k}", float(v), i)
                        else:
                            summary_writer.add_histogram(f"training/{k}", v, i)
                    summary_writer.flush()

                # W&B logging (mirror TB "training/*" structure)
                if use_wandb and wandb_run is not None:
                    # Scalars: log directly
                    scalars: Dict[str, Any] = {}
                    hists: Dict[str, Any] = {}

                    # Keep histograms optional & lightweight (some teams prefer scalars only)
                    log_hists = bool(config.get("wandb_log_histograms", True))

                    for k, v in update_info.items():
                        key = f"training/{k}"

                        # Numpy scalar / 0-d array
                        if hasattr(v, "ndim") and v.ndim == 0:
                            scalars[key] = float(v)
                        else:
                            # v might be numpy array / torch tensor, etc.
                            if log_hists:
                                try:
                                    import wandb
                                    arr = np.asarray(v)
                                    # Avoid huge histograms; cap size if needed
                                    max_hist_elems = int(config.get("wandb_max_hist_elems", 20000))
                                    if arr.size > max_hist_elems:
                                        arr = arr.reshape(-1)[:max_hist_elems]
                                    hists[key] = wandb.Histogram(arr)
                                except Exception:
                                    # If histogram conversion fails, just skip it.
                                    pass

                    if scalars:
                        log_metrics(use_wandb=use_wandb, wandb_run=wandb_run, step=i, metrics=scalars)
                    if hists:
                        log_metrics(use_wandb=use_wandb, wandb_run=wandb_run, step=i, metrics=hists)

            # Progress bar update (Ray actor)
            if pbar is not None:
                pbar.update.remote(idx)

        # Final evaluation
        final_eval = _call_preserving_agent_rng(
            agent,
            lambda: eval_agent(
                int(config["max_steps"]),
                agent,
                env,
                summary_writer,
                save_dir,
                local_seed,
                int(config["n_eval_episodes"]),
                eval_seed=local_seed,
            ),
        )
        last_window_mean_return.append(final_eval["mean"])

        log_metrics(
            use_wandb=use_wandb,
            wandb_run=wandb_run,
            step=int(config["max_steps"]),
            metrics={f"eval/{k}": v for k, v in final_eval.items()},
        )

        _call_preserving_agent_rng(
            agent,
            lambda: maybe_log_eval_video_to_wandb(
                use_wandb=use_wandb,
                wandb_run=wandb_run,
                agent=agent,
                env=env,
                step=int(config["max_steps"]),
                config=config,
                seed=local_seed + 10_000,
            ),
        )

        if bool(config.get("save_ckpt", False)):
            agent.save_ckpt(prefix=f"{idx}finished_", ckpt_folder=ckpt_save_folder, silence=True)

        return float(np.mean(last_window_mean_return)), float(running_max_return)

    except (KeyboardInterrupt, RuntimeError) as m_:
        print("Stopped by exception:", m_)
        if bool(config.get("save_ckpt", False)):
            agent.save_ckpt(prefix=f"{idx}_expt_", ckpt_folder=ckpt_save_folder, silence=True)
        return float("nan"), float("nan")

    finally:
        # Close loggers cleanly
        try:
            if summary_writer is not None:
                summary_writer.close()
        except Exception:
            pass

        try:
            if use_wandb and wandb_run is not None:
                wandb_run.finish()
        except Exception:
            pass


def make_ray_seed_run(seeds_per_gpu: int):
    """
    Factory to create a Ray remote wrapper with the correct GPU fraction.
    We use a factory so seeds_per_gpu is known at runtime.
    """
    @ray.remote(num_gpus=1 / seeds_per_gpu, num_cpus=4)
    def seed_run(*args, **kwargs):
        return _seed_run(*args, **kwargs)

    return seed_run


# -----------------------------------------------------------------------------
# Main entrypoint
# -----------------------------------------------------------------------------

def main():
    FLAGS = parse_args_and_config()
    config: Dict[str, Any] = vars(FLAGS)

    # Basic sanity checks
    required_keys = ["env", "agent", "seed", "num_seeds", "dataset_name", "max_steps", "finetune_step"]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    # Compute runtime parallelism (also sets CUDA env vars)
    _, seeds_per_gpu = setup_runtime(FLAGS)

    # Ray init only when not in test mode
    if not bool(config.get("test", False)):
        ray.init(log_to_driver=True, include_dashboard=False)

    # Build save directory & persist resolved config
    tag = build_tag(FLAGS)
    save_dir = prepare_output_dir(
        folder=os.path.join("results", str(FLAGS.env)),
        time_stamp=True,
        suffix=str(FLAGS.agent).upper() + tag,
    )

    # Persist resolved config for auditability
    print("=" * 10 + " Arguments " + "=" * 10)
    with open(os.path.join(save_dir, "config.txt"), "w") as file:
        for k, v in sorted(config.items()):
            value = str(v)
            print(f"{k} = {value}")
            print(f"{k} = {value}", file=file)
        print(f"Save_folder = {save_dir}", file=file)

    print(f"\nSave results to: {save_dir}\n")

    # Resolve learner class
    import agents
    learner_map = {
        "bc": agents.BCLearner,
        "iql": agents.IQLLearner,
        "sac": agents.SACLearner,
        "ivr": agents.IVRLearner,
        "dbc": agents.DDPMBCLearner,
        "fql": agents.FQLLearner,
        "dac": agents.DACLearner,
        "nspg": agents.NSPGLearner,
        "dql": agents.DQLLearner,
        "cql": agents.CQLLearner,
    }
    if str(FLAGS.agent) not in learner_map:
        raise ValueError(f"Unknown agent '{FLAGS.agent}'. Valid: {sorted(learner_map.keys())}")
    learner = learner_map[str(FLAGS.agent)]

    # Test mode: run locally, short horizon, no Ray
    if bool(config.get("test", False)):
        print("start testing!")
        config["max_steps"] = 10
        config["eval_interval"] = 5
        config["seed"] = 123
        _seed_run(
            learner=learner,
            config=config,
            save_dir=save_dir,
            pbar=None,
            idx=0,
            buffer_size=int(config.get("buffer_size", int(1e6))),
        )
        print("testing passed!")
        return

    # Distributed multi-seed execution via Ray
    pbar = MBars(int(FLAGS.max_steps), ":".join([FLAGS.env, FLAGS.agent, tag]), int(FLAGS.num_seeds))

    seed_run_remote = make_ray_seed_run(seeds_per_gpu)

    futures = [
        seed_run_remote.remote(
            learner,
            config,
            save_dir,
            pbar.process,
            i,
            int(config.get("buffer_size", int(1e6))),
        )
        for i in range(int(FLAGS.num_seeds))
    ]
    pbar.flush()

    final_res = ray.get(futures)
    final_scores = [r[0] for r in final_res]
    running_best = [r[1] for r in final_res]

    # Aggregate stats across seeds
    f_mean, f_std = float(np.nanmean(final_scores)), float(np.nanstd(final_scores))
    f_max, f_min = float(np.nanmax(final_scores)), float(np.nanmin(final_scores))
    b_mean, b_std = float(np.nanmean(running_best)), float(np.nanstd(running_best))
    b_max, b_min = float(np.nanmax(running_best)), float(np.nanmin(running_best))

    print(f"Final eval: mean={f_mean}, std={f_std}")

    # Persist summary results
    with open(os.path.join(save_dir, "final_mean_scores.txt"), "w") as f:
        seed_headers = [f"seed_{int(FLAGS.seed) * 100 + i}" for i in range(int(FLAGS.num_seeds))]
        print("\t".join(seed_headers + ["mean", "std", "max", "min"]), file=f)
        print("\t".join([str(round(x, 2)) for x in final_scores] + [str(f_mean), str(f_std), str(f_max), str(f_min)]),
              file=f)
        print("\t".join([str(round(x, 2)) for x in running_best] + [str(b_mean), str(b_std), str(b_max), str(b_min)]),
              file=f)

    # Plot curve
    fig, ax = plot_curve(save_dir, label=":".join([FLAGS.agent, FLAGS.env]))
    fig.savefig(os.path.join(save_dir, "training_curve.png"))


if __name__ == "__main__":
    main()
