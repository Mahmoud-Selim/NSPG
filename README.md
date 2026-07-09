# NSPG: Noisy-Space Policy Gradient

Official code for the **NSPG** paper.

**Project page:** [mahmoud-selim.github.io/NSPG](https://mahmoud-selim.github.io/NSPG/)

This directory is a self-contained implementation: a diffusion-policy offline RL agent trained with
policy-gradient updates taken directly in the diffusion noise space, guided by an ensemble critic.
It supports both standard offline D4RL locomotion/AntMaze tasks and visual OGBench manipulation tasks,
with optional offline-to-online fine-tuning.

> This codebase builds on top of **[DAC (Diffusion Actor-Critic)](https://github.com/Fang-Lin93/DAC)**
> — see [Acknowledgments](#acknowledgments) below.

---

## Table of contents

- [Installation](#installation)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Outputs & logging](#outputs--logging)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)

---

## Installation

```bash
conda env create -f environment.yml
conda activate nspg
```

### Datasets & simulators

- **D4RL** (locomotion / AntMaze): the first run of a given environment will download the
  [D4RL](https://github.com/digital-brain-sh/d4rl) dataset automatically. D4RL depends on MuJoCo 2.1.0 —
  see [this installation guide](https://ivanvoid.github.io/voidlog.github.io/2022/05/27/d4rl_installation.html)
  if you don't already have it set up.
- **OGBench** (visual manipulation tasks, e.g. `visual-cube-single-play-singletask-*`): installed via the
  `ogbench` pip package (already pinned in `environment.yml`). OGBench tasks are currently supported for
  offline training only (`finetune_step == max_steps`) — attempting online fine-tuning on an OGBench task
  raises an error at startup.

### GPU / JAX notes

This code was developed and validated on a CUDA GPU with `jax`/`jaxlib` 0.4.x. On import, it configures
`XLA_FLAGS` for you (see [Reproducibility](#reproducibility)) — you don't need to set `XLA_FLAGS` by hand.
Set `CUDA_VISIBLE_DEVICES` via the `--gpu` flag or the `gpu` config key rather than the environment
variable directly, so seed-to-GPU assignment stays consistent with `num_seeds`.

---

## Repository layout

```
nspg/
├── main.py            # CLI entry point + training loop (offline → optional online fine-tuning)
├── config.py           # Config file loading, CLI overrides, experiment tag generation
├── jax_runtime.py       # JAX/XLA determinism & CUDA setup (must run before any JAX import)
├── env_utils.py         # Env reset/step helpers, RNG-preserving calls
├── evaluation.py        # Policy evaluation loop (mean/median/std/min/max, success rate)
├── logging_utils.py     # TensorBoard + Weights & Biases init and metric logging
├── video.py             # Eval-rollout video capture and W&B video logging
├── plots.py             # Training-curve plotting from saved eval logs
├── utils.py             # Env construction, output-dir management, progress bars
├── configs/
│   └── config.yaml      # Default NSPG training config (halfcheetah-medium-v2 example)
├── agents/              # Agent implementations (bc, iql, sac, ivr, dac, fql, cql, dql, nspg)
│   ├── base.py
│   └── nspg.py           # The NSPG agent
├── networks/             # MLP / ResNet / critic ensembles / diffusion-noise network, etc.
├── diffusions/            # DDPM forward/reverse process utilities
├── datasets/               # D4RL / OGBench dataset loading, replay buffer (online fine-tuning)
└── wrappers/                # Gym environment wrappers (episode monitoring, frame stacking, ...)
```

`main.py` is intentionally thin — it wires together `config.py`, `jax_runtime.py`, `evaluation.py`,
`logging_utils.py`, and `video.py` into the training loop; each of those files has a single
responsibility and can be read independently.

---

## Quick start

### Train the NSPG agent

```bash
python main.py --config configs/config.yaml
```

This uses the default config (`halfcheetah-medium-v2`, 4 seeds across the GPUs listed in `gpu`).

### Override config values from the CLI

High-traffic knobs have dedicated flags:

```bash
python main.py --config configs/config.yaml \
  --env hopper-medium-replay-v2 \
  --seed 0 --num_seeds 4 \
  --gpu "0,1" \
  --tag my-experiment
```

Anything else in the config can be overridden with repeatable `--set key=value` flags:

```bash
python main.py --config configs/config.yaml \
  --set batch_size=512 \
  --set eta_lr=0.001 \
  --set T=10
```

### Smoke-test a config

`--test` runs a single seed locally (no Ray, no GPU sharding) for 10 steps — useful for checking a
config is well-formed before launching a full multi-seed job:

```bash
python main.py --config configs/config.yaml --test
```

### Enable Weights & Biases

```bash
python main.py --config configs/config.yaml --set use_wandb=true
```

(`wandb_project`, `wandb_entity`, `wandb_mode` are set in the config; see below.)

---

## Configuration

Configs are YAML/JSON files loaded via `--config`; see `configs/config.yaml` for a complete example.
Fields fall into a few groups:

| Group | Keys | Notes |
|---|---|---|
| Logging | `use_tensorboard`, `use_wandb`, `wandb_project`, `wandb_entity`, `wandb_mode`, `wandb_log_histograms` | Both loggers can run simultaneously; W&B is per-seed (one run per seed). |
| Runtime | `gpu`, `env`, `dataset_name`, `agent`, `seed`, `num_seeds`, `test`, `tag` | `agent` selects the learner (`nspg`, plus `bc`/`iql`/`sac`/`ivr`/`dac`/`fql`/`cql`/`dql` for comparisons). |
| Eval / logging cadence | `n_eval_episodes`, `log_interval`, `eval_interval`, `save_video`, `save_ckpt` | Eval runs every `eval_interval` steps across `n_eval_episodes` episodes. |
| Training | `batch_size`, `max_steps`, `finetune_step`, `buffer_size`, `discount`, `percentile`, `percentage` | Set `finetune_step < max_steps` to switch to online fine-tuning after `finetune_step` offline steps. |
| NSPG algorithm | `T`, `eta`, `eta_lr`, `eta_min`, `eta_max`, `rho`, `bc_threshold`, `q_tar`, `Q_guidance`, `guidance_strength`, `maxQ`, `num_qs`, `num_q_samples`, `num_action_samples`, `hidden_dims`, `actor_lr`, `critic_lr`, `ema_tau` | `T` is the number of diffusion steps; `eta`/`eta_lr` control the BC-regularization weight (fixed vs. dual-gradient-ascent, following DAC); `rho`/`q_tar` control the pessimistic Q target. See the paper for the full algorithm description. |

Every resolved config (including CLI overrides) is written to `config.txt` inside the run's output
directory, so a run is always self-documenting.

---

## Outputs & logging

Each run writes to `results/{env}/{timestamp}_{AGENT}{tag}/`:

```
results/halfcheetah-medium-v2/20260101-120000_NSPG.../
├── config.txt                 # fully resolved config for this run
├── seed_<seed>.txt            # per-seed eval log: steps, mean, median, std, min, max
├── final_mean_scores.txt      # aggregate stats across all seeds (final + running-best)
├── training_curve.png         # plotted from the seed_*.txt files
├── tensorboard/seed_<seed>/   # if use_tensorboard: true
├── video/eval/                # if save_video: true
└── ckpt/                      # if save_ckpt: true
```

View TensorBoard logs with:

```bash
tensorboard --logdir results/halfcheetah-medium-v2/<run_folder>
```

---

## Reproducibility

- Each seed's RNG is derived deterministically as `seed * 100 + seed_index`, and Python/NumPy seeds are
  set at the start of every seed's run.
- `jax_runtime.py` sets `--xla_gpu_deterministic_ops` and `TF_*_DETERMINISTIC` env vars by default
  (needed for bit-reproducible results with the convolutional encoders used on visual OGBench tasks).
  Disable this with `NSPG_DETERMINISTIC_XLA=0` if you want faster, non-deterministic GPU kernels.
- Evaluation always uses a fixed, seed-derived eval seed, independent of the training RNG stream
  (`_call_preserving_agent_rng` restores the agent's RNG after every eval/video call).

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{selim2026noisyspace,
  title     = {Noisy-Space Policy Gradient for Diffusion Policies in Offline Reinforcement Learning},
  author    = {Mahmoud Selim and Cristina Cipriani and Karl Henrik Johansson},
  booktitle = {Forty-third International Conference on Machine Learning},
  year      = {2026}
}
```

---

## Acknowledgments

This codebase is built on top of [DAC (Diffusion Actor-Critic)](https://github.com/Fang-Lin93/DAC).
