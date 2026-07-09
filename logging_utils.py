"""TensorBoard + W&B initialization and metric logging."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
from tensorboardX import SummaryWriter


def maybe_init_tensorboard(save_dir: str, local_seed: int, use_tensorboard: bool) -> Optional[SummaryWriter]:
    """
    Create a TensorBoard SummaryWriter or return None if disabled.
    """
    if not use_tensorboard:
        return None
    return SummaryWriter(os.path.join(save_dir, "tensorboard", f"seed_{local_seed}"))


def maybe_init_wandb(
    config: Dict[str, Any],
    save_dir: str,
    run_name: str,
    group: Optional[str],
    tags: Optional[list],
    use_wandb: bool,
):
    """
    Initialize a W&B run or return None if disabled.

    Expected config keys (recommended):
      - wandb_project: str (default: "offline-rl")
      - wandb_entity: str | None
      - wandb_mode: "online" | "offline" | "disabled" (default: "online")
    """
    if not use_wandb:
        return None

    try:
        import wandb
    except Exception as e:
        raise RuntimeError(
            "W&B logging requested but wandb is not available. "
            "Install with: pip install wandb"
        ) from e

    project = str(config.get("wandb_project", "offline-rl"))
    entity = config.get("wandb_entity", None)
    mode = str(config.get("wandb_mode", "online")).lower()
    if mode not in ("online", "offline", "disabled"):
        mode = "online"

    # Make W&B artifacts easy to locate; keep outputs local as well.
    os.makedirs(os.path.join(save_dir, "wandb"), exist_ok=True)

    # Note: W&B per-process init is Ray-friendly; each seed becomes its own run.
    run = wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        group=group,
        tags=tags,
        dir=os.path.join(save_dir, "wandb"),
        config=config,
        mode=mode,
        reinit=True,  # safe in multiprocess contexts
    )

    return run


def log_metrics(
    *,
    use_wandb: bool,
    wandb_run,
    step: int,
    metrics: Dict[str, Any],
):
    """
    Log scalar-friendly metrics to W&B, with a consistent prefix already included in keys.
    """
    if not use_wandb or wandb_run is None:
        return

    try:
        import wandb
    except Exception:
        return

    # Convert numpy scalars to Python scalars to avoid serialization surprises.
    payload: Dict[str, Any] = {}
    for k, v in metrics.items():
        if isinstance(v, (np.generic,)):
            payload[k] = v.item()
        else:
            payload[k] = v

    wandb.log(payload, step=step)
