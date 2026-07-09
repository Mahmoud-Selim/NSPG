"""Config file loading, CLI overrides, and experiment tag generation."""

from __future__ import annotations

import argparse
import datetime
import json
import os
from types import SimpleNamespace
from typing import Any, Dict


def _parse_override_value(raw: str) -> Any:
    """
    Best-effort parsing for `--set key=value` overrides.
    Supports: bool, int, float, and fallback to string.
    """
    s = raw.strip()
    if s.lower() in ("true", "false"):
        return s.lower() == "true"

    # int / float
    try:
        if any(c in s for c in (".", "e", "E")):
            return float(s)
        return int(s)
    except ValueError:
        return s


def load_config(path: str) -> Dict[str, Any]:
    """Load YAML or JSON config into a dict."""
    ext = os.path.splitext(path)[1].lower()
    with open(path, "r") as f:
        if ext in (".yaml", ".yml"):
            import yaml  # pip install pyyaml
            cfg = yaml.safe_load(f)
        elif ext == ".json":
            cfg = json.load(f)
        else:
            raise ValueError(f"Unsupported config extension '{ext}'. Use .yaml/.yml or .json.")

    if not isinstance(cfg, dict):
        raise ValueError("Config file must parse into a dict-like object.")

    # Combine other fields
    cfg["wandb_group"] = cfg["agent"] + "-" + cfg["env"]
    cfg["wandb_tags"] = [cfg["agent"], cfg["env"], str(datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))]
    cfg["run_name"] = cfg["agent"] + "-" + cfg["env"] + "-" + str(datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))

    return cfg


def merge_config(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Shallow merge: keys in overrides replace keys in base if value is not None."""
    out = dict(base)
    for k, v in overrides.items():
        if v is None:
            continue
        out[k] = v
    return out


def parse_args_and_config() -> SimpleNamespace:
    """
    Minimal CLI + config file loading and override handling.
    Produces FLAGS-like namespace: FLAGS.env, FLAGS.batch_size, etc.
    """
    parser = argparse.ArgumentParser(description="Offline reinforcement learning (config-driven).")

    # Config file path (required)
    parser.add_argument("--config", type=str, required=True, help="Path to YAML/JSON config.")

    # High-leverage overrides (routing & ops knobs)
    parser.add_argument("--gpu", type=str, default=None, help="CUDA_VISIBLE_DEVICES value, e.g. '0,1'.")
    parser.add_argument("--env", type=str, default=None, help="Environment name (e.g. hopper-medium-replay-v2).")
    parser.add_argument("--agent", type=str, default=None, help="Agent key (e.g. dac, iql, sac, ...).")
    parser.add_argument("--seed", type=int, default=None, help="Base random seed.")
    parser.add_argument("--num_seeds", type=int, default=None, help="Number of runs for different seeds.")
    parser.add_argument("--tag", type=str, default=None, help="Experiment tag suffix.")
    parser.add_argument("--test", action="store_true", help="Test mode (no Ray; short run).")

    # Generic overrides for any key
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override any config key: key=value (repeatable). Example: --set batch_size=512",
    )

    args = parser.parse_args()
    cfg = load_config(args.config)

    # 1) Apply `--set key=value` overrides (typed)
    dynamic_overrides: Dict[str, Any] = {}
    for kv in args.set:
        if "=" not in kv:
            raise ValueError(f"Bad --set '{kv}'. Expected key=value.")
        k, v = kv.split("=", 1)
        dynamic_overrides[k.strip()] = _parse_override_value(v)

    # 2) Apply explicit CLI overrides (highest priority)
    explicit_overrides: Dict[str, Any] = {
        "gpu": args.gpu,
        "env": args.env,
        "agent": args.agent,
        "seed": args.seed,
        "num_seeds": args.num_seeds,
        "tag": args.tag,
        # Only force True when specified; otherwise keep config value
        "test": True if args.test else None,
    }

    cfg = merge_config(cfg, dynamic_overrides)
    cfg = merge_config(cfg, explicit_overrides)

    # Basic hygiene: ensure gpu string is normalized (remove spaces)
    if "gpu" in cfg and isinstance(cfg["gpu"], str):
        cfg["gpu"] = ",".join([x.strip() for x in cfg["gpu"].split(",") if x.strip() != ""])

    return SimpleNamespace(**cfg)


def build_tag(FLAGS: SimpleNamespace) -> str:
    """Centralized experiment tag generation, matching original behavior."""
    agent = str(FLAGS.agent)
    user_tag = str(getattr(FLAGS, "tag", "") or "")

    eta_lr = float(getattr(FLAGS, "eta_lr", 0.0))
    bc_threshold = float(getattr(FLAGS, "bc_threshold", 1.0))
    q_tar = str(getattr(FLAGS, "q_tar", "lcb"))
    rho = float(getattr(FLAGS, "rho", 1.0))
    eta = float(getattr(FLAGS, "eta", 1.0))

    if eta_lr > 0:
        tag = f"BC<={bc_threshold}|QTar={q_tar}|rho={rho}|{user_tag}" if agent == "dac" else user_tag
    else:
        tag = f"eta={eta}|QTar={q_tar}|rho={rho}|{user_tag}" if agent == "dac" else user_tag

    return tag
