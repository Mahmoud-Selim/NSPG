"""JAX/XLA runtime configuration.

`configure_jax_runtime_env` must run before any import that pulls in JAX
(agents, datasets, networks) - see its docstring for why.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Optional


def _find_cuda_data_dir() -> Optional[str]:
    """
    Locate the directory containing nvvm/libdevice/libdevice.10.bc.

    On this environment's jaxlib/jax-cuda12-plugin install, JAX's own
    auto-discovery of its bundled CUDA toolkit does not reliably find this
    file on its own (independent of whether XLA_FLAGS is otherwise touched),
    so every GPU compilation can fail with
    "libdevice not found at ./libdevice.10.bc" unless we point XLA at it
    explicitly via --xla_gpu_cuda_data_dir.
    """
    candidates = []
    try:
        import jax_cuda12_plugin
        candidates.extend(jax_cuda12_plugin.__path__)
    except Exception:
        pass
    candidates.append(os.path.join(os.sys.prefix))

    for base in candidates:
        if os.path.isfile(os.path.join(base, "nvvm", "libdevice", "libdevice.10.bc")):
            return base
    return None


def configure_jax_runtime_env() -> None:
    """
    Configure JAX/XLA process flags before any local import pulls in JAX.

    Visual OGBench uses convolutional encoders, where GPU kernels can otherwise
    be nondeterministic even when Python/NumPy/JAX PRNG seeds are fixed.
    """
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    flags = os.environ.get("XLA_FLAGS", "")
    flag_parts = flags.split()

    # Needed regardless of NSPG_DETERMINISTIC_XLA: without it, GPU compilation
    # fails outright on this environment (see _find_cuda_data_dir docstring).
    if not any(p.startswith("--xla_gpu_cuda_data_dir") for p in flag_parts):
        cuda_data_dir = _find_cuda_data_dir()
        if cuda_data_dir is not None:
            flag_parts.append(f"--xla_gpu_cuda_data_dir={cuda_data_dir}")

    deterministic_env = str(os.environ.get("NSPG_DETERMINISTIC_XLA", "1")).lower()
    if deterministic_env not in ("0", "false", "no", "off"):
        deterministic_flag = "--xla_gpu_deterministic_ops"
        if deterministic_flag not in flag_parts:
            flag_parts.append(deterministic_flag)
        os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")
        os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

    os.environ["XLA_FLAGS"] = " ".join(flag_parts)


def setup_runtime(FLAGS: SimpleNamespace) -> tuple[int, int]:
    """
    Configure environment variables and return (NUM_GPUS, SEEDS_PER_GPU).
    """
    configure_jax_runtime_env()

    gpu_str = str(getattr(FLAGS, "gpu", "")).strip()
    if gpu_str:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_str

    # Derived parallelism parameters
    gpu_list = [g for g in gpu_str.split(",") if g != ""] if gpu_str else []
    num_gpus = max(1, len(gpu_list))  # conservative fallback to 1 "logical" GPU
    num_seeds = int(getattr(FLAGS, "num_seeds", 1))
    seeds_per_gpu = num_seeds // num_gpus + int(num_seeds % num_gpus != 0)

    return num_gpus, seeds_per_gpu
