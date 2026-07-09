"""Eval-rollout video capture and W&B video logging."""

from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, Optional

import numpy as np

from env_utils import _reset_env, _step_env


def _render_env_frame(
    env,
    width: int = 512,
    height: int = 512,
    camera_id=None,
    render_kwargs: Optional[Dict[str, Any]] = None,
):
    """
    Best-effort RGB frame capture for Gymnasium / OGBench-style environments.
    Tries higher-resolution rendering first, then falls back to default rendering.
    """
    render_kwargs = dict(render_kwargs or {})

    mujoco_frame = _render_mujoco_frame_from_env(
        env,
        width=width,
        height=height,
        camera_id=camera_id,
        render_kwargs=render_kwargs,
    )
    if mujoco_frame is not None:
        return mujoco_frame

    render_attempts = []

    if camera_id is not None:
        render_attempts.append(
            dict(width=width, height=height, camera_id=camera_id, **render_kwargs)
        )

    render_attempts.append(
        dict(width=width, height=height, **render_kwargs)
    )
    render_attempts.append(
        dict(render_width=width, render_height=height, **render_kwargs)
    )
    render_attempts.append(render_kwargs)

    render_attempts.append({})

    render_targets = [env]
    unwrapped = getattr(env, "unwrapped", None)
    if unwrapped is not None and unwrapped is not env:
        render_targets.append(unwrapped)

    frame = None
    for target in render_targets:
        for kwargs in render_attempts:
            try:
                frame = target.render(**kwargs)
                break
            except TypeError:
                try:
                    frame = target.render(mode="rgb_array", **kwargs)
                    break
                except Exception:
                    frame = None
            except Exception:
                frame = None
        if frame is not None:
            break

    if frame is None:
        return None

    if isinstance(frame, tuple):
        frame = frame[0]

    frame = np.asarray(frame)

    if frame.ndim != 3:
        return None

    if frame.shape[-1] not in (1, 3, 4):
        return None

    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)

    if frame.shape[-1] == 1:
        frame = np.repeat(frame, 3, axis=-1)

    if frame.shape[-1] == 4:
        frame = frame[..., :3]

    return frame.copy()


def _iter_env_chain(env):
    seen = set()
    cur = env
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = getattr(cur, "env", None)


def _render_mujoco_frame_from_env(
    env,
    *,
    width: int,
    height: int,
    camera_id=None,
    render_kwargs: Optional[Dict[str, Any]] = None,
):
    """
    Render OGBench-style MuJoCo envs at video resolution without changing the env's
    own renderer, which is also used to produce low-resolution pixel observations.
    """
    render_kwargs = dict(render_kwargs or {})

    for target in _iter_env_chain(env):
        model = getattr(target, "_model", None)
        data = getattr(target, "_data", None)
        if model is None or data is None:
            continue

        try:
            import mujoco
        except Exception:
            return None

        renderer = None
        try:
            cache_key = (int(height), int(width))
            renderer_cache = getattr(target, "_wandb_video_renderer_cache", {})
            cached = renderer_cache.get(cache_key, None)
            if cached is None or cached[0] is not model:
                if cached is not None:
                    try:
                        cached[1].close()
                    except Exception:
                        pass
                vis_global = getattr(getattr(model, "vis", None), "global_", None)
                if vis_global is not None:
                    vis_global.offheight = max(int(getattr(vis_global, "offheight", 0)), int(height))
                    vis_global.offwidth = max(int(getattr(vis_global, "offwidth", 0)), int(width))
                renderer = mujoco.Renderer(model=model, height=int(height), width=int(width))
                renderer_cache[cache_key] = (model, renderer)
                setattr(target, "_wandb_video_renderer_cache", renderer_cache)
            else:
                renderer = cached[1]

            if "scene_option" in render_kwargs:
                scene_option = render_kwargs["scene_option"]
            else:
                scene_option = getattr(target, "_scene_option", None)

            camera = render_kwargs.get("camera", None)
            if camera is None:
                if camera_id is not None:
                    camera = camera_id
                else:
                    camera = getattr(target, "_camera", None)

            renderer.update_scene(data=data, camera=camera, scene_option=scene_option)

            scene_callback = render_kwargs.get("scene_callback", None)
            if scene_callback is not None:
                scene_callback(renderer.scene)

            frame = renderer.render()
            frame = np.asarray(frame)
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            if frame.ndim == 3 and frame.shape[-1] == 4:
                frame = frame[..., :3]
            if frame.ndim == 3 and frame.shape[-1] == 1:
                frame = np.repeat(frame, 3, axis=-1)
            if frame.ndim == 3 and frame.shape[-1] == 3:
                return frame.copy()
        except Exception:
            pass

    return None


def _encode_video_mp4(
    video: np.ndarray,
    *,
    fps: int,
    quality: int = 10,
    bitrate: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> Optional[str]:
    """Encode [T, C, H, W] or [T, H, W, C] video to a high-quality mp4 file."""
    if video.ndim != 4:
        return None

    frames = video
    if frames.shape[1] in (1, 3):
        frames = np.transpose(frames, (0, 2, 3, 1))
    if frames.shape[-1] == 1:
        frames = np.repeat(frames, 3, axis=-1)
    if frames.shape[-1] != 3:
        return None

    frames = np.asarray(frames, dtype=np.uint8)
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(prefix="wandb_eval_", suffix=".mp4", dir=output_dir, delete=False)
    tmp.close()

    try:
        import imageio.v2 as imageio

        encode_kwargs = {
            "fps": int(fps),
            "quality": int(quality),
            "macro_block_size": 1,
        }
        if bitrate is not None:
            encode_kwargs["bitrate"] = str(bitrate)

        try:
            imageio.mimwrite(tmp.name, list(frames), format="FFMPEG", **encode_kwargs)
        except TypeError:
            encode_kwargs.pop("macro_block_size", None)
            imageio.mimwrite(tmp.name, list(frames), format="FFMPEG", **encode_kwargs)

        return tmp.name
    except Exception as e:
        print(f"High-quality mp4 encoding failed; falling back to W&B default video encoding: {e}", flush=True)
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
        return None


def collect_eval_video(
    agent,
    env,
    *,
    num_video_episodes: int = 1,
    video_frame_skip: int = 3,
    max_video_steps: Optional[int] = None,
    temperature: float = 0.0,
    seed: Optional[int] = None,
    width: int = 512,
    height: int = 512,
    camera_id=None,
    render_kwargs: Optional[Dict[str, Any]] = None,
):
    """
    Roll out the current policy and collect RGB frames for W&B video logging.

    Returns:
        np.ndarray shaped [T, C, H, W], or None if no frames could be captured.
    """
    if num_video_episodes <= 0:
        return None

    frames = []
    video_frame_skip = max(1, int(video_frame_skip))

    for episode_idx in range(int(num_video_episodes)):
        reset_seed = None if seed is None else int(seed) + episode_idx
        observation = _reset_env(env, seed=reset_seed)
        done = False
        t = 0

        # Capture initial frame when available.
        frame = _render_env_frame(
            env,
            width=width,
            height=height,
            camera_id=camera_id,
            render_kwargs=render_kwargs,
        )
        if frame is not None:
            frames.append(frame)

        while not done:
            action = agent.sample_actions(
                observation,
                temperature=float(temperature),
            )

            observation, reward, done, mask, info = _step_env(
                env,
                np.clip(action, -1, 1),
            )

            t += 1

            if t % video_frame_skip == 0:
                frame = _render_env_frame(
                    env,
                    width=width,
                    height=height,
                    camera_id=camera_id,
                    render_kwargs=render_kwargs,
                )
                if frame is not None:
                    frames.append(frame)

            if max_video_steps is not None and t >= int(max_video_steps):
                break

    if len(frames) == 0:
        return None

    video = np.asarray(frames)

    # Convert [T, H, W, C] -> [T, C, H, W] for wandb.Video.
    if video.ndim == 4 and video.shape[-1] in (1, 3):
        video = np.transpose(video, (0, 3, 1, 2))

    return video


def maybe_log_eval_video_to_wandb(
    *,
    use_wandb: bool,
    wandb_run,
    agent,
    env,
    step: int,
    config: Dict[str, Any],
    seed: Optional[int] = None,
):
    """
    Log evaluation rollout video to W&B when enabled.

    Config keys:
      - video_episodes: int, default 0
      - video_width/video_height: int, default 1024 for OGBench visual envs, else 512
      - video_camera_id: int | None
      - video_render_kwargs: dict, optional extra kwargs passed to render(...)
      - video_frame_skip: int, default 1 for OGBench visual envs, else 3
      - video_fps: int, default 30 for OGBench visual envs, else 20
      - video_encode_quality: int, default 10
      - video_bitrate: str | None, e.g. "12000k"
      - max_video_steps: int | None
      - video_temperature: float, default 0.0
    """
    if not use_wandb or wandb_run is None:
        return

    num_video_episodes = int(config.get("video_episodes", 0))
    if num_video_episodes <= 0:
        return

    is_visual_ogbench = "visual-" in str(config.get("env", "")) or str(config.get("dataset_name", "")) == "ogbench"
    default_video_size = 1024 if is_visual_ogbench else 512
    default_frame_skip = 1 if is_visual_ogbench else 3
    default_fps = 30 if is_visual_ogbench else 20
    camera_id = config.get("video_camera_id", None)
    if camera_id is not None:
        camera_id = int(camera_id)

    video = collect_eval_video(
        agent,
        env,
        num_video_episodes=num_video_episodes,
        video_frame_skip=int(config.get("video_frame_skip", default_frame_skip)),
        max_video_steps=config.get("max_video_steps", None),
        temperature=float(config.get("video_temperature", 0.0)),
        seed=seed,
        width=int(config.get("video_width", default_video_size)),
        height=int(config.get("video_height", default_video_size)),
        camera_id=camera_id,
        render_kwargs=config.get("video_render_kwargs", None),
    )

    if video is None:
        print(
            "W&B video logging requested, but no RGB frames were captured. "
            "Check that the environment supports rgb_array rendering.",
            flush=True,
        )
        return

    try:
        import wandb

        fps = int(config.get("video_fps", default_fps))
        video_path = _encode_video_mp4(
            video,
            fps=fps,
            quality=int(config.get("video_encode_quality", 10)),
            bitrate=config.get("video_bitrate", None),
            output_dir=getattr(wandb_run, "dir", None),
        )
        video_payload = video_path if video_path is not None else video

        wandb.log(
            {
                "eval/video": wandb.Video(
                    video_payload,
                    fps=fps,
                    format="mp4",
                )
            },
            step=step,
        )
    except Exception as e:
        print(f"Failed to log W&B eval video: {e}", flush=True)
