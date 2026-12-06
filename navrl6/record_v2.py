"""Record the second batch of three reference videos (``*_v2.mp4``).

These three videos reuse the same arena, robot start / goal assignment,
obstacle classes, reward, policy interface and rendering style as the first
batch.  What distinguishes them is:

* a fixed per-scenario seed recovered from the video first frame
  (``config.V2_SEEDS``);
* a 200-step episode horizon (``config.MAX_STEPS_V2``) instead of 160.

The module exposes :func:`record_all_v2`, which reproduces

``videos/NavRL6_S1_Static_v2.mp4``,
``videos/NavRL6_S2_Dynamic_v2.mp4``,
``videos/NavRL6_S3_Mixed_v2.mp4``

deterministically.  It is also wired to the CLI sub-command ``record-v2`` in
:mod:`navrl6.run`.
"""

from __future__ import annotations

from pathlib import Path

from . import config
from .environment import MultiRobotNavEnv
from .evaluation import ReactivePolicy
from .visualization import record_video

# v2 scenario alias -> reference video file name stored under ``videos/``.
V2_VIDEOS: list[tuple[str, str]] = [
    ("static_v2", config.V2_VIDEO_FILES["static_v2"]),
    ("dynamic_v2", config.V2_VIDEO_FILES["dynamic_v2"]),
    ("mixed_v2", config.V2_VIDEO_FILES["mixed_v2"]),
]


def record_all_v2(
    out_dir: str | Path = "videos",
    policy=None,
    fps: int = 30,
) -> list[Path]:
    """Record all three v2 reference videos into ``out_dir``.

    Parameters
    ----------
    out_dir : str or Path
        Directory the MP4 files are written to (created if missing).
    policy : optional
        Controller exposing ``act(obs, env) -> actions``.  Defaults to the
        :class:`~navrl6.evaluation.ReactivePolicy` baseline, the same policy
        interface used for the first-batch reference videos.
    fps : int
        Video frame rate forwarded to the matplotlib FFmpeg writer.

    Returns
    -------
    list[Path]
        Paths of the three written videos, in static / dynamic / mixed order.
    """
    policy = policy or ReactivePolicy()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for scenario, filename in V2_VIDEOS:
        env = MultiRobotNavEnv(scenario=scenario)
        out_path = out_dir / filename
        record_video(env, policy, out_path, fps=fps)
        written.append(out_path)

    return written
