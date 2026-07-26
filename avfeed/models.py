"""Download and cache the MediaPipe model bundles.

The bundles are a few MB each and are not committed to the repo. They land in
`models/` next to the package by default, or wherever `AVFEED_MODEL_DIR` points.

    python -m avfeed.models --download
"""

from __future__ import annotations

import argparse
import os
import shutil
import urllib.request
from pathlib import Path

_BASE = "https://storage.googleapis.com/mediapipe-models"

#: name -> (url, approximate size in bytes, needed?)
BUNDLES: dict[str, tuple[str, int]] = {
    "pose_landmarker_lite.task": (
        f"{_BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        5_777_746,
    ),
    "pose_landmarker_full.task": (
        f"{_BASE}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        9_200_000,
    ),
    "hand_landmarker.task": (
        f"{_BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        7_819_105,
    ),
}

#: Bundles fetched by default. The "full" pose model is optional and only used
#: when `--pose-model full` is passed.
DEFAULT_BUNDLES = ("pose_landmarker_lite.task", "hand_landmarker.task")

POSE_MODELS = {"lite": "pose_landmarker_lite.task", "full": "pose_landmarker_full.task"}


def model_dir() -> Path:
    env = os.environ.get("AVFEED_MODEL_DIR")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parent.parent / "models"


def bundle_path(name: str) -> Path:
    return model_dir() / name


def is_cached(name: str) -> bool:
    p = bundle_path(name)
    # A truncated download is worse than a missing one, so sanity-check the size.
    return p.is_file() and p.stat().st_size > 1_000_000


def fetch(name: str, *, force: bool = False, quiet: bool = False) -> Path:
    """Download a bundle if it is not already cached; return its path."""
    if name not in BUNDLES:
        raise KeyError(f"unknown model bundle {name!r}; known: {sorted(BUNDLES)}")
    dest = bundle_path(name)
    if is_cached(name) and not force:
        return dest
    url, _size = BUNDLES[name]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if not quiet:
        print(f"  downloading {name} ...", flush=True)
    with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.replace(dest)
    if not quiet:
        print(f"  saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def ensure(names: tuple[str, ...] = DEFAULT_BUNDLES, *, quiet: bool = False) -> dict[str, Path]:
    return {n: fetch(n, quiet=quiet) for n in names}


def require(name: str) -> Path:
    """Return a cached bundle's path, with a helpful error if it is missing."""
    if not is_cached(name):
        raise FileNotFoundError(
            f"model bundle {name!r} not found in {model_dir()}.\n"
            f"Run:  python -m avfeed.models --download"
        )
    return bundle_path(name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="manage MediaPipe model bundles")
    ap.add_argument("--download", action="store_true", help="fetch the default bundles")
    ap.add_argument("--all", action="store_true", help="fetch every known bundle")
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    args = ap.parse_args(argv)

    names = tuple(BUNDLES) if args.all else DEFAULT_BUNDLES
    print(f"model dir: {model_dir()}")
    if args.download or args.all:
        for n in names:
            fetch(n, force=args.force)
    for n in BUNDLES:
        state = "cached" if is_cached(n) else "missing"
        print(f"  [{state}] {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
