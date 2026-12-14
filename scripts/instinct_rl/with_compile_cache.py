"""Launch PGMT with a private compiler cache, optionally seeded by a completed run."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

CACHE_DIRECTORIES = {
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "TRITON_CACHE_DIR": "triton",
    "CUDA_CACHE_PATH": "cuda",
    "WARP_CACHE_PATH": "warp",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-cache", type=Path, help="Cache from an earlier run on the same GPU and software stack")
    parser.add_argument("destination", type=Path, help="New cache directory shared by ranks of this run")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Training command, e.g. torchrun with its arguments")
    args = parser.parse_args()
    if not args.command:
        parser.error("A training command is required")
    destination = args.destination.resolve()
    source = args.from_cache.resolve() if args.from_cache else None
    if destination.exists() or (source and destination.is_relative_to(source)):
        parser.error("Choose a new cache directory outside the source cache")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish all four directories together before launching any DDP rank.
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "cache"
        staging.mkdir()
        for name in CACHE_DIRECTORIES.values():
            if source:
                shutil.copytree(source / name, staging / name)
            else:
                (staging / name).mkdir()
        staging.rename(destination)
    os.environ.update({key: str(destination / name) for key, name in CACHE_DIRECTORIES.items()})
    os.execvp(args.command[0], args.command)


if __name__ == "__main__":
    main()
