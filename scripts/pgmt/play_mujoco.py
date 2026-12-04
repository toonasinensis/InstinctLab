"""Run the package-owned PGMT MuJoCo scene and placement viewer."""

from argparse import ArgumentParser
from pathlib import Path

if __name__ == "__main__":
    from instinctlab.tasks.shadowing.pgmt import msic

    parser = ArgumentParser(add_help=False)
    parser.add_argument("--playback-dir", type=Path)
    args, _ = parser.parse_known_args()
    if args.playback_dir is not None:
        msic.__path__.insert(0, str(args.playback_dir.resolve()))

    from instinctlab.tasks.shadowing.pgmt.msic.play import main

    main()
