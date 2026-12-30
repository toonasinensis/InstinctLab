"""Depth Base v2.0 launch and frozen-policy capture contracts."""

import inspect
import runpy
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[4] / "scripts" / "pgmt"


class TemporalCliTest(unittest.TestCase):
    def test_hoi_preflight_chain(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "model_50000.pt"
            checkpoint.touch()
            command = [
                sys.executable,
                str(SCRIPTS / "d0_matrix.py"),
                "T6-ONLINE",
                "--stage",
                "preflight",
                "--seed",
                "42",
                "--hoi",
                "r1",
                "--hoi-from",
                str(checkpoint),
                "--logroot",
                str(root / "dry"),
            ]
            first, second = [shlex.split(s) for s in subprocess.check_output(command, text=True).splitlines()]
            for cmd, stop in ((first, "50060"), (second, "50090")):
                self.assertIn("--nproc-per-node=4", cmd)
                self.assertEqual(cmd[cmd.index("--num_envs") + 1], "4096")
                self.assertEqual(cmd[cmd.index("--max_iterations") + 1], stop)
                self.assertIn("agent.hoi_preflight=true", cmd)
                self.assertFalse(any(x.startswith("agent.flat_warmup_updates=") for x in cmd))
            self.assertIn("agent.hoi_migrate=true", first)
            self.assertNotIn("agent.hoi_migrate=true", second)
            self.assertEqual(second[second.index("--checkpoint") + 1], "model_50060.pt")
            self.assertEqual(
                Path(second[second.index("--load_run") + 1]), Path(first[first.index("--logroot") + 1]) / "train"
            )
            self.assertNotEqual(first[first.index("--logroot") + 1], second[second.index("--logroot") + 1])
            self.assertFalse((root / "dry").exists())

    def test_released_recipes(self):
        recipes = {"T1-EMA": 32, "T6-ONLINE": 48, "T6-EMA": 48, "T4-ONLINE": 52}
        for recipe, frames in recipes.items():
            mode, source = recipe.lower().split("-")
            for seed in (42, 43):
                cmd = [
                    sys.executable,
                    str(SCRIPTS / "d0_matrix.py"),
                    recipe,
                    "--stage",
                    "long",
                    "--seed",
                    str(seed),
                    "--logroot",
                    "runs",
                ]
                args = shlex.split(subprocess.check_output(cmd, text=True))
                self.assertIn("--nproc-per-node=4", args)
                self.assertEqual(args[args.index("--num_envs") + 1], "4096")
                self.assertEqual(args[args.index("--max_iterations") + 1], "50000")
                self.assertEqual(args[args.index("--seed") + 1], str(seed))
                self.assertIn(f"agent.depth.architecture={mode}", args)
                self.assertIn(f"agent.depth.frames={frames}", args)
                self.assertIn(f"agent.depth.source={source}", args)

    def test_capture_accepts_protocol_weight_selection(self):
        cli = "instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.protocol.__main__"
        paths = "--checkpoint ckpt --env-config cfg --starts starts --output output".split()
        for mode in ("capture", "online", "ema"):
            with patch.object(sys, "argv", ["capture.py", mode, *paths]), patch(cli + ".main") as main:
                runpy.run_path(str(SCRIPTS / "temporal_capture.py"), run_name="__main__")
            args = main.call_args.args[0]
            self.assertEqual(args[args.index("--actor-weights") + 1], "ema")
            encoder = args[args.index("--encoder-weights") + 1]
            self.assertEqual(encoder, "online" if mode == "online" else "ema")
            evaluator = main.call_args.kwargs["evaluator"]
            if mode == "capture":
                bound = inspect.signature(evaluator).bind(
                    None, [], [], [], 42, {}, actor_weights="ema", encoder_weights=encoder
                )
                bound.apply_defaults()
                self.assertEqual(bound.arguments["count"], 8)
            else:
                self.assertIsNone(evaluator)
