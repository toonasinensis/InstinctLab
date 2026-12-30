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
    def test_new_runs_use_p2a_and_resume_inherits_saved_execution(self):
        command = [sys.executable, str(SCRIPTS / "d0_matrix.py"), "T6-ONLINE", "--logroot", "runs"]

        def args(*extra):
            return shlex.split(subprocess.check_output([*command, *extra], text=True))

        self.assertEqual(args(), args("--execution-profile", "p2a"))
        self.assertIn("agent.execution_profile=p2a", args())
        self.assertIn("agent.single_stream_survival=true", args("--single-stream"))
        for profile in ("p2a", "p2_cluster1_48g", "p2_cluster4_24g"):
            self.assertFalse(
                any(x.startswith("agent.single_stream_survival=") for x in args("--execution-profile", profile))
            )
        for profile in ("base", "p1", "cluster4_24g"):
            self.assertIn("agent.single_stream_survival=true", args("--execution-profile", profile))
        resume = ["--resume-preflight", "old/train/model_60.pt"]
        resumed = args(*resume)
        self.assertIn("--resume", resumed)
        for field in (
            "execution_profile",
            "supermimic.execution",
            "single_stream_survival",
            "compact_foot_field",
            "deduplicate_replay",
        ):
            self.assertFalse(any(x.startswith(f"agent.{field}") for x in resumed))
        custom = args(*resume, "--fp32-foot", "--no-single-stream", "--no-recompute", "--deduplicate-replay")
        self.assertIn("agent.deduplicate_replay=true", custom)
        self.assertIn("agent.deduplicate_replay=false", args("--no-deduplicate-replay"))
        self.assertIn("agent.single_stream_survival=false", custom)
        self.assertIn("agent.compact_foot_field=false", custom)
        self.assertIn("agent.supermimic.execution.wm_recompute=false", custom)
        original = args("--execution-profile", "base")
        self.assertIn("agent.execution_profile=base", original)
        self.assertIn("agent.supermimic.execution.wm_recompute=true", original)
        for profile in ("p1", "p2a", "cluster1_48g", "p2_cluster4_24g"):
            option = ["--execution-profile", profile]
            fast = args(*option)
            self.assertIn(f"agent.execution_profile={profile}", fast)
            self.assertNotEqual(fast[fast.index("--logroot") + 1], original[original.index("--logroot") + 1])
            self.assertFalse(any(x.startswith("agent.supermimic.execution.wm_recompute=") for x in fast))
            for flag in ("--num_envs", "--max_iterations", "--seed", "--task"):
                self.assertEqual(original[original.index(flag) + 1], fast[fast.index(flag) + 1])
            self.assertEqual(
                [x for x in original if x.startswith("agent.depth.")], [x for x in fast if x.startswith("agent.depth.")]
            )
            for flag, value in (("--recompute", "true"), ("--no-recompute", "false")):
                self.assertIn(f"agent.supermimic.execution.wm_recompute={value}", args(*option, flag))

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
                self.assertEqual("agent.single_stream_survival=true" in args, recipe == "T6-EMA")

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
