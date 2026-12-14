"""Exercise PGMT's compiler-cache launcher through its CLI."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[4] / "scripts/instinct_rl/with_compile_cache.py"
ENV_KEYS = ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "WARP_CACHE_PATH")
PROBE = "import json, os; print(json.dumps([os.environ[k] for k in " + repr(ENV_KEYS) + "]))"


def launch(*args):
    return subprocess.run([sys.executable, SCRIPT, *args, sys.executable, "-c", PROBE], text=True, capture_output=True)


class CompileCacheTests(unittest.TestCase):
    def test_seeded_child_has_private_writable_copies(self):
        with tempfile.TemporaryDirectory() as root:
            source, target = Path(root) / "first", Path(root) / "next"
            cold = launch(source)
            cold.check_returncode()
            for p in map(Path, json.loads(cold.stdout)):
                self.assertEqual(p.parent, source)
                (p / "entry").write_text("compiled")
            warm = launch("--from-cache", source, target)
            warm.check_returncode()
            for p in map(Path, json.loads(warm.stdout)):
                self.assertEqual(p.parent, target)
                self.assertEqual((p / "entry").read_text(), "compiled")
                (p / "entry").write_text("updated")
                self.assertEqual((source / p.name / "entry").read_text(), "compiled")
            self.assertNotEqual(launch(target).returncode, 0)

    def test_failed_copy_does_not_publish_a_partial_cache(self):
        with tempfile.TemporaryDirectory() as root:
            source, target = Path(root) / "incomplete", Path(root) / "next"
            (source / "inductor").mkdir(parents=True)
            self.assertNotEqual(launch("--from-cache", source, target).returncode, 0)
            self.assertFalse(target.exists())
            launch(target).check_returncode()
