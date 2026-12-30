"""The default for new training must never silently change checkpoint precision."""

import torch
import unittest
import yaml
from pathlib import Path
from tempfile import TemporaryDirectory

from instinctlab.utils.instinct_rl_cli import resolve_train_cfg


class ResumeExecutionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.checkpoint = Path(directory.name) / "model_60.pt"
        self.height = "Instinct-PGMT-SuperMimic-G1-Newton-v0"
        self.depth = "Instinct-PGMT-SuperMimicD0Temporal-G1-Newton-v0"

    def save_agent(self, **settings):
        params = self.checkpoint.parent / "params"
        params.mkdir(exist_ok=True)
        (params / "agent.yaml").write_text(yaml.safe_dump(settings))

    def test_height_memory_defaults_only_for_fresh_p2a(self):
        for profile in ("p2a", "p2_cluster1_48g", "p2_cluster4_24g", "p1", "base"):
            _, cfg = resolve_train_cfg(self.height, ["agent.execution_profile=" + profile])
            enabled = profile.startswith("p2")
            self.assertEqual(cfg.compact_foot_field, enabled)
            self.assertEqual(cfg.deduplicate_replay, profile == "p2_cluster4_24g")
            self.assertFalse(cfg.single_stream_survival)
            self.assertEqual(cfg.supermimic["collection"]["replay_steps"], 500)
        small = "agent.execution_profile=p2_cluster4_24g"
        _, cfg = resolve_train_cfg(
            self.height, [small, "agent.compact_foot_field=false", "agent.deduplicate_replay=false"]
        )
        self.assertFalse(cfg.compact_foot_field or cfg.deduplicate_replay)
        _, cfg = resolve_train_cfg(self.height, [small, "agent.store_replay_diagnostics=true"])
        self.assertFalse(cfg.deduplicate_replay)
        _, cfg = resolve_train_cfg(self.height, [small, "env.observations.policy.last_action.scale=0.5"])
        self.assertFalse(cfg.deduplicate_replay)
        _, cfg = resolve_train_cfg(self.depth, [small])
        self.assertFalse(cfg.compact_foot_field or cfg.single_stream_survival or cfg.deduplicate_replay)
        self.save_agent(execution_profile="p2a", supermimic={"execution": {}})
        _, cfg = resolve_train_cfg(self.height, [], resume_path=self.checkpoint)
        self.assertFalse(cfg.compact_foot_field or cfg.single_stream_survival or cfg.deduplicate_replay)
        self.save_agent(execution_profile="p2a", supermimic={"execution": {}}, deduplicate_replay=True)
        _, cfg = resolve_train_cfg(self.height, [], resume_path=self.checkpoint)
        self.assertTrue(cfg.deduplicate_replay)

    def test_temporal_resume_keeps_old_single_stream_and_replay(self):
        self.save_agent(
            execution_profile="p2a", supermimic={"execution": {}}, compact_foot_field=True, single_stream_survival=True
        )
        flags = ["agent.depth.frames=32"]
        _, cfg = resolve_train_cfg(self.depth, flags, resume_path=self.checkpoint)
        self.assertTrue(cfg.single_stream_survival and cfg.compact_foot_field)
        self.assertFalse(cfg.deduplicate_replay)
        flags.extend(["agent.single_stream_survival=false", "agent.deduplicate_replay=true"])
        _, cfg = resolve_train_cfg(self.depth, flags, resume_path=self.checkpoint)
        self.assertFalse(cfg.single_stream_survival)
        self.assertTrue(cfg.deduplicate_replay)

    def test_before_profiles_preserves_base_and_recomputation(self):
        self.save_agent(
            supermimic={"execution": {"wm_bf16": True, "actor_recompute": True, "wm_recompute": True}},
            compact_foot_field=True,
            single_stream_survival=True,
        )
        for task in (self.height, self.depth):
            env, cfg = resolve_train_cfg(task, [], resume_path=self.checkpoint)
            self.assertEqual(cfg.execution_profile, "base")
            self.assertEqual(env.scene.motion_reference.motion_buffers["LAFAN"].load_chunk_frames, 0)
            self.assertTrue(cfg.compact_foot_field and cfg.single_stream_survival)
            flags = cfg.supermimic["execution"]
            self.assertTrue(flags["wm_bf16"] and flags["actor_recompute"] and flags["wm_recompute"])
            for key in ("actor_bf16", "critic_bf16", "wm_reduce_bf16", "pipeline_starts", "fused_actor"):
                self.assertFalse(flags[key])

    def test_saved_profile_overrides_and_current_cli_precedence(self):
        for profile, canonical in (("p2_cluster4_24g", "p2a"), ("cluster1_48g", "p1"), ("p2a", "p2a")):
            self.save_agent(
                execution_profile=profile,
                supermimic={"execution": {"actor_bf16": False, "wm_recompute": True}},
                compact_foot_field=True,
            )
            env, cfg = resolve_train_cfg(
                self.depth,
                ["agent.supermimic.execution.wm_recompute=false", "agent.compact_foot_field=false"],
                resume_path=self.checkpoint,
            )
            self.assertEqual(cfg.execution_profile, canonical)
            flags = cfg.supermimic["execution"]
            self.assertFalse(flags["actor_bf16"] or flags["wm_recompute"] or cfg.compact_foot_field)
            self.assertTrue(flags["critic_bf16"])
            self.assertEqual(flags["pipeline_starts"], canonical == "p2a")
            _, cfg = resolve_train_cfg(self.depth, ["agent.execution_profile=base"], resume_path=self.checkpoint)
            self.assertFalse(cfg.supermimic["execution"]["fused_actor"])

    def test_standalone_checkpoint_recovers_precision_and_foot_raster(self):
        for mixed, wm in ((False, False), (False, True), (True, True)):
            execution = {"wm_recompute": True}
            contract = {"options": {"execution": execution}}
            if wm:
                execution["wm_bf16"] = True
            if mixed:
                contract.update(actor_bf16=True, critic_bf16=True, wm_reduce_bf16=True, foot_field_units=4000)
            torch.save({"supermimic": {"contract": contract}}, self.checkpoint)
            _, cfg = resolve_train_cfg(self.height, [], resume_path=self.checkpoint)
            flags = cfg.supermimic["execution"]
            self.assertEqual(cfg.compact_foot_field, mixed)
            self.assertEqual(flags["wm_bf16"], wm)
            self.assertTrue(flags["wm_recompute"])
            for key in ("actor_bf16", "critic_bf16", "wm_reduce_bf16"):
                self.assertEqual(flags[key], mixed)
