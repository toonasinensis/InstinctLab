"""The optical camera is constructed directly at the G1 head; labels stay pelvis-aligned."""

import gymnasium as gym
from dataclasses import asdict
from unittest.mock import patch

import pytest

from instinctlab.tasks.shadowing.pgmt.config.g1 import pgmt_head_camera_cfg as recipe
from instinctlab.tasks.shadowing.pgmt.config.g1.pgmt_terrain_recipe_cfg import G1PGMTTerrainRecipeEnvCfg
from instinctlab.utils.urdf import urdf_importer_link_prim_path


@pytest.mark.parametrize("env_type", [recipe.G1PGMTHeadDepthEnvCfg, recipe.G1PGMTHeadDepthLafanBoxEnvCfg])
def test_only_head_camera_is_constructed_and_supervision_stays_on_pelvis(env_type):
    with patch.object(recipe, "NoisyGroupedRayCasterCameraCfg", wraps=recipe.NoisyGroupedRayCasterCameraCfg) as camera:
        cfg = env_type()
    assert camera.call_count == 1
    mount = cfg.head_camera
    path = cfg.scene.robot.spawn.asset_path
    assert mount["parent"] == "torso_link"
    assert camera.call_args.kwargs["prim_path"] == urdf_importer_link_prim_path(path, "torso_link")
    assert cfg.scene.camera.offset.pos == mount["position"]
    assert cfg.scene.camera.offset.rot == mount["rotation"]
    assert cfg.scene.camera.offset.convention == mount["convention"] == "opengl"
    assert cfg.scene.reconstruction_scanner.prim_path == urdf_importer_link_prim_path(path, "pelvis")
    assert recipe.G1PGMTHeadDepthEnvCfg.__bases__ == (G1PGMTTerrainRecipeEnvCfg,)


def test_pose_is_required_and_legacy_pelvis_task_is_not_registered():
    with pytest.raises(TypeError):
        recipe.HeadDepthSensorCfg()
    assert not any(task.startswith("Instinct-PGMT-SuperMimicDepth-G1") for task in gym.registry)


def test_r6c_defaults_only_for_height187_supermimic():
    from instinctlab.tasks.shadowing.pgmt.config.g1 import pgmt_supermimic_cfg as cfg
    from instinctlab.tasks.shadowing.pgmt.ssr_v3.config import Height187RunnerCfg, WalkRunPlainRunnerCfg

    for agent in (Height187RunnerCfg, WalkRunPlainRunnerCfg):
        assert agent().policy.class_name.endswith(":TerrainCNNActor")
    assert WalkRunPlainRunnerCfg().supermimic == asdict(cfg.full_recipe())

    for agent in (cfg.G1PGMTSuperMimicCfg, recipe.G1PGMTHeightContact5SMCfg):
        run = agent()
        assert run.policy.class_name.endswith(":CnnActor")
        execution = run.supermimic["execution"]
        assert execution["compile"] == "chain"
        assert execution["wm_bf16"] and not execution["wm_recompute"]
        assert not execution["actor_bf16"] and not execution["critic_bf16"]
        assert run.tune_newton_mesh and run.tune_newton_contacts and run.fused_foot_search
        assert not run.store_replay_diagnostics
        assert run.supermimic["collection"]["replay_steps"] == 500
        assert run.supermimic["collection"]["freeze_after"] == 200_000_000
        assert run.supermimic["dynamics"]["foot_patch"]
        wm = run.supermimic["world_model"]
        assert not wm["wm_holdout"] and wm["delayed_validation"]
        assert (wm["validation_interval"], wm["validation_batch"]) == (500, 1024)
        policy = run.supermimic["policy"]
        assert policy["window_clip"] == "suffix"
        assert policy["window_clip_threshold"] == "context"
        assert policy["window_clip_phase_rate"] == 0.0
        assert policy["window_clip_max_fraction"] == 0.25
        assert policy["terminal_value_gradient"] == 0.5
        assert policy["window_clip_dynamic"] and policy["window_clip_split_survival"]
    for agent in (
        cfg.G1PGMTSuperMimicBaselineCfg,
        cfg.G1PGMTHeight187PPOCfg,
        recipe.G1PGMTHeadDepthSMCfg,
        Height187RunnerCfg,
    ):
        run = agent()
        assert not run.tune_newton_contacts
        execution = run.supermimic["execution"]
        assert not execution["wm_bf16"] and execution["wm_recompute"]
        assert not run.supermimic["collection"]["freeze_after"]
        assert not run.supermimic["dynamics"]["foot_patch"]
        wm = run.supermimic["world_model"]
        assert wm["wm_holdout"] and not wm["delayed_validation"]
        policy = run.supermimic["policy"]
        assert policy["window_clip"] == "none"
        assert policy["terminal_value_gradient"] == 1.0
        assert not policy["window_clip_dynamic"] and not policy["window_clip_split_survival"]
