"""Height187/Contact5/Boxes20 recipe, with only walk and run references."""

from dataclasses import asdict

from isaaclab.utils import configclass

from instinctlab.tasks.shadowing.pgmt.config.g1.pgmt_head_camera_cfg import (
    G1PGMTHeightContact5SMCfg,
    G1PGMTHeightLafanBoxEnvCfg,
)
from instinctlab.tasks.shadowing.pgmt.config.g1.pgmt_supermimic_cfg import HeightScanActorCfg, full_recipe

WALK_RUN = (
    "run1_subject2",
    "run1_subject5",
    "run2_subject1",
    "run2_subject4",
    "walk1_subject1",
    "walk1_subject2",
    "walk1_subject5",
    "walk2_subject1",
    "walk2_subject3",
    "walk2_subject4",
    "walk3_subject1",
    "walk3_subject2",
    "walk3_subject3",
    "walk3_subject4",
    "walk3_subject5",
    "walk4_subject1",
)


@configclass
class WalkRunEnvCfg(G1PGMTHeightLafanBoxEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.motion_reference.motion_buffers["LAFAN"].motion_names = list(WALK_RUN)
        self.run_name = "Height187_WalkRun_OnlineSSR"


@configclass
class WalkRunRunnerCfg(G1PGMTHeightContact5SMCfg):
    policy: HeightScanActorCfg = HeightScanActorCfg()
    supermimic: dict = asdict(full_recipe())
    runner_class_name: str = "instinctlab.tasks.shadowing.pgmt.ssr_walkrun.runner:SSRRunner"
    # Execution-only chunking; kept separate from the checkpoint's SSR reward/learning contract.
    ssr_imagination_batch_size: int = 4096
    ssr: dict = dict(
        weight=0.25,
        holdout_stride=8,
        refresh_interval=10,
        updates_per_refresh=20,
        batch_size=1024,
        label_steps=200,
        max_contact_steps=100,
        min_updates=20,
        max_validation_error=0.12,
        learning_rate=5e-4,
        reward_variance=0.0625,
        height_tolerance=0.02,
        stance_mode="soft_height",
        stance_height_scale=0.02,
        stance_boundary_scale=0.01,
        gaussian_radius_cells=3,
    )
    experiment_name: str = "pgmt_ssr_walkrun"
    run_name: str = "Height187_WalkRun_OnlineSSR"
