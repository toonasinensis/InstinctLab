"""SSR v3 configurations for WalkRunPlain and the default Height187 task."""

import os
from dataclasses import asdict

from isaaclab.utils import configclass

from instinctlab.tasks.shadowing.pgmt.config.g1.pgmt_supermimic_cfg import (
    G1PGMTSuperMimicCfg,
    HeightScanActorCfg,
    full_recipe,
)
from instinctlab.tasks.shadowing.pgmt.ssr_walkrun.config import WalkRunEnvCfg, WalkRunRunnerCfg

# Prepared by ssr_v3/prepare_dataset.py: named/ (NPZ + joint/body names), contacts/, manifest.json.
DATA = os.environ.get("PGMT_WALKRUN_PLAIN_DATA", os.path.expanduser("~/Datasets/g1_walk_run_plain"))


@configclass
class WalkRunPlainEnvCfg(WalkRunEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        motion = self.scene.motion_reference.motion_buffers["LAFAN"]
        motion.path = f"{DATA}/named"
        motion.manifest = f"{DATA}/manifest.json"
        motion.motion_names = None  # Every manifest entry.
        self.commands.motion.contact_labels_dir = f"{DATA}/contacts"
        self.run_name = "Height187_WalkRunPlain_SSRv3"


@configclass
class WalkRunPlainRunnerCfg(WalkRunRunnerCfg):
    runner_class_name: str = "instinctlab.tasks.shadowing.pgmt.ssr_v3.runner:SSRRunnerV3"
    # Execution-only (not part of the SSR checkpoint contract): imagined SSR chunk rows and
    # whole actor-update CUDA Graph capture with SSR (validated by ssr_v3/parity.py).
    ssr_imagination_batch_size: int = 32768
    ssr_actor_cuda_graph: bool = True
    ssr: dict = dict(
        weight=2.0,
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
        # v3: 2.5cm support raster (10cm swing stencil), swing sigma floor, penalty form in GuidanceV3.
        support_resolution=0.025,
        gaussian_radius_cells=4,
        swing_smoothing=0.02,
        # Precomputed footprint support table (uint8, per foot and yaw bin) and a smaller
        # stance stencil (sigma=2cm -> 3 cells covers 3.75 sigma); execution-motivated.
        yaw_bins=16,
        stance_radius_cells=3,
    )
    experiment_name: str = "pgmt_ssr_v3"
    run_name: str = "Height187_WalkRunPlain_SSRv3"


_SSR_V3_DEFAULTS = WalkRunPlainRunnerCfg()


@configclass
class Height187RunnerCfg(G1PGMTSuperMimicCfg):
    """Apply SSR v3 to the default Height187 task and its SuperMimic runner settings."""

    policy: HeightScanActorCfg = HeightScanActorCfg()
    supermimic: dict = asdict(full_recipe(l3b=False))
    runner_class_name: str = _SSR_V3_DEFAULTS.runner_class_name
    tune_newton_contacts: bool = False
    ssr_imagination_batch_size: int = _SSR_V3_DEFAULTS.ssr_imagination_batch_size
    ssr_actor_cuda_graph: bool = _SSR_V3_DEFAULTS.ssr_actor_cuda_graph
    ssr: dict = _SSR_V3_DEFAULTS.ssr
    experiment_name: str = "pgmt_ssr_v3_height187"
    run_name: str = "Height187_D1S2_SSRv3"

    def __post_init__(self):
        super().__post_init__()
        self.supermimic["collection"]["replay_steps"] = 500
