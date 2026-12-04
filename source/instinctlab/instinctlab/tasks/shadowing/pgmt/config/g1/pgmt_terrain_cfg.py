"""Unpaired LAFAN terrain adaptation; inherits the validated stage-one robot and observations."""

import os

import isaaclab.envs.mdp as mdp
from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass

from instinctlab.managers import MultiRewardCfg
from instinctlab.tasks.shadowing.pgmt.mdp import terrain_observations as obs
from instinctlab.tasks.shadowing.pgmt.mdp import terrain_rewards as rew
from instinctlab.tasks.shadowing.pgmt.mdp import terrain_terminations as done
from instinctlab.tasks.shadowing.pgmt.mdp.terrain_commands import (
    TerrainMotionCfg,
    reset_on_terrain,
    set_newton_terrain_margin,
)
from instinctlab.tasks.shadowing.pgmt.terrain_cfg import make_pgmt_terrain_cfg
from instinctlab.tasks.utils.backends import backend_preset

from .pgmt_shadowing_cfg import MOTION_FOLDER, G1PGMTShadowingEnvCfg


@configclass
class RewardTerms:
    pass


@configclass
class TerrainRewardsCfg(MultiRewardCfg):
    upper = RewardTerms()
    lower = RewardTerms()
    auxiliary = RewardTerms()
    terrain = RewardTerms()


@configclass
class TerrainTerminationsCfg:
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    initial_time_out: TerminationTermCfg | None = None
    motion_end = TerminationTermCfg(func=done.motion_end, time_out=True)
    tile_exit = TerminationTermCfg(func=done.tile_exit, time_out=True)
    terrain_sample_fault: TerminationTermCfg | None = None
    stair_lane_exit: TerminationTermCfg | None = None
    terrain_ray_miss = TerminationTermCfg(func=done.terrain_ray_miss)
    root_height = TerminationTermCfg(func=done.height_failure, params={"threshold": 0.4})
    root_tilt = TerminationTermCfg(func=done.tilt_failure, params={"threshold": 1.0})
    body_error = TerminationTermCfg(func=done.body_failure, params={"threshold": 0.65})


@configclass
class G1PGMTTerrainEnvCfg(G1PGMTShadowingEnvCfg):
    flat_precheck: bool = False
    mdp_schema: str = "pgmt-lafan-terrain-v1"

    def __post_init__(self):
        super().__post_init__()
        if not self.flat_precheck:
            # Ground 9 mm + robot 1 mm; retain the original robot self-collision margins.
            self.events.terrain_contact_margin = backend_preset(
                None,
                newton=EventTermCfg(func=set_newton_terrain_margin, mode="prestartup", params={"margin": 0.009}),
            )
            self.scene.terrain.terrain_type = "generator"
            self.scene.terrain.terrain_generator = make_pgmt_terrain_cfg()
            self.scene.terrain.max_init_terrain_level = 0
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/pelvis",
            offset=RayCasterCfg.OffsetCfg(pos=(0, 0, 20)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[2.0, 2.0], ordering="yx"),
            mesh_prim_paths=["/World/ground"],
            # Newton must exclude the carrier robot from the terrain-only scan.
            global_world_only=True,
            update_period=0.02,
            debug_vis=False,
        )
        self.commands.motion = TerrainMotionCfg(
            contact_labels_dir=os.environ.get("PGMT_CONTACT_LABELS", f"{MOTION_FOLDER}/contacts"),
            enable_terrain_curriculum=not self.flat_precheck,
            enable_tolerance=not self.flat_precheck,
        )
        self.observations.policy.motion_orientation.func = obs.orientation
        self.observations.policy.motion_height.func = obs.clearance
        self.observations.policy.corrected_velocity = ObservationTermCfg(func=obs.velocity)
        self.observations.policy.terrain = ObservationTermCfg(func=obs.elevation)
        self.observations.critic.state.func = obs.critic_state
        self.events.reset_robot.func = reset_on_terrain
        self.events.reset_robot.params = {}
        self.events.bin_fail_counter_smoothing = None
        self.curriculum.beyond_adaptive_sampling = None
        self.monitors = RewardTerms()
        self.rewards = TerrainRewardsCfg()
        stds = dict(
            position=0.3,
            orientation=0.4,
            linear_velocity=1.0,
            angular_velocity=3.14,
            joint_position=0.5,
            joint_velocity=5.0,
        )
        for group, weights in (("upper", (1, 1, 0.5, 0.5, 1, 0.5)), ("lower", (0.5, 2, 0.5, 0.5, 0.5, 0.5))):
            for (quantity, std), weight in zip(stds.items(), weights):
                setattr(
                    getattr(self.rewards, group),
                    quantity,
                    RewardTermCfg(
                        func=rew.tracking, weight=weight, params=dict(group=group, quantity=quantity, std=std)
                    ),
                )
        for quantity, weight, std in (
            ("root_orientation", 0.5, 0.4),
            ("root_velocity", 2.0, 1.0),
            ("floating_anchor", 1.0, 0.3),
            ("vertical_acceleration", -0.001, 1.0),
            ("ee_acceleration", -0.001, 1.0),
            ("action_rate", -0.05, 1.0),
            ("joint_limits", -15.0, 1.0),
            ("undesired_contact", -0.1, 1.0),
            ("impact", -1e-5, 1.0),
        ):
            setattr(
                self.rewards.auxiliary,
                quantity,
                RewardTermCfg(func=rew.auxiliary, weight=weight, params=dict(quantity=quantity, std=std)),
            )
        for quantity, weight in (
            ("touchdown", 10.0),
            ("match", 1.5),
            ("slip", -1.0),
            ("stumble", -20.0),
            ("switch", -30.0),
            ("force", -1e-6),
        ):
            setattr(
                self.rewards.terrain,
                quantity,
                RewardTermCfg(func=rew.terrain, weight=weight, params=dict(quantity=quantity)),
            )
        self.terminations = TerrainTerminationsCfg()
        self.run_name = "G1PGMTLafanTerrain"


@configclass
class G1PGMTTerrainEnvCfg_PLAY(G1PGMTTerrainEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.motion.enable_terrain_curriculum = False
        self.observations.policy.enable_corruption = False


@configclass
class G1PGMTTerrainPPOValidationEnvCfg(G1PGMTTerrainEnvCfg):
    """PPO-only diagnostic preset; all individual terrain difficulty ranges are unchanged."""

    def __post_init__(self):
        super().__post_init__()
        # Larger batches exposed truncated MuJoCo Warp constraints with the native 384-row buffer.
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 1024
        proportions = dict(flat=0.2, slope_up=0.1, slope_down=0.1, stairs_up=0.2, stairs_down=0.2, boxes=0.0, rough=0.2)
        for name, proportion in proportions.items():
            self.scene.terrain.terrain_generator.sub_terrains[name].proportion = proportion
        lafan = self.scene.motion_reference.motion_buffers.get("LAFAN")
        if lafan is not None:
            lafan.motion_names = ["dance1_subject2"]
        self.run_name = "G1PGMTDance1Subject2TerrainPPO"


@configclass
class G1PGMTTerrainPPOValidationEnvCfg_PLAY(G1PGMTTerrainPPOValidationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.motion.enable_terrain_curriculum = False
        self.observations.policy.enable_corruption = False


@configclass
class G1PGMTTerrainPPONoForceEnvCfg(G1PGMTTerrainPPOValidationEnvCfg):
    """Remove force-dependent objectives, retaining contact-state objectives."""

    mdp_schema: str = "pgmt-lafan-terrain-no-force-v1"

    def __post_init__(self):
        super().__post_init__()
        self.rewards.auxiliary.impact = None
        self.rewards.terrain.stumble = None
        self.rewards.terrain.force = None
        self.run_name = "G1PGMTDance1Subject2PPONoForce"


@configclass
class G1PGMTTerrainPPONoForceEnvCfg_PLAY(G1PGMTTerrainPPONoForceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.motion.enable_terrain_curriculum = False
        self.observations.policy.enable_corruption = False


@configclass
class G1PGMTTerrainPPONoContactForceEnvCfg(G1PGMTTerrainPPONoForceEnvCfg):
    """Remove contact/force objectives; retain contact data for terrain adaptation."""

    mdp_schema: str = "pgmt-lafan-terrain-no-contact-force-v1"

    def __post_init__(self):
        super().__post_init__()
        self.rewards.auxiliary.undesired_contact = None
        self.rewards.terrain = None
        self.run_name = "G1PGMTDance1Subject2PPONoContactForce"


@configclass
class G1PGMTTerrainPPONoContactForceEnvCfg_PLAY(G1PGMTTerrainPPONoContactForceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.motion.enable_terrain_curriculum = False
        self.observations.policy.enable_corruption = False


@configclass
class G1PGMTTerrainSMEnvCfg(G1PGMTTerrainPPONoContactForceEnvCfg):
    """Native observation corruption also applies to imagined policy inputs."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.enable_corruption = True
        self.terminations.initial_time_out = TerminationTermCfg(func=done.InitialTimeOut, time_out=True)
        self.run_name = "G1PGMTDance1Subject2SM"


@configclass
class G1PGMTTerrainSMEnvCfg_PLAY(G1PGMTTerrainSMEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.motion.enable_terrain_curriculum = False
        self.terminations.initial_time_out = None


@configclass
class G1PGMTTerrainFlatEnvCfg(G1PGMTTerrainEnvCfg):
    flat_precheck: bool = True


@configclass
class G1PGMTTerrainFlatEnvCfg_PLAY(G1PGMTTerrainFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
