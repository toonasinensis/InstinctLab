import os
from dataclasses import asdict
from pathlib import Path

from isaaclab.envs.mdp import randomize_actuator_gains, randomize_rigid_body_mass
from isaaclab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from instinctlab.assets.t3_27 import T3_27_ACTION_SCALE, T3_27_CFG, T3_27_JOINT_NAMES, T3_27_TRACKED_BODIES
from instinctlab.tasks.shadowing.pgmt import flat_transition_terrain
from instinctlab.tasks.shadowing.pgmt.mdp.motion import PGMTGroupedH5MotionCfg
from instinctlab.tasks.shadowing.pgmt.mdp.terrain_observations import foothold_joint_reference
from instinctlab.tasks.shadowing.pgmt.mdp.terrain_terminations import (
    stair_lane_exit,
    stair_lane_time_out,
    terrain_sample_fault,
)
from instinctlab.tasks.shadowing.pgmt.pgmt_env_cfg import PGMTSceneCfg
from instinctlab.tasks.shadowing.pgmt.stair_lane_terrain import CLEAN_LANE_NAME, LANE_NAME, StairLaneTerrainCfg
from instinctlab.tasks.shadowing.pgmt.supermimic.config import ContactRewardCfg

from ..g1.pgmt_scan187_cfg import G1PGMTScan187EnvCfg
from ..g1.pgmt_shadowing_cfg import configure_tracking_joints, motion_reference_cfg
from ..g1.pgmt_supermimic_cfg import G1PGMTSuperMimicCfg, HeightScanActorCfg

T3_27_MOTION_H5 = os.environ.get(
    "PGMT_T3_27_MOTION_H5",
    "~/project_2026/supermimic/data/motions/T3_27/soma_0.6/moving_upright_middlespeed.h5",
)
T3_27_FORWARD_MOTION_H5 = os.environ.get(
    "PGMT_T3_27_SHARED_MOTION_H5",
    str(
        Path(__file__).resolve().parents[9]
        / "InstinctLab-local/datasets/motion_matching/6cd00dcc286f/motion_matching_10h.h5"
    ),
)


@configclass
class T3_27PGMTHeightScanEnvCfg(G1PGMTScan187EnvCfg):
    scene: PGMTSceneCfg = PGMTSceneCfg(
        num_envs=4096,
        robot=T3_27_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
        motion_reference=motion_reference_cfg.replace(
            robot_model_path=T3_27_CFG.spawn.asset_path,
            link_of_interests=list(T3_27_TRACKED_BODIES),
            symmetric_augmentation_joint_names=list(T3_27_JOINT_NAMES),
            motion_buffers={"SOMA": PGMTGroupedH5MotionCfg(path=T3_27_MOTION_H5)},
        ),
    )
    mdp_schema: str = "pgmt-t3-27-heightscan-v1"

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_buffer_name = "SOMA"
        self.commands.motion.hand_body_names = ("left_wrist_roll_link", "right_wrist_roll_link")
        self.commands.motion.impact_body_names = ("pelvis", "waist_yaw_link")
        self.commands.motion.curriculum_motion_end_min_s = 5.0
        self.observations.policy.joint_pos_ref.func = foothold_joint_reference
        self.observations.policy.joint_vel_ref.func = foothold_joint_reference
        self.observations.policy.joint_vel_ref.params["derivative"] = True
        self.run_name = "T3_27HeightScan"

    def _configure_tracking_joints(self):
        configure_tracking_joints(self, T3_27_JOINT_NAMES, T3_27_ACTION_SCALE)


@configclass
class T3_27HeightScanActorCfg(HeightScanActorCfg):
    non_terrain_width: int = 1574
    zero_height_scan: bool = False


@configclass
class T3_27PGMTFlatTransitionEnvCfg(T3_27PGMTHeightScanEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        motion = self.commands.motion
        motion.flat_transition_terrain = flat_transition_terrain.configure(self.scene.terrain.terrain_generator)
        motion.spawn_center_region_width = flat_transition_terrain.CENTER_WIDTH_M
        motion.off_platform_half_width = motion.spawn_center_region_width / 2


@configclass
class T3_27PGMTFlatTransitionBoxesEnvCfg(T3_27PGMTFlatTransitionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        terrains = self.scene.terrain.terrain_generator.sub_terrains
        boxes = flat_transition_terrain.DiscreteLowBoxesTerrainCfg(proportion=0.1, active_width=12.4)
        terrains["boxes"] = boxes
        terrains["rough"].proportion -= boxes.proportion
        for name in ("stairs_up", "stairs_down"):
            terrains[name].step_height_range = (0.02, 0.25)
        self.commands.motion.flat_transition_terrain["boxes"] = dict(
            active_width_m=boxes.active_width,
            height_base_m=boxes.height_base,
            height_gain_m=boxes.height_gain,
            obstacle_size_range_m=boxes.obstacle_size_range,
            num_obstacles=boxes.num_obstacles,
            horizontal_scale_m=boxes.horizontal_scale,
            vertical_scale_m=boxes.vertical_scale,
        )


@configclass
class T3_27PGMTFlatTransitionStairLaneEnvCfg(T3_27PGMTFlatTransitionBoxesEnvCfg):
    stair_lane_episode_length_s: float = 30.0

    def __post_init__(self):
        super().__post_init__()
        generator = self.scene.terrain.terrain_generator
        lane = StairLaneTerrainCfg(proportion=1 / generator.num_cols)
        generator.sub_terrains[LANE_NAME] = lane
        generator.sub_terrains[CLEAN_LANE_NAME] = lane.replace(clutter_enabled=False)
        generator.num_cols += 2
        motion = self.commands.motion
        motion.flat_warmup = False
        motion.flat_transition_terrain[LANE_NAME] = dict(
            tread_depth_m=lane.tread_depth,
            riser_range_m=lane.riser_range,
            width_range_m=lane.width_range,
            cycles=lane.cycles,
            steps_per_flight=lane.steps_per_flight,
            landing_jitter_m=lane.landing_jitter,
            clear_width_m=lane.clear_width,
            clutter_half_width_m=lane.clutter_half_width,
            clutter_piece_size_m=lane.clutter_piece_size,
            clutter_height_range_m=lane.clutter_height_range,
            episode_length_s=self.stair_lane_episode_length_s,
            clutter_enabled=lane.clutter_enabled,
        )
        motion.flat_transition_terrain[CLEAN_LANE_NAME] = {
            **motion.flat_transition_terrain[LANE_NAME],
            "clutter_enabled": False,
        }
        buffer = self.scene.motion_reference.motion_buffers["SOMA"]
        buffer.path = T3_27_FORWARD_MOTION_H5
        buffer.motion_name_prefixes = ("forward_constant_", "forward_variable_")
        self.terminations.terrain_sample_fault = TerminationTermCfg(func=terrain_sample_fault)
        self.terminations.stair_lane_exit = TerminationTermCfg(func=stair_lane_exit)
        self.terminations.time_out = TerminationTermCfg(
            func=stair_lane_time_out, time_out=True, params={"ordinary_s": self.episode_length_s}
        )
        self.episode_length_s = self.stair_lane_episode_length_s


@configclass
class T3_27PGMTStairTopStandingEnvCfg(T3_27PGMTFlatTransitionStairLaneEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.stair_top_standing_probability = 0.25
        self.scene.motion_reference.motion_buffers["SOMA"].standing_first_frames = (
            "forward_constant_049",
            "forward_constant_096",
            "forward_variable_069",
            "forward_variable_172",
            "forward_variable_227",
        )


@configclass
class T3_27PGMTSuperMimicCfg(G1PGMTSuperMimicCfg):
    policy: T3_27HeightScanActorCfg = T3_27HeightScanActorCfg()
    actor_height_scan_hz: float | None = None
    actor_height_scan_noise_std_m: float = 0.0
    actor_height_scan_random_phase: bool = False
    actor_height_scan_flat_zero_probability: float = 0.0
    actor_height_scan_delay_range_ms: tuple[float, float] | None = None
    horizontal_push: dict = dict(
        max_delta_speed=0.0, episode_probability=0.5, first_seconds=(2.0, 4.0), repeat_seconds=(4.0, 7.0)
    )
    resume_with_flat_transition_terrain: bool = False
    actor_elevation_map: dict = dict(
        enabled=False,
        vertical_offset_m=0.0,
        vertical_noise_m=0.0,
        roll_pitch_tilt_m=0.0,
        yaw_rotation_rad=0.0,
        repeat_probability=0.0,
        standing_noise_m=0.0,
        standing_foot_radius_m=0.26,
        side_noise_m=0.0,
        center_half_width_m=0.20,
        flat_noise_m=0.0,
        flat_turn_noise_m=0.0,
        flat_turn_noise_probability=0.5,
        other_flat_episode_probability=0.0,
    )
    foot_contact: dict = dict(asdict(ContactRewardCfg()), max_foot_vertices=32)
    experiment_name: str = "t3_27_pgmt_supermimic"
    run_name: str = "T3_27HeightScan"


@configclass
class T3_27PGMTPacketEnvCfg(T3_27PGMTFlatTransitionStairLaneEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        from ...offline_mm.buffer import PacketMotionCfg
        from ...offline_mm.command import PacketCommand, packet_end

        generator = self.scene.terrain.terrain_generator
        generator.num_cols = 4
        generator.size = (26.4, 26.4)
        terrains = generator.sub_terrains
        generator.sub_terrains = {key: terrains[key] for key in ("flat", LANE_NAME, CLEAN_LANE_NAME)}
        terrains["flat"].proportion = 0.5
        for name in LANE_NAME, CLEAN_LANE_NAME:
            lane = terrains[name]
            lane.proportion = 0.25
            lane.landing_jitter = 0.0
            lane.width_range = (1.2, 1.2)
            contract = self.commands.motion.flat_transition_terrain[name]
            contract.update(landing_jitter_m=0.0, width_range_m=(1.2, 1.2))
        self.commands.motion.class_type = PacketCommand
        self.scene.motion_reference.motion_buffers = {
            "SOMA": PacketMotionCfg(path=os.environ.get("PGMT_MM_PACKETS", ""))
        }
        self.terminations.motion_end.func = packet_end


@configclass
class T3_27PGMTTorsoDREnvCfg(T3_27PGMTPacketEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.base_com.params["com_range"]["x"] = (-0.05, 0.05)
        self.events.randomize_rigid_body_mass = EventTermCfg(
            func=randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "mass_distribution_params": (-4.0, 4.0),
                "operation": "add",
                "distribution": "uniform",
                "min_mass": 1e-6,
            },
        )


@configclass
class T3_27PGMTTurnClearanceEnvCfg(T3_27PGMTPacketEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        from ...offline_mm.turn_clearance import TurnClearanceCommand, turn_swing_clearance

        self.commands.motion.class_type = TurnClearanceCommand
        self.rewards.auxiliary.turn_swing_clearance = RewardTermCfg(
            func=turn_swing_clearance, weight=-1.0, params={"scale_m": 0.02}
        )


@configclass
class T3_27PGMTTurnFootTrackingEnvCfg(T3_27PGMTTorsoDREnvCfg):
    def __post_init__(self):
        super().__post_init__()
        from ...offline_mm.turn_clearance import (
            TurnFootTrackingCommand,
            turn_contact,
            turn_orientation,
            turn_swing_clearance,
        )

        self.commands.motion.class_type = TurnFootTrackingCommand
        self.rewards.auxiliary.turn_contact = RewardTermCfg(func=turn_contact, weight=-1.5)
        self.rewards.auxiliary.turn_orientation = RewardTermCfg(
            func=turn_orientation, weight=-1.0, params={"scale_rad": 0.35}
        )
        self.rewards.auxiliary.turn_swing_clearance = RewardTermCfg(
            func=turn_swing_clearance, weight=-0.5, params={"scale_m": 0.02}
        )


@configclass
class T3_27PGMTTurnFootTrackingPDGainsEnvCfg(T3_27PGMTTurnFootTrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_actuator_gains = EventTermCfg(
            func=randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "stiffness_distribution_params": (0.8, 1.2),
                "damping_distribution_params": (0.8, 1.2),
                "operation": "scale",
                "distribution": "uniform",
            },
        )


@configclass
class T3_27PGMTPacketRunnerCfg(T3_27PGMTSuperMimicCfg):
    runner_class_name: str = "instinctlab.tasks.shadowing.pgmt.offline_mm.runner:PacketRunner"


@configclass
class T3_27PGMTSSRPacketRunnerCfg(T3_27PGMTPacketRunnerCfg):
    runner_class_name: str = "instinctlab.tasks.shadowing.pgmt.ssr_v3.runner:SSRPacketRunner"
    ssr_imagination_batch_size: int = 8192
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
        support_resolution=0.025,
        gaussian_radius_cells=4,
        swing_smoothing=0.02,
        yaw_bins=16,
        stance_radius_cells=3,
    )
