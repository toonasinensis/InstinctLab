"""将原始 LAFAN 参考动作放置到非配对地形上，并按支撑高度整体调整参考位置；恢复功能保持关闭。"""

import numpy as np
import torch
from pathlib import Path

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_inv, quat_mul, yaw_quat

from ..selection import TERRAIN_FAMILIES
from ..stair_lane_terrain import LANE_NAMES, stair_lane_position
from ..tensor_math import yaw_angle
from .platform_spawn import platform_half_extents, sample_platform_offsets
from .terrain_contacts import TerrainContacts
from .terrain_context import TerrainContext, TerrainSupportMiss
from .terrain_math import corrected_planar_velocity


def set_newton_terrain_margin(env, env_ids, margin: float):
    """Set only ground margins once the Newton model and solver exist."""
    from newton import ModelFlags

    manager = env.sim.backend_manager

    def apply_margin():
        model = manager.get_model()
        prefix = env.scene.terrain.cfg.prim_path + "/"
        shapes = [i for i, label in enumerate(model.shape_label) if label.startswith(prefix)]
        if not shapes:
            raise RuntimeError("No Newton terrain shapes found for the contact margin")
        values = model.shape_margin.numpy()
        values[shapes] = margin
        model.shape_margin.assign(values)
        manager._solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)

    manager.register_solver_init_callback(apply_margin)


class TerrainMotion(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0 <= cfg.motion_uniform_fraction <= 1 or not 0 <= cfg.motion_failure_decay < 1:
            raise ValueError("Motion uniform fraction must be in [0,1] and failure decay in [0,1)")
        if cfg.curriculum_off_platform_steps < 0:
            raise ValueError("curriculum_off_platform_steps must be nonnegative")
        minimum = cfg.curriculum_motion_end_min_s
        if minimum is not None and not 0 <= minimum <= env.max_episode_length_s:
            raise ValueError("curriculum_motion_end_min_s must be within the episode time limit")
        self.env = env
        self.robot = env.scene["robot"]
        self.reference = env.scene["motion_reference"]
        self.motion = self.reference.motion_buffers[cfg.motion_buffer_name]
        # 身体状态、接触标签及身体分组均按 link_of_interests 的顺序索引。
        self.body_ids = self.robot.find_bodies(self.reference.cfg.link_of_interests, preserve_order=True)[0]
        names = self.reference.cfg.link_of_interests
        self.foot_ids = [names.index(name) for name in cfg.foot_body_names]
        self.hand_ids = [names.index(name) for name in cfg.hand_body_names]
        self.impact_ids = [names.index(name) for name in cfg.impact_body_names]
        self.motion_anchor_body_index = names.index("pelvis")
        self.lower_ids = [i for i, n in enumerate(names) if any(s in n for s in ("hip", "knee", "ankle"))]
        self.upper_ids = [
            i for i, n in enumerate(names) if any(s in n for s in ("torso", "waist", "shoulder", "elbow", "wrist"))
        ]
        self.lower_joint_ids = [
            i for i, n in enumerate(self.robot.joint_names) if any(s in n for s in ("hip", "knee", "ankle"))
        ]
        self.upper_joint_ids = [i for i in range(self.robot.num_joints) if i not in self.lower_joint_ids]
        # 每个环境保存独立的参考动作放置变换：出生时确定 XY 平移和 yaw，运行时动态更新支撑高度。
        self.offset = torch.zeros(self.num_envs, 3, device=self.device)
        self.rotation = torch.zeros(self.num_envs, 4, device=self.device)
        self.rotation[:, 3] = 1
        self.episode_velocity_gain = None
        if cfg.shuffle_half_xy_correction:
            gains = (torch.arange(self.num_envs, device=self.device) < self.num_envs // 2).float()
            permutation = torch.randperm(self.num_envs, device=self.device)
            self.episode_velocity_gain = gains[permutation] * cfg.velocity_correction_gain
        self.started = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # 类别ID保持稳定，动作轴按实际选中的manifest子集建立。
        self.num_motions = len(self.motion._all_motion_files)
        self.stratum_failure = torch.zeros(5, 10, self.num_motions, device=self.device)
        self.stratum_visits = torch.zeros_like(self.stratum_failure)
        self._load_contacts()
        self.terrain = TerrainContext(self)
        self._foothold_planner = None
        self._foothold_cache = None
        self.stair_directions = ("stairs_up", "stairs_down") + tuple(
            name for name in LANE_NAMES if name in self.terrain.column_names
        )
        self.stair_columns = torch.tensor(
            [[name == direction for name in self.terrain.column_names] for direction in self.stair_directions],
            device=self.device,
            dtype=torch.bool,
        )
        self.stair_count_names = ("episodes", "promotions", "demotions", "max_level_passes", "motion_end_promotions")
        self.stair_counts = torch.zeros((len(self.stair_directions), len(self.stair_count_names)), device=self.device)
        self.contacts = TerrainContacts(self)
        if cfg.randomize_platform_spawn:
            if env.scene.terrain.cfg.terrain_type != "generator" or cfg.spawn_platform_margin <= 0:
                raise ValueError("Random platform spawning requires generated terrain and positive edge margin")
            if cfg.flat_transition_terrain is not None:
                half = cfg.spawn_center_region_width / 2
                extents = [(half, half)] * len(self.terrain.column_names)
            else:
                extents = platform_half_extents(
                    env.scene.terrain.cfg.terrain_generator,
                    self.terrain.column_names,
                    cfg.spawn_center_region_width,
                )
            self.spawn_half_extents = torch.tensor(extents, device=self.device)
            self.spawn_offsets = torch.zeros(self.num_envs, 2, device=self.device)
            self.spawn_lift = torch.zeros(self.num_envs, device=self.device)
        self.sampling_contract = dict(
            motion_files=[Path(path).name for path in self.motion._all_motion_files],
            terrain_columns=self.terrain.column_names,
            motion_uniform_fraction=cfg.motion_uniform_fraction,
            motion_failure_decay=cfg.motion_failure_decay,
            curriculum_off_platform_steps=cfg.curriculum_off_platform_steps,
            enable_terrain_curriculum=cfg.enable_terrain_curriculum,
            terrain_curriculum_version="max_level_resample_v1",
        )
        self._configure_motion_pools()
        probability = cfg.stair_top_standing_probability
        if not 0 <= probability <= 1:
            raise ValueError("Stair-top standing probability must be in [0,1]")
        if not 0 <= cfg.standing_bottom_fraction <= 1 or (cfg.standing_bottom_fraction and not probability):
            raise ValueError("Bottom landing fraction requires standing and must be in [0,1]")
        self.walking_clip_count = getattr(self.motion, "walking_clip_count", self.num_motions)
        self.lane_standing_start = getattr(self.motion, "lane_standing_start", self.walking_clip_count)
        if not 0 <= cfg.flat_standing_probability <= 1:
            raise ValueError("Flat standing probability must be in [0,1]")
        if bool(cfg.flat_standing_probability) != (self.walking_clip_count < self.lane_standing_start):
            raise ValueError("Configure both flat standing probability and a flat standing motion source")
        scale = cfg.flat_standing_tracking_std_scale
        if not 0 < scale < float("inf"):
            raise ValueError("Flat or standing tracking std scale must be finite and positive")
        self.use_flat_tracking_std = cfg.align_lower_std_on_flat_or_standing or scale != 1.0 or cfg.relax_only_leg_pitch
        if cfg.relax_only_leg_pitch:
            pitch_names = {
                f"{side}_{joint}_joint" for side in ("left", "right") for joint in ("hip_pitch", "knee", "ankle_pitch")
            }
            lower_names = [self.robot.joint_names[i] for i in self.lower_joint_ids]
            if missing := pitch_names.difference(lower_names):
                raise ValueError(f"Missing leg pitch joints: {sorted(missing)}")
            self.leg_pitch_mask = torch.tensor([name in pitch_names for name in lower_names], device=self.device)
            self.sampling_contract["relax_only_leg_pitch"] = True
        if scale != 1.0:
            self.sampling_contract["flat_standing_tracking_std_scale"] = scale
        if cfg.align_lower_std_on_flat_or_standing:
            self.sampling_contract["align_lower_std_on_flat_or_standing"] = True
        if cfg.flat_standing_probability:
            self.sampling_contract["flat_standing_probability"] = cfg.flat_standing_probability
            self.metrics["flat_standing"] = torch.zeros(self.num_envs, device=self.device)
        if probability:
            if not self.terrain.has_stair_lanes or self.lane_standing_start == self.num_motions:
                raise ValueError("Stair-top standing requires lanes and static reference clips")
            self.standing_top_bounds = torch.zeros(self.num_envs, 2, device=self.device)
            self.sampling_contract["stair_top_standing"] = dict(probability=probability, frames=511)
            self.metrics["stair_top_standing"] = torch.zeros(self.num_envs, device=self.device)
            if cfg.standing_bottom_fraction:
                self.sampling_contract["stair_top_standing"]["bottom_fraction"] = cfg.standing_bottom_fraction
                self.standing_bottom = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                self.metrics["stair_bottom_standing"] = torch.zeros(self.num_envs, device=self.device)
        if cfg.flat_transition_terrain is not None:
            self.sampling_contract["flat_transition_terrain"] = dict(cfg.flat_transition_terrain)
        if any(direction in self.terrain.column_names for direction in self.stair_directions):
            self.sampling_contract["stair_names_from_center"] = True
        if minimum != 0:
            self.sampling_contract["curriculum_motion_end_min_s"] = minimum
        if cfg.foothold_adaptation:
            self.sampling_contract["foothold_adaptation"] = "terrain_contact_window_v1"
        self.sampling_contract["platform_spawn"] = dict(
            enabled=cfg.randomize_platform_spawn,
            margin=cfg.spawn_platform_margin,
            center_region_width=cfg.spawn_center_region_width,
            terrain_size=(
                list(env.scene.terrain.cfg.terrain_generator.size)
                if env.scene.terrain.cfg.terrain_type == "generator"
                else None
            ),
        )
        if cfg.spawn_root_only or cfg.off_platform_half_width != 1.1:
            self.sampling_contract["platform_spawn"]["root_only"] = cfg.spawn_root_only
            self.sampling_contract["off_platform_half_width"] = cfg.off_platform_half_width
        data_key = getattr(self.motion, "motion_data_key", None)
        if data_key is None:
            print(f"[PGMT] Sampling contract: {self.sampling_contract}")
        else:
            self.sampling_contract["motion_files"] = list(self.motion._all_motion_files)
            self.sampling_contract["motion_data_key"] = data_key
            print(f"[PGMT] Loaded {self.num_motions} H5 clips with data key {data_key}")
        for name in ("error_body_pos", "error_joint_pos", "terrain_level", "terrain_gate"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    def _configure_motion_pools(self):
        pools = getattr(self.motion, "terrain_motion_pools", None)
        limits = self.cfg.near_flat_motion_max_levels
        self._motion_pools = None
        if pools is None:
            if limits:
                raise ValueError("Near-flat motion levels require a separate non-flat motion pool")
            return
        if (
            not isinstance(limits, dict)
            or set(limits) - TERRAIN_FAMILIES.keys()
            or any(type(value) is not int or not 0 <= value <= 9 for value in limits.values())
        ):
            raise ValueError("Near-flat motion levels must map PGMT sub-terrain names to integer levels in [0, 9]")
        self._motion_pools = tuple(torch.tensor(pool, device=self.device, dtype=torch.long) for pool in pools)
        self._flat_motion_max_levels = torch.tensor(
            [9 if name == "flat" else limits.get(name, -1) for name in self.terrain.column_names],
            device=self.device,
            dtype=torch.long,
        )
        self.sampling_contract["terrain_motion_routing"] = dict(near_flat_max_levels=dict(limits))

    def tracking_std(self, mask, std, aligned_std):
        return torch.where(mask, aligned_std * self.cfg.flat_standing_tracking_std_scale, std)

    def lower_joint_reward(self, error, flat_or_standing, lower_std, upper_std):
        moving_std = torch.where(self.leg_pitch_mask, lower_std, upper_std)
        aligned_std = upper_std if self.cfg.align_lower_std_on_flat_or_standing else lower_std
        std = self.tracking_std(flat_or_standing[:, None], moving_std, aligned_std)
        return torch.exp(-(error / std).square().mean(-1))

    def flat_or_standing(self, family, motion, frame=None):
        return (family == TERRAIN_FAMILIES["flat"]) | (motion >= self.walking_clip_count)

    def _sample_motion_distribution(self, failure):
        weights = 1 + failure
        uniform = self.cfg.motion_uniform_fraction
        weights = (1 - uniform) * weights / weights.sum(-1, keepdim=True) + uniform / weights.shape[-1]
        return torch.multinomial(weights, 1).squeeze(-1)

    def _sample_terrain_motions(self, family, level, columns):
        if self._motion_pools is None:
            return self._sample_motion_distribution(self.stratum_failure[family, level, : self.walking_clip_count])
        nonflat = (
            level > self._flat_motion_max_levels[columns]
            if columns is not None
            else torch.zeros_like(level, dtype=torch.bool)
        )
        selected = torch.empty_like(family)
        for nonflat_pool, pool in zip((False, True), self._motion_pools, strict=True):
            rows = (nonflat == nonflat_pool).nonzero().flatten()
            if len(rows):
                failure = self.stratum_failure[family[rows, None], level[rows, None], pool]
                selected[rows] = pool[self._sample_motion_distribution(failure)]
        return selected

    def _load_contacts(self):
        """按动作文件名加载离线接触标签，并统一身体顺序。"""
        labels = getattr(self.motion, "reference_contact_labels", None)
        if labels is None:
            labels = self._read_contact_files()
        self.labels, self.label_valid, self.label_bottom = labels
        lengths = self.motion._all_motion_sequences.buffer_length.long().to(self.device)
        self.label_starts = lengths.cumsum(0) - lengths
        self.label_lengths = lengths

    def _read_contact_files(self):
        directory = Path(self.cfg.contact_labels_dir)
        contacts, validity, bottom = [], [], []
        for path in self.motion._all_motion_files:
            label = directory / (Path(path).name + ".contacts.npz")
            with np.load(label, allow_pickle=False) as data:
                # 统一身体顺序；bottom 是各部位碰撞几何在源动作平地坐标中的最低高度。
                order = [data["body_names"].tolist().index(n) for n in self.reference.cfg.link_of_interests]
                for target, key in ((contacts, "contact"), (validity, "valid"), (bottom, "bottom")):
                    target.append(torch.as_tensor(data[key][:, order], device=self.device))
        return torch.cat(contacts), torch.cat(validity), torch.cat(bottom)

    @property
    def frame_ids(self):
        # 源动作按 50 Hz 取帧：片段起始时间 + 当前播放时间，再映射到拼接后的标签索引。
        sample = ((self.motion._motion_buffer_start_time_s + self.reference._timestamp_torch) * 50).round().long()
        return self.label_starts[self.motion_ids] + torch.minimum(sample, self.label_lengths[self.motion_ids] - 1)

    @property
    def reference_contacts(self):
        return self.labels[self.frame_ids]

    @property
    def reference_contact_valid(self):
        return self.label_valid[self.frame_ids]

    def foothold_window(self, motion, frame, count, placement, offset, family):
        if not self.cfg.foothold_adaptation:
            return None
        if self._foothold_planner is None:
            from .footholds import FootholdReference

            self._foothold_planner = FootholdReference(self)
        planner = self._foothold_planner
        offsets = torch.arange(count + 1, device=frame.device)
        parts = [
            planner.window(motion, frame[:, None] + offsets[i : i + 13], placement, offset, family)
            for i in range(0, count, 12)
        ]
        if len(parts) == 1:
            return parts[0]
        return tuple(torch.cat(values, dim=1) for values in zip(*parts, strict=True))

    def foothold_reference(self):
        if not self.cfg.foothold_adaptation:
            return None
        step = self.env.common_step_counter
        if self._foothold_cache is None or self._foothold_cache[0] != step:
            motion = self.motion_ids
            reference = self.foothold_window(
                motion,
                self.frame_ids - self.label_starts[motion],
                self.reference.cfg.num_frames,
                self.rotation,
                self.offset,
                self.terrain.family,
            )
            self._foothold_cache = (step, reference)
        return self._foothold_cache[1]

    @property
    def command(self):
        return self.corrected_velocity_future_b.flatten(1)

    def _resample_command(self, env_ids):
        pass  # 由 reset 事件在观测历史清空前完成机器人放置。

    def _update_command(self):
        pass  # 由 advance() 在终止判断和奖励计算前统一更新，不在这里隐式重置动作。

    def _update_metrics(self):
        if self.cfg.flat_standing_probability:
            self.metrics["flat_standing"].copy_(
                (self.motion_ids >= self.walking_clip_count) & (self.motion_ids < self.lane_standing_start)
            )
        if self.cfg.stair_top_standing_probability:
            standing = self.motion_ids >= self.lane_standing_start
            if self.cfg.standing_bottom_fraction:
                self.metrics["stair_bottom_standing"].copy_(self.standing_bottom)
                standing = standing & ~self.standing_bottom
            self.metrics["stair_top_standing"].copy_(standing)
        self.metrics["error_body_pos"][:] = (self.body_pos_relative_w - self.robot_body_pos_w).norm(dim=-1).mean(-1)
        self.metrics["error_joint_pos"][:] = (self.joint_pos - self.robot_joint_pos).abs().mean(-1)
        self.metrics["terrain_level"][:] = self.terrain.level

    def _position(self, raw):
        """将当前或未来的源参考位置变换到地形世界坐标，兼容身体维和时间维。"""
        q = self.rotation.reshape(self.num_envs, *([1] * (raw.ndim - 2)), 4).expand(*raw.shape[:-1], 4)
        offset = self.offset.clone()
        # 整套参考动作共用一个动态支撑高度；不逐脚修正位置，也不修改参考关节姿态。
        offset[:, 2] = self.terrain.support_z
        # 先去除源参考中的环境原点，再施加出生 yaw，最后加上 XY 放置偏移和支撑高度。
        return quat_apply(
            q, raw - self.env.scene.env_origins.reshape(self.num_envs, *([1] * (raw.ndim - 2)), 3)
        ) + offset.reshape(self.num_envs, *([1] * (raw.ndim - 2)), 3)

    def _rotate(self, raw):
        q = self.rotation.reshape(self.num_envs, *([1] * (raw.ndim - 2)), 4).expand_as(raw)
        return quat_mul(q, raw)

    def _velocity(self, raw):
        # 速度只随出生朝向旋转；这里不加入 support_z 变化对应的竖直速度。
        q = self.rotation.reshape(self.num_envs, *([1] * (raw.ndim - 2)), 4).expand(*raw.shape[:-1], 4)
        return quat_apply(q, raw)

    @property
    def body_pos_w(self):
        return self._position(self.reference.reference_frame.link_pos_w[:, 0])

    @property
    def tracking_body_pos_w(self):
        position = self.body_pos_w
        if (adaptation := self.foothold_reference()) is not None:
            position[:, self.foot_ids] += adaptation[0][:, 0]
        return position

    @property
    def body_quat_w(self):
        return self._rotate(self.reference.reference_frame.link_quat_w[:, 0])

    @property
    def body_lin_vel_w(self):
        return self._velocity(self.reference.reference_frame.link_lin_vel_w[:, 0])

    @property
    def body_ang_vel_w(self):
        return self._velocity(self.reference.reference_frame.link_ang_vel_w[:, 0])

    @property
    def anchor_pos_w(self):
        return self._position(self.reference.reference_frame.base_pos_w[:, 0])

    @property
    def anchor_quat_w(self):
        return self._rotate(self.reference.reference_frame.base_quat_w[:, 0])

    @property
    def anchor_pos_w_future(self):
        return self._position(self.reference.data.base_pos_w.torch)

    @property
    def anchor_quat_w_future(self):
        return self._rotate(self.reference.data.base_quat_w.torch)

    @property
    def joint_pos(self):
        position = self.reference.reference_frame.joint_pos[:, 0]
        adaptation = self.foothold_reference()
        return position if adaptation is None else position + adaptation[1][:, 0]

    @property
    def joint_vel(self):
        velocity = self.reference.reference_frame.joint_vel[:, 0]
        adaptation = self.foothold_reference()
        return velocity if adaptation is None else velocity + adaptation[2][:, 0]

    @property
    def robot_body_pos_w(self):
        return self.robot.data.body_pos_w.torch[:, self.body_ids]

    @property
    def robot_body_quat_w(self):
        return self.robot.data.body_quat_w.torch[:, self.body_ids]

    @property
    def robot_body_lin_vel_w(self):
        return self.robot.data.body_lin_vel_w.torch[:, self.body_ids]

    @property
    def robot_body_ang_vel_w(self):
        return self.robot.data.body_ang_vel_w.torch[:, self.body_ids]

    @property
    def robot_joint_pos(self):
        return self.robot.data.joint_pos.torch

    @property
    def robot_joint_vel(self):
        return self.robot.data.joint_vel.torch

    @property
    def robot_anchor_pos_w(self):
        return self.robot.data.root_pos_w.torch

    @property
    def robot_anchor_quat_w(self):
        return self.robot.data.root_quat_w.torch

    @property
    def robot_anchor_lin_vel_w(self):
        return self.robot.data.root_lin_vel_w.torch

    @property
    def body_pos_relative_w(self):
        # 跟踪目标的 XY 和 yaw 对齐实际机器人，但保留地形调整后的参考根部高度。
        delta = yaw_quat(quat_mul(self.robot_anchor_quat_w, quat_inv(self.anchor_quat_w)))
        root = self.robot_anchor_pos_w.clone()
        root[:, 2] = self.anchor_pos_w[:, 2]
        return root[:, None] + quat_apply(
            delta[:, None].expand_as(self.body_quat_w), self.tracking_body_pos_w - self.anchor_pos_w[:, None]
        )

    @property
    def body_quat_relative_w(self):
        delta = yaw_quat(quat_mul(self.robot_anchor_quat_w, quat_inv(self.anchor_quat_w)))
        return quat_mul(delta[:, None].expand_as(self.body_quat_w), self.body_quat_w)

    @property
    def corrected_velocity_future_b(self):
        # 在参考 yaw 坐标系中，为 11 帧未来平面速度加入位置误差修正。
        # 修正随参考平面速度门控并限幅，竖直速度输出为零，具体规则见 corrected_planar_velocity。
        q = yaw_quat(self.anchor_quat_w)[:, None].expand(-1, 11, -1)
        velocity = self._velocity(self.reference.data.base_lin_vel_w.torch)
        error = (self.anchor_pos_w - self.robot_anchor_pos_w)[:, None].expand_as(velocity)
        return corrected_planar_velocity(
            quat_apply_inverse(q, velocity),
            quat_apply_inverse(q, error),
            gain=(
                self.cfg.velocity_correction_gain if self.episode_velocity_gain is None else self.episode_velocity_gain
            ),
        )

    @property
    def corrected_velocity_w(self):
        return quat_apply(yaw_quat(self.anchor_quat_w), self.corrected_velocity_future_b[:, 0])

    def advance(self):
        # 每个控制步先更新地形支撑高度，再采样接触事件及实际/参考加速度，供终止和奖励使用。
        self.terrain.sample_fault.zero_()
        try:
            self.terrain.update(isolate_stair_lanes=self.terrain.has_stair_lanes)
        except TerrainSupportMiss as exc:
            if not self.terrain.has_stair_lanes:
                raise
            ids = exc.ids
            print(f"[PGMT] Isolating step {self.env.common_step_counter}: {exc}", flush=True)
            self.terrain.sample_fault[ids] = True
            state = self.robot.data.default_root_state.torch[ids].clone()
            state[:, :3] += self.env.scene.env_origins[ids]
            columns = self.env.scene.terrain.terrain_types[ids]
            state[:, 0] += self.terrain.stair_lane_columns[columns] * self.terrain.stair_lane_spawn_x
            self.robot.write_root_state_to_sim(state, env_ids=ids)
            self.robot.write_joint_state_to_sim(
                self.robot.data.default_joint_pos.torch[ids], self.robot.data.default_joint_vel.torch[ids], env_ids=ids
            )
            self.env.sim.forward()
            self.env.scene["contact_forces"].reset(ids)
            self.contacts.reset(ids)
            self.terrain.update()
            self.terrain.ray_missed[ids] = True
            self.terrain.ray_miss_ids = self.terrain.ray_missed.nonzero(as_tuple=True)[0]
        self.terrain.sample_fault.copy_(self.terrain.ray_missed)
        self._foothold_cache = None
        self.contacts.update()

    def _update_terrain_curriculum(self, ids, terrain, family, failed):
        terminations = self.env.termination_manager
        time_out = terminations.get_term("time_out")[ids]
        motion_end = torch.zeros_like(time_out)
        minimum = self.cfg.curriculum_motion_end_min_s
        if minimum != 0:
            motion_end = terminations.get_term("motion_end")[ids]
            if minimum is not None:
                elapsed = self.env.episode_length_buf[ids] * self.env.step_dt
                motion_end = motion_end & (elapsed >= minimum)
        success = (time_out | motion_end) & ~self.terrain.outside[ids]
        if self.terrain.has_stair_lanes:
            _, finished = stair_lane_position(
                self.robot_anchor_pos_w[ids, :2], *self.terrain.stair_lane_parameters(ids)
            )
            success |= finished
        success &= ~failed
        success &= (self.terrain.off_platform_steps[ids] > self.cfg.curriculum_off_platform_steps) | (family == 0)
        assigned_levels = terrain.terrain_levels[ids]
        at_max = assigned_levels == terrain.max_terrain_level - 1
        promoted = success & ~at_max
        outcomes = torch.stack(
            (
                torch.ones_like(success),
                promoted,
                failed & (assigned_levels > 0),
                success & at_max,
                promoted & motion_end & ~time_out,
            ),
            dim=-1,
        )
        self.stair_counts += (self.stair_columns[:, terrain.terrain_types[ids], None] & outcomes).sum(dim=1)
        terrain.update_env_origins(ids, success, failed)

    def assign_reset_terrain(self, ids, t):
        if self.cfg.randomize_terrain_on_reset:
            # Sample every terrain column and difficulty independently on each reset.
            # Account for the previous episode above before changing its assignment.
            t.terrain_types[ids] = torch.randint(t.terrain_origins.shape[1], (len(ids),), device=self.device)
            t.terrain_levels[ids] = torch.randint(t.terrain_origins.shape[0], (len(ids),), device=self.device)
            t.env_origins[ids] = t.terrain_origins[t.terrain_levels[ids], t.terrain_types[ids]]

    def reset_placement(self, ids):
        """结算上一轮、采样参考片段，并将机器人放置到所分配地形块的出生位置。"""
        if isinstance(ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[ids]
        if self.episode_velocity_gain is not None:
            shuffled = ids[torch.randperm(len(ids), device=self.device)]
            self.episode_velocity_gain[ids] = self.episode_velocity_gain[shuffled]
        old = ids[self.started[ids] & ~self.terrain.sample_fault[ids]]
        t = self.env.scene.terrain
        if len(old):
            # 首次出生不结算；后续按上一轮实际所在的地形类别、难度和动作累积失败统计。
            family, level = self.terrain.family[old], self.terrain.level[old]
            failed = self.env.termination_manager.terminated[old]
            index = (family * 10 + level) * self.num_motions + self.motion_ids[old]
            self.stratum_visits.view(-1).scatter_add_(0, index, torch.ones_like(index, dtype=torch.float))
            counts = torch.zeros_like(self.stratum_failure).view(-1)
            counts.scatter_add_(0, index, failed.float())
            decay = self.cfg.motion_failure_decay
            self.stratum_failure.mul_(decay).add_(counts.reshape_as(self.stratum_failure), alpha=1 - decay)
            if self.cfg.enable_terrain_curriculum and t.cfg.terrain_type == "generator":
                if self.cfg.stair_top_standing_probability or self.cfg.flat_standing_probability:
                    walking = self.motion_ids[old] < self.walking_clip_count
                    old, family, failed = old[walking], family[walking], failed[walking]
                if len(old):
                    self._update_terrain_curriculum(old, t, family, failed)
        self.assign_reset_terrain(ids, t)
        if t.cfg.terrain_type == "generator":
            columns = t.terrain_types[ids]
            family, level = self.terrain.column_families[columns], t.terrain_levels[ids]
        else:
            columns = None
            family = level = torch.zeros_like(ids)
        selected = ids.long() if self.motion.generative else self._sample_terrain_motions(family, level, columns)
        flat_standing = None
        if self.cfg.flat_standing_probability:
            flat_standing = (family == TERRAIN_FAMILIES["flat"]) & (
                torch.rand(len(ids), device=self.device) < self.cfg.flat_standing_probability
            )
            flat_ids = torch.randint(
                self.walking_clip_count, self.lane_standing_start, selected.shape, device=self.device
            )
            selected = torch.where(flat_standing, flat_ids, selected)
        standing = None
        if self.cfg.stair_top_standing_probability:
            standing = self.terrain.stair_lane_columns[columns] & (
                torch.rand(len(ids), device=self.device) < self.cfg.stair_top_standing_probability
            )
            static_ids = torch.randint(self.lane_standing_start, self.num_motions, selected.shape, device=self.device)
            selected = torch.where(standing, static_ids, selected)
        self.motion._assigned_env_motion_selection[ids] = selected
        # 均匀采样源动作起始帧，预留完整的 11 帧未来窗口；50 Hz 帧索引换算为秒。
        available = self.label_lengths[selected] - 11
        if self.terrain.has_stair_lanes:
            in_lane = self.terrain.stair_lane_columns[columns]
            lane_frames = round((self.env.max_episode_length_s + 0.2) * 50)
            available = torch.where(in_lane, (self.label_lengths[selected] - lane_frames).clamp_min(0), available)
        if flat_standing is not None:
            available = available.masked_fill(flat_standing, 0)
        self.motion._motion_buffer_start_time_s[ids] = (
            torch.rand(len(ids), device=self.device) * available
        ).long() / 50
        self.motion_ids[ids] = selected
        self.reference._reset_data(ids)
        raw = self.reference.get_init_reference_state(ids)
        # 仅随机 yaw；设置 XY 偏移，使选中起始帧的根部落在地形块原点。
        yaw = torch.empty(len(ids), device=self.device).uniform_(-torch.pi, torch.pi)
        if self.terrain.has_stair_lanes:
            yaw = torch.where(in_lane, -yaw_angle(raw.base_quat_w), yaw)
        self.rotation[ids] = quat_from_euler_xyz(yaw * 0, yaw * 0, yaw)
        spawn_origins = self.env.scene.env_origins[ids]
        local = raw.base_pos_w - spawn_origins
        if self.terrain.has_stair_lanes:
            spawn_origins[:, 0] += in_lane * self.terrain.stair_lane_spawn_x
        if standing is not None:
            cycles = (torch.rand(len(ids), device=self.device) * self.terrain.stair_cycle_counts[columns]).long()
            bottom = torch.zeros_like(standing)
            if self.cfg.standing_bottom_fraction:
                bottom = standing & (torch.rand(len(ids), device=self.device) < self.cfg.standing_bottom_fraction)
                self.standing_bottom[ids] = bottom
            bounds = self.terrain.stair_landing_edges[columns, level, cycles, bottom.long()]
            bounds = bounds + self.env.scene.env_origins[ids, :1]
            self.standing_top_bounds[ids] = torch.where(standing[:, None], bounds, bounds.new_tensor([-1e6, 1e6]))
            spawn_origins[:, 0] = torch.where(standing, bounds.mean(-1), spawn_origins[:, 0])
        self.offset[ids] = spawn_origins
        self.offset[ids, :2] -= quat_apply(self.rotation[ids], local)[:, :2]
        # 出生先以地形原点高度为基准，之后由 TerrainContext 查询局部地面并更新参考支撑高度。
        self.terrain.support_z[ids] = self.env.scene.env_origins[ids, 2]
        bottom = self.label_bottom[self.frame_ids[ids]].nan_to_num(nan=0).amin(-1)
        spawn_lift = (0.075 - bottom).clamp_min(0)
        if self.cfg.randomize_platform_spawn:
            relative_xy = self.body_pos_w[ids, :, :2] - spawn_origins[:, None, :2]
            delta = sample_platform_offsets(
                relative_xy[:, :0] if self.cfg.spawn_root_only else relative_xy,
                self.spawn_half_extents[t.terrain_types[ids]],
                self.cfg.spawn_platform_margin,
            )
            if self.terrain.has_stair_lanes:
                delta[:, 1].masked_fill_(in_lane, 0)
            if standing is not None:
                delta[standing] = 0
            self.spawn_offsets[ids] = delta
            self.offset[ids, :2] += delta
            body_xy = self.body_pos_w[ids, :, :2]
            root_xy = self.anchor_pos_w[ids, :2]
            root_height, _, root_valid = self.terrain.query(root_xy)
            foot_height, _, foot_valid = self.terrain.query(body_xy[:, self.foot_ids])
            labels = (
                self.reference_contacts[ids][:, self.foot_ids] & self.reference_contact_valid[ids][:, self.foot_ids]
            )
            support = torch.where(
                labels.any(-1), (foot_height * labels).sum(-1) / labels.sum(-1).clamp_min(1), root_height
            )
            self.terrain.support_z[ids] = support
            # Probe each body center and a 20 cm square around it. These samples
            # preserve the old flat-ground clearance while accounting for roughness.
            margin = self.cfg.spawn_platform_margin
            offsets = body_xy.new_tensor(
                [[0, 0], [-margin, -margin], [-margin, margin], [margin, -margin], [margin, margin]]
            )
            heights, _, valid = self.terrain.query(body_xy[:, :, None, :] + offsets)
            if not (root_valid.all() and foot_valid.all() and valid.all()):
                raise FloatingPointError("Random platform spawn produced an invalid terrain height query")
            body_bottom = self.label_bottom[self.frame_ids[ids]].nan_to_num(nan=0)
            spawn_lift = (0.075 + heights.amax(-1) - support[:, None] - body_bottom).amax(-1).clamp_min(0)
            self.spawn_lift[ids] = spawn_lift
        state_pos = self.anchor_pos_w[ids].clone()
        # 按源帧所有部位的最低碰撞点，仅向上抬高实际机器人，争取相对基准面 7.5 cm 的净空。
        # 此额外出生抬升不写入参考轨迹，也不是对局部地形逐个碰撞点做避障。
        state_pos[:, 2] += spawn_lift
        self.robot.write_root_pose_to_sim(torch.cat((state_pos, self.anchor_quat_w[ids]), -1), env_ids=ids)
        # 根部速度随出生 yaw 旋转；关节位置和速度直接使用所选参考帧。
        self.robot.write_root_velocity_to_sim(
            torch.cat(
                (
                    self._velocity(self.reference.reference_frame.base_lin_vel_w[:, 0])[ids],
                    self._velocity(self.reference.reference_frame.base_ang_vel_w[:, 0])[ids],
                ),
                -1,
            ),
            env_ids=ids,
        )
        source = self.reference.reference_frame
        self.robot.write_joint_state_to_sim(source.joint_pos[ids, 0], source.joint_vel[ids, 0], env_ids=ids)
        # 重置时用已知参考脚位置查询地形，避免读取尚未刷新的旧身体缓存；同时清空接触事件历史。
        self.terrain.update(reset_ids=ids)
        self.contacts.reset(ids)
        self.started[ids] = True
        self._foothold_cache = None


@configclass
class TerrainMotionCfg(CommandTermCfg):
    class_type: type | str = "{DIR}.terrain_commands:TerrainMotion"
    resampling_time_range: tuple = (1e9, 1e9)
    contact_labels_dir: str = ""
    motion_buffer_name: str = "LAFAN"
    velocity_correction_gain: float = 1.0
    shuffle_half_xy_correction: bool = False
    foot_body_names: tuple[str, str] = ("left_ankle_roll_link", "right_ankle_roll_link")
    hand_body_names: tuple[str, str] = ("left_wrist_yaw_link", "right_wrist_yaw_link")
    impact_body_names: tuple[str, ...] = ("pelvis", "torso_link")
    enable_terrain_curriculum: bool = True
    randomize_terrain_on_reset: bool = False
    randomize_platform_spawn: bool = False
    spawn_root_only: bool = False
    off_platform_half_width: float = 1.1
    spawn_platform_margin: float = 0.2
    spawn_center_region_width: float = 2.0
    curriculum_off_platform_steps: int = 50
    curriculum_motion_end_min_s: float | None = 0.0
    motion_uniform_fraction: float = 0.2
    motion_failure_decay: float = 0.99
    near_flat_motion_max_levels: dict[str, int] = {}
    flat_transition_terrain: dict | None = None
    enable_contact_objectives: bool = True
    enable_tolerance: bool = True
    tolerance_alpha: float = 1.0
    tolerance_position_m: float = 0.15
    tolerance_orientation_rad: float = 0.35
    tolerance_joint_rad: float = 0.25
    support_filter_seconds: float = 0.10  # 支撑高度的一阶平滑时间常数，单位为秒。
    foothold_adaptation: bool = False
    align_lower_std_on_flat_or_standing: bool = False
    relax_only_leg_pitch: bool = False
    flat_standing_tracking_std_scale: float = 1.0
    flat_standing_probability: float = 0.0
    stair_top_standing_probability: float = 0.0
    standing_bottom_fraction: float = 0.0


def reset_on_terrain(env, env_ids):
    env.command_manager.get_term("motion").reset_placement(env_ids)
