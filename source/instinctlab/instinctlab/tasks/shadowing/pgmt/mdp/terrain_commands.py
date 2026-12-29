"""将原始 LAFAN 参考动作放置到非配对地形上，并按支撑高度整体调整参考位置；恢复功能保持关闭。"""

import torch
from contextlib import contextmanager
from functools import partial, wraps
from pathlib import Path

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_inv, quat_mul, yaw_quat

from .motion_chunks import contact_frames, frame_chunks
from .platform_spawn import platform_half_extents, sample_off_platform_offsets, sample_platform_offsets
from .terrain_contacts import TerrainContacts
from .terrain_context import TerrainContext
from .terrain_math import FAMILIES, corrected_planar_velocity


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


def _reward_property(getter):
    """Reuse geometric transforms only within one immutable reward evaluation."""

    @property
    @wraps(getter)
    def read(command):
        cache = command._reward_cache
        if cache is None:
            return getter(command)
        if getter not in cache:
            cache[getter] = getter(command)
        return cache[getter]

    return read


class TerrainMotion(CommandTerm):
    _reward_cache = None
    root_spawn = None

    @contextmanager
    def reward_cache(self):
        previous, self._reward_cache = self._reward_cache, {}
        try:
            yield
        finally:
            self._reward_cache = previous

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0 <= cfg.motion_uniform_fraction <= 1 or not 0 <= cfg.motion_failure_decay < 1:
            raise ValueError("Motion uniform fraction must be in [0,1] and failure decay in [0,1)")
        if cfg.curriculum_off_platform_steps < 0:
            raise ValueError("curriculum_off_platform_steps must be nonnegative")
        if not 0 <= cfg.off_platform_spawn_probability <= 1:
            raise ValueError("off_platform_spawn_probability must be in [0,1]")
        if cfg.off_platform_spawn_probability and not (cfg.randomize_platform_spawn and cfg.spawn_root_only):
            raise ValueError("Mixed off-platform spawning requires randomized root-only spawning")
        self.env = env
        self.robot = env.scene["robot"]
        self.reference = env.scene["motion_reference"]
        self.motion = self.reference.motion_buffers["LAFAN"]
        # 身体状态、接触标签及身体分组均按 link_of_interests 的顺序索引。
        self.body_ids = self.robot.find_bodies(self.reference.cfg.link_of_interests, preserve_order=True)[0]
        names = self.reference.cfg.link_of_interests
        self.foot_ids = [names.index(s + "_ankle_roll_link") for s in ("left", "right")]
        self.hand_ids = [names.index(s + "_wrist_yaw_link") for s in ("left", "right")]
        self.impact_ids = [names.index(n) for n in ("pelvis", "torso_link")]
        self.motion_anchor_body_index = names.index("pelvis")
        self.lower_ids = [i for i, n in enumerate(names) if any(s in n for s in ("hip", "knee", "ankle"))]
        self.upper_ids = [
            i for i, n in enumerate(names) if any(s in n for s in ("torso", "shoulder", "elbow", "wrist"))
        ]
        self.lower_joint_ids = [
            i for i, n in enumerate(self.robot.joint_names) if any(s in n for s in ("hip", "knee", "ankle"))
        ]
        self.upper_joint_ids = [i for i in range(self.robot.num_joints) if i not in self.lower_joint_ids]

        # Keep public lists for configuration and export. Using Python lists
        # in CUDA indexing would copy them from the host on every read.
        def indices(ids):
            return torch.tensor(ids, device=self.device, dtype=torch.long)

        self.body_indices = indices(self.body_ids)
        self.foot_indices = indices(self.foot_ids)
        self.ee_indices = indices(self.foot_ids + self.hand_ids)
        self.impact_indices = indices(self.impact_ids)
        self.tracking_indices = {
            "upper": (indices(self.upper_ids), indices(self.upper_joint_ids)),
            "lower": (indices(self.lower_ids), indices(self.lower_joint_ids)),
        }
        # 每个环境保存独立的参考动作放置变换：出生时确定 XY 平移和 yaw，运行时动态更新支撑高度。
        self.offset = torch.zeros(self.num_envs, 3, device=self.device)
        self.rotation = torch.zeros(self.num_envs, 4, device=self.device)
        self.rotation[:, 3] = 1
        self.started = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Evaluation-only fixed starts: dict of per-env tensors motion, frame, yaw, spawn_xy. None in training.
        self.forced_starts = None
        self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # 类别ID保持稳定，动作轴按实际选中的manifest子集建立。
        self.num_motions = len(self.motion._all_motion_files)
        self._load_contacts()
        self.terrain = TerrainContext(self)
        family_count = (
            max(len(FAMILIES), 1 + int(self.terrain.column_families.max()))
            if self.terrain.column_names
            else len(FAMILIES)
        )
        self.stratum_failure = torch.zeros(family_count, 10, self.num_motions, device=self.device)
        self.stratum_visits = torch.zeros_like(self.stratum_failure)
        self.return_sampler = None
        self.contacts = TerrainContacts(self)
        if cfg.randomize_platform_spawn:
            if env.scene.terrain.cfg.terrain_type != "generator" or cfg.spawn_platform_margin <= 0:
                raise ValueError("Random platform spawning requires generated terrain and positive edge margin")
            self.spawn_half_extents = torch.tensor(
                platform_half_extents(
                    env.scene.terrain.cfg.terrain_generator,
                    self.terrain.column_names,
                    cfg.spawn_center_region_width,
                ),
                device=self.device,
            )
            self.spawn_offsets = torch.zeros(self.num_envs, 2, device=self.device)
            self.spawn_lift = torch.zeros(self.num_envs, device=self.device)
        self.sampling_contract = dict(
            motion_files=[Path(path).name for path in self.motion._all_motion_files],
            terrain_columns=self.terrain.column_names,
            motion_uniform_fraction=cfg.motion_uniform_fraction,
            motion_failure_decay=cfg.motion_failure_decay,
            curriculum_off_platform_steps=cfg.curriculum_off_platform_steps,
            enable_terrain_curriculum=cfg.enable_terrain_curriculum,
            terrain_curriculum_version="max_level_resample_motion_end_v2",
        )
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
        self.collision_spawn = None
        if cfg.spawn_height_mode == "collision":
            if not cfg.randomize_platform_spawn:
                raise ValueError("Collision spawn requires a generated platform terrain")
            from .collision_spawn import CollisionSpawn

            self.collision_spawn = CollisionSpawn(
                self.reference.cfg.robot_model_path, self.robot.joint_names, self.device
            )
            self.sampling_contract["platform_spawn"]["height_mode"] = "collision_3cm_v1"
        elif cfg.spawn_height_mode != "legacy":
            raise ValueError(f"Unknown spawn height mode: {cfg.spawn_height_mode}")
        if cfg.spawn_root_only or cfg.off_platform_half_width != 1.1:
            self.sampling_contract["platform_spawn"]["root_only"] = cfg.spawn_root_only
            self.sampling_contract["off_platform_half_width"] = cfg.off_platform_half_width
        if cfg.off_platform_spawn_probability:
            safe_half_width = min(env.scene.terrain.cfg.terrain_generator.size) / 2 - cfg.spawn_platform_margin
            if not 0 < cfg.off_platform_spawn_half_width < safe_half_width:
                raise ValueError("Off-platform spawn range must stay inside the terrain patch")
            self.sampling_contract["platform_spawn"]["off_platform"] = dict(
                probability=cfg.off_platform_spawn_probability,
                outer_half_width=cfg.off_platform_spawn_half_width,
                exclusion_margin=cfg.spawn_platform_margin,
            )
            self.metrics["spawn_off_platform"] = torch.zeros(self.num_envs, device=self.device)
            self.spawn_off_platform = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.spawn_counts = torch.zeros(2, device=self.device, dtype=torch.long)
        print(f"[PGMT] Sampling contract: {self.sampling_contract}")
        for name in ("error_body_pos", "error_joint_pos", "terrain_level", "terrain_gate"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    def _load_contacts(self):
        """按动作文件名加载离线接触标签，并统一身体顺序。"""
        directory = Path(self.cfg.contact_labels_dir)
        lengths = self.motion._all_motion_sequences.buffer_length.long().to(self.device)
        self.label_starts = lengths.cumsum(0) - lengths
        self.label_lengths = lengths
        limit = getattr(self.motion.cfg, "load_chunk_frames", 0)
        labels = [directory / (Path(p).name + ".contacts.npz") for p in self.motion._all_motion_files]
        read = partial(contact_frames, link_names=self.reference.cfg.link_of_interests)
        if limit:
            sizes = lengths.tolist()
            total = sum(sizes)
            buffers = {}
            for rows, fields in frame_chunks(labels, sizes, limit, read):
                for name, array in fields.items():
                    if name not in buffers:
                        buffers[name] = array.new_empty((total, *array.shape[1:]), device=self.device)
                    if array.dtype != buffers[name].dtype or array.shape != buffers[name][rows].shape:
                        raise ValueError(f"Inconsistent contact field {name}")
                    buffers[name][rows].copy_(array)
            self.labels, self.label_valid, self.label_bottom = buffers["contact"], buffers["valid"], buffers["bottom"]
            return
        fields = {key: [] for key in ("contact", "valid", "bottom")}
        for label in labels:
            for name, array in read(label).items():
                fields[name].append(torch.as_tensor(array, device=self.device))
        self.labels, self.label_valid, self.label_bottom = (torch.cat(values) for values in fields.values())

    @_reward_property
    def frame_ids(self):
        # 源动作按 50 Hz 取帧：片段起始时间 + 当前播放时间，再映射到拼接后的标签索引。
        sample = ((self.motion._motion_buffer_start_time_s + self.reference._timestamp_torch) * 50).round().long()
        return self.label_starts[self.motion_ids] + torch.minimum(sample, self.label_lengths[self.motion_ids] - 1)

    @_reward_property
    def reference_contacts(self):
        return self.labels[self.frame_ids]

    @_reward_property
    def reference_contact_valid(self):
        return self.label_valid[self.frame_ids]

    @property
    def command(self):
        return self.corrected_velocity_future_b.flatten(1)

    def _resample_command(self, env_ids):
        pass  # 由 reset 事件在观测历史清空前完成机器人放置。

    def _update_command(self):
        pass  # 由 advance() 在终止判断和奖励计算前统一更新，不在这里隐式重置动作。

    def _update_metrics(self):
        if self.cfg.off_platform_spawn_probability:
            self.metrics["spawn_off_platform"][:] = self.spawn_off_platform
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

    @_reward_property
    def body_pos_w(self):
        return self._position(self.reference.reference_frame.link_pos_w[:, 0])

    @_reward_property
    def body_quat_w(self):
        return self._rotate(self.reference.reference_frame.link_quat_w[:, 0])

    @_reward_property
    def body_lin_vel_w(self):
        return self._velocity(self.reference.reference_frame.link_lin_vel_w[:, 0])

    @_reward_property
    def body_ang_vel_w(self):
        return self._velocity(self.reference.reference_frame.link_ang_vel_w[:, 0])

    @_reward_property
    def anchor_pos_w(self):
        return self._position(self.reference.reference_frame.base_pos_w[:, 0])

    @_reward_property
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
        return self.reference.reference_frame.joint_pos[:, 0]

    @property
    def joint_vel(self):
        return self.reference.reference_frame.joint_vel[:, 0]

    @_reward_property
    def robot_body_pos_w(self):
        return self.robot.data.body_pos_w.torch[:, self.body_indices]

    @_reward_property
    def robot_body_quat_w(self):
        return self.robot.data.body_quat_w.torch[:, self.body_indices]

    @_reward_property
    def robot_body_lin_vel_w(self):
        return self.robot.data.body_lin_vel_w.torch[:, self.body_indices]

    @_reward_property
    def robot_body_ang_vel_w(self):
        return self.robot.data.body_ang_vel_w.torch[:, self.body_indices]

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

    @_reward_property
    def body_pos_relative_w(self):
        # 跟踪目标的 XY 和 yaw 对齐实际机器人，但保留地形调整后的参考根部高度。
        delta = yaw_quat(quat_mul(self.robot_anchor_quat_w, quat_inv(self.anchor_quat_w)))
        root = self.robot_anchor_pos_w.clone()
        root[:, 2] = self.anchor_pos_w[:, 2]
        return root[:, None] + quat_apply(
            delta[:, None].expand_as(self.body_quat_w), self.body_pos_w - self.anchor_pos_w[:, None]
        )

    @_reward_property
    def body_quat_relative_w(self):
        delta = yaw_quat(quat_mul(self.robot_anchor_quat_w, quat_inv(self.anchor_quat_w)))
        return quat_mul(delta[:, None].expand_as(self.body_quat_w), self.body_quat_w)

    @_reward_property
    def corrected_velocity_future_b(self):
        # 在参考 yaw 坐标系中，为 11 帧未来平面速度加入位置误差修正。
        # 修正随参考平面速度门控并限幅，竖直速度输出为零，具体规则见 corrected_planar_velocity。
        q = yaw_quat(self.anchor_quat_w)[:, None].expand(-1, 11, -1)
        velocity = self._velocity(self.reference.data.base_lin_vel_w.torch)
        error = (self.anchor_pos_w - self.robot_anchor_pos_w)[:, None].expand_as(velocity)
        return corrected_planar_velocity(quat_apply_inverse(q, velocity), quat_apply_inverse(q, error))

    @property
    def corrected_velocity_w(self):
        return quat_apply(yaw_quat(self.anchor_quat_w), self.corrected_velocity_future_b[:, 0])

    def advance(self, *, overlap=False):
        # 每个控制步先更新地形支撑高度，再采样接触事件及实际/参考加速度，供终止和奖励使用。
        if overlap:
            self.reference.prefetch_control_step()
        rays = self.terrain.update(defer_check=overlap)
        self.contacts.update()
        return rays

    def reset_placement(self, ids):
        """结算上一轮、采样参考片段，并将机器人放置到所分配地形块的出生位置。"""
        if isinstance(ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[ids]
        old = ids[self.started[ids]]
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
                # 跑满时长或参考动作正常结束，且无失败、未越界才算成功；非平地仍需离开中心平台。
                # 成功升一级、失败降一级；通过最高等级后随机分配等级，并同步出生原点。
                completed = (
                    self.env.termination_manager.get_term("time_out")[old]
                    | self.env.termination_manager.get_term("motion_end")[old]
                )
                success = completed & ~failed & ~self.terrain.outside[old]
                success &= (self.terrain.off_platform_steps[old] > self.cfg.curriculum_off_platform_steps) | (
                    family == 0
                )
                t.update_env_origins(old, success, failed)
        if self.cfg.randomize_terrain_on_reset:
            # Sample every terrain column and difficulty independently on each reset.
            # Account for the previous episode above before changing its assignment.
            t.terrain_types[ids] = torch.randint(t.terrain_origins.shape[1], (len(ids),), device=self.device)
            t.terrain_levels[ids] = torch.randint(t.terrain_origins.shape[0], (len(ids),), device=self.device)
            t.env_origins[ids] = t.terrain_origins[t.terrain_levels[ids], t.terrain_types[ids]]
        if t.cfg.terrain_type == "generator":
            family, level = self.terrain.column_families[t.terrain_types[ids]], t.terrain_levels[ids]
        else:
            family = level = torch.zeros_like(ids)
        # 固定评测起点优先。训练可按地形回报选片段，Jin 配方沿用整条动作的失败统计。
        forced = self.forced_starts
        if forced is None and self.return_sampler is not None:
            selected, start = self.return_sampler.sample(t.terrain_types[ids], level)
        elif forced is None:
            weights = 1 + self.stratum_failure[family, level]
            uniform = self.cfg.motion_uniform_fraction
            weights = (1 - uniform) * weights / weights.sum(-1, keepdim=True) + uniform / self.num_motions
            selected = torch.multinomial(weights, 1).squeeze(-1)
        else:
            selected = forced["motion"][ids]
        self.motion._assigned_env_motion_selection[ids] = selected
        # 训练起始帧预留完整的 11 帧未来窗口，50 Hz 帧索引换算为秒。
        if forced is None and self.return_sampler is not None:
            self.motion._motion_buffer_start_time_s[ids] = start / 50
        elif forced is None:
            available = self.label_lengths[selected] - 11
            self.motion._motion_buffer_start_time_s[ids] = (
                torch.rand(len(ids), device=self.device) * available
            ).long() / 50
        else:
            self.motion._motion_buffer_start_time_s[ids] = forced["frame"][ids] / 50
        self.motion_ids[ids] = selected
        self.reference._reset_data(ids)
        raw = self.reference.get_init_reference_state(ids)
        # 仅随机 yaw；设置 XY 偏移，使选中起始帧的根部落在地形块原点。
        if forced is None:
            yaw = torch.empty(len(ids), device=self.device).uniform_(-torch.pi, torch.pi)
        else:
            yaw = forced["yaw"][ids]
        self.rotation[ids] = quat_from_euler_xyz(yaw * 0, yaw * 0, yaw)
        local = raw.base_pos_w - self.env.scene.env_origins[ids]
        self.offset[ids] = self.env.scene.env_origins[ids]
        self.offset[ids, :2] -= quat_apply(self.rotation[ids], local)[:, :2]
        # 出生先以地形原点高度为基准，之后由 TerrainContext 查询局部地面并更新参考支撑高度。
        self.terrain.support_z[ids] = self.env.scene.env_origins[ids, 2]
        state_quat = self.anchor_quat_w[ids]
        joint_pos = self.joint_pos[ids]
        reset_probes = None
        if self.cfg.randomize_platform_spawn:
            columns = t.terrain_types[ids]
            if forced is not None:
                delta = forced["spawn_xy"][ids].clone()
            elif self.root_spawn is not None:
                delta = self.root_spawn.central(columns)
            else:
                relative_xy = self.body_pos_w[ids, :, :2] - self.env.scene.env_origins[ids, None, :2]
                delta = sample_platform_offsets(
                    relative_xy[:, :0] if self.cfg.spawn_root_only else relative_xy,
                    self.spawn_half_extents[columns],
                    self.cfg.spawn_platform_margin,
                )
            if self.cfg.off_platform_spawn_probability and forced is None:
                outside = torch.rand(len(ids), device=self.device) < self.cfg.off_platform_spawn_probability
                if self.root_spawn is not None:
                    self.root_spawn.exterior(delta, columns, outside)
                else:
                    extents = self.spawn_half_extents[columns[outside]].clamp_min(self.cfg.off_platform_half_width)
                    delta[outside] = sample_off_platform_offsets(
                        extents, self.cfg.off_platform_spawn_half_width, self.cfg.spawn_platform_margin
                    )
                self.spawn_off_platform[ids] = outside
                exterior = (delta.abs() > self.spawn_half_extents[columns]).any(-1)
                self.spawn_counts[0] += len(ids)
                self.spawn_counts[1] += exterior.sum()
            self.spawn_offsets[ids] = delta
            self.offset[ids, :2] += delta
            body_xy = self.body_pos_w[ids, :, :2]
            root_xy = self.anchor_pos_w[ids, :2]
            foot_xy = body_xy[:, self.foot_indices]
            if self.root_spawn is not None:
                # Support and collision lift below only change Z. Keep XY
                # for the second terrain update after writing the robot.
                reset_probes = (root_xy, foot_xy)
                heights, _, valid = self.terrain.query(torch.cat((foot_xy, root_xy[:, None]), 1))
                root_height, root_valid = heights[:, -1], valid[:, -1]
                foot_height, foot_valid = heights[:, :-1], valid[:, :-1]
            else:
                root_height, _, root_valid = self.terrain.query(root_xy)
                foot_height, _, foot_valid = self.terrain.query(foot_xy)
            labels = (
                self.reference_contacts[ids][:, self.foot_indices]
                & self.reference_contact_valid[ids][:, self.foot_indices]
            )
            support = torch.where(
                labels.any(-1), (foot_height * labels).sum(-1) / labels.sum(-1).clamp_min(1), root_height
            )
            self.terrain.support_z[ids] = support
            state_pos = self.anchor_pos_w[ids]
            if self.collision_spawn is not None:
                spawn_lift = self.collision_spawn.lift(self.terrain.mesh, state_pos, state_quat, joint_pos)
                valid = torch.isfinite(spawn_lift)
            else:
                # Preserve the five-probe rule for historical checkpoints.
                margin = self.cfg.spawn_platform_margin
                offsets = body_xy.new_tensor(
                    [[0, 0], [-margin, -margin], [-margin, margin], [margin, -margin], [margin, margin]]
                )
                heights, _, valid = self.terrain.query(body_xy[:, :, None, :] + offsets)
                body_bottom = self.label_bottom[self.frame_ids[ids]].nan_to_num(nan=0)
                spawn_lift = (0.075 + heights.amax(-1) - support[:, None] - body_bottom).amax(-1).clamp_min(0)
            if not (root_valid.all() & foot_valid.all() & valid.all()):
                geometry_valid = valid.reshape(len(ids), -1).all(dim=1)
                bad = ~(root_valid & foot_valid.all(dim=1) & geometry_valid)
                row = int(bad.nonzero()[0, 0])
                env_id = int(ids[row])
                column = int(t.terrain_types[env_id])
                raise FloatingPointError(
                    "Random platform spawn produced an invalid terrain height query: "
                    f"invalid_envs={int(bad.sum())} env={env_id} terrain={self.terrain.column_names[column]} "
                    f"level={int(t.terrain_levels[env_id])} root_xy={root_xy[row].tolist()} "
                    f"feet_xy={body_xy[row, self.foot_indices].tolist()} root_valid={bool(root_valid[row])} "
                    f"left_right_valid={foot_valid[row].tolist()} geometry_valid={bool(geometry_valid[row])}"
                )
            self.spawn_lift[ids] = spawn_lift
        else:
            state_pos = self.anchor_pos_w[ids]
            bottom = self.label_bottom[self.frame_ids[ids]].nan_to_num(nan=0).amin(-1)
            spawn_lift = (0.075 - bottom).clamp_min(0)
        # Only lift the simulated robot. Reference and support height stay unchanged.
        state_pos[:, 2] += spawn_lift
        self.robot.write_root_pose_to_sim(torch.cat((state_pos, state_quat), -1), env_ids=ids)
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
        self.robot.write_joint_state_to_sim(joint_pos, self.joint_vel[ids], env_ids=ids)
        # 重置时用已知参考脚位置查询地形，避免读取尚未刷新的旧身体缓存；同时清空接触事件历史。
        self.terrain.update(reset_ids=ids, reset_probes=reset_probes)
        self.contacts.reset(ids)
        self.started[ids] = True


@configclass
class TerrainMotionCfg(CommandTermCfg):
    class_type: type | str = "{DIR}.terrain_commands:TerrainMotion"
    resampling_time_range: tuple = (1e9, 1e9)
    contact_labels_dir: str = ""
    enable_terrain_curriculum: bool = True
    randomize_terrain_on_reset: bool = False
    randomize_platform_spawn: bool = False
    spawn_root_only: bool = False
    spawn_height_mode: str = "legacy"
    off_platform_half_width: float = 1.1
    spawn_platform_margin: float = 0.2
    spawn_center_region_width: float = 2.0
    off_platform_spawn_probability: float = 0.0
    off_platform_spawn_half_width: float = 3.0
    curriculum_off_platform_steps: int = 50
    motion_uniform_fraction: float = 0.2
    motion_failure_decay: float = 0.99
    enable_contact_objectives: bool = True
    enable_tolerance: bool = True
    tolerance_alpha: float = 1.0
    tolerance_position_m: float = 0.15
    tolerance_orientation_rad: float = 0.35
    tolerance_joint_rad: float = 0.25
    support_filter_seconds: float = 0.10  # 支撑高度的一阶平滑时间常数，单位为秒。


def reset_on_terrain(env, env_ids):
    env.command_manager.get_term("motion").reset_placement(env_ids)
