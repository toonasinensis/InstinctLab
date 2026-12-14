import numpy as np
import re

import mujoco

from ..msic.math_utils import matrix_from_quat, quat_apply_inverse, quat_inv, quat_mul
from ..msic.mujoco_robot import name_to_actuator_ids, name_to_body_ids, name_to_joint_qvel_addrs
from ..msic.observations import ImuReader, TermMajorHistory, fallback_prop_terms
from ..msic.pgmt_runtime import resolve, rotate, yaw_quat
from ..msic.pgmt_terrain import yaw_rotation
from .escalator import LIDAR_GROUPS, Escalators
from .motion import CONTROL_DT, POINTS


class Simulation:
    def __init__(
        self,
        model,
        cfg,
        scanner,
        matcher,
        terrain,
        start_xy,
        heading,
        reset_seconds,
        height_source="truth",
        *,
        velocity_correction=False,
    ):
        self.model = model
        self.data = mujoco.MjData(model)
        self.reference = mujoco.MjData(model)
        self.scanner = scanner
        self.scan_shape = tuple(len(np.unique(axis)) for axis in scanner.xy.T)
        self.preview_rays = None
        self.velocity_correction = velocity_correction
        self.escalators = Escalators(model) if terrain["kind"] == "escalator" else None
        self.lidar_groups = LIDAR_GROUPS if self.escalators is not None else ()
        self.height_source = height_source
        self.height_scanner = self.make_height_scanner(height_source)
        self.matcher = matcher
        self.terrain = terrain
        self.start_xy = np.asarray(start_xy)
        self.heading = heading
        self.reset_seconds = reset_seconds
        self.command = cfg["commands"]["motion"]
        self.joint_names = cfg["actions"]["joint_pos"]["joint_names"]
        self.body_names = self.command["body_names"]
        self.body_ids = name_to_body_ids(model, self.body_names)
        self.pelvis = model.body("pelvis").id
        self.feet = name_to_body_ids(model, [f"{side}_ankle_roll_link" for side in ("left", "right")])
        self.lower = [i for i, name in enumerate(self.body_names) if any(k in name for k in ("hip", "knee", "ankle"))]
        self.imu = ImuReader(model)
        self.decimation = int(cfg["decimation"])
        self.scan_period = int(cfg.get("actor_height_scan_period_steps", 1))
        offsets = self.command["future_step_num"]
        if not np.isclose(model.opt.timestep * self.decimation, CONTROL_DT) or list(offsets) != list(range(POINTS - 1)):
            raise ValueError("mm_play requires a 50 Hz PGMT checkpoint with reference offsets 0 through 10")
        if self.scan_period < 1:
            raise ValueError("The actor height scan period must be at least one control step")
        self.qpos, self.qvel = name_to_joint_qvel_addrs(model, self.joint_names)
        self.actuators = name_to_actuator_ids(model, self.joint_names)
        root_joint = model.body_jntadr[self.pelvis]
        if (
            root_joint < 0
            or model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE
            or model.jnt_qposadr[root_joint] != 0
            or set(self.qpos) != set(range(7, 7 + len(self.qpos)))
            or (self.escalators is None and model.nq != 7 + len(self.qpos))
        ):
            raise ValueError("Expected a T3_27 model with a free pelvis and named actuated joints")
        robot = cfg["scene"]["robot"]
        self.init_joints = np.array([resolve(robot["init_state"]["joint_pos"], name, 0) for name in self.joint_names])
        self.scale = np.array([resolve(cfg["actions"]["joint_pos"]["scale"], name) for name in self.joint_names])
        actuators = []
        for name in self.joint_names:
            matches = [
                actuator
                for actuator in robot["actuators"].values()
                if any(re.fullmatch(pattern, name) for pattern in actuator["joint_names_expr"])
            ]
            if len(matches) != 1:
                raise ValueError(f"Joint {name} matched {len(matches)} actuators")
            actuators.append(matches[0])

        settings = {
            key: np.array([resolve(actuator[key], name) for actuator, name in zip(actuators, self.joint_names)])
            for key in ("stiffness", "damping", "effort_limit_sim", "velocity_limit_sim", "armature")
        }
        ids = self.actuators
        model.dof_armature[self.qvel] = settings["armature"]
        model.actuator_gaintype[ids] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_biastype[ids] = mujoco.mjtBias.mjBIAS_AFFINE
        model.actuator_gainprm[ids, 0] = settings["stiffness"]
        model.actuator_biasprm[ids, 1] = -settings["stiffness"]
        model.actuator_biasprm[ids, 2] = -settings["damping"]
        model.actuator_forcelimited[ids] = True
        limits = settings["effort_limit_sim"]
        model.actuator_forcerange[ids] = np.column_stack((-limits, limits))
        self.velocity_limits = settings["velocity_limit_sim"]
        self.reset()

    @property
    def root_pos(self):
        return self.data.xpos[self.pelvis]

    def make_height_scanner(self, source):
        if source == "truth":
            return self.scanner
        if source == "lidar":
            from .lidar import LidarHeightScanner

            return LidarHeightScanner(self.model, self.scanner.xy, self.lidar_groups)
        raise ValueError(f"Unknown height source {source!r}")

    def set_height_source(self, source):
        if self.height_source == source:
            return
        scanner = self.make_height_scanner(source)
        scan, points = scanner.scan(self.data, self.root_pos, self.data.xquat[self.pelvis])
        self.height_source, self.height_scanner = source, scanner
        self.scan, self.scan_points = scan, points

    def lidar_returns(self):
        if self.height_source == "lidar":
            return self.height_scanner.returns
        if self.preview_rays is None:
            from .lidar.scanner import LidarRays

            self.preview_rays = LidarRays(self.model, self.lidar_groups)
        frame = int((self.data.time + 1e-9) / self.preview_rays.period)
        if frame != self.preview_frame:
            _, self.preview_points = self.preview_rays.cast(self.data, frame)
            self.preview_frame = frame
        return self.preview_points

    def set_reference(self, window):
        pos, quat, self.joints = window
        self.pos = rotate(self.placement_quat, pos)
        self.pos[:, :2] += self.placement_xy
        self.quat = quat_mul(self.placement_quat, quat)
        self.linear_vel = np.diff(self.pos, axis=0) / CONTROL_DT
        self.joint_vel = np.diff(self.joints, axis=0) / CONTROL_DT
        self.reference.qpos[:3] = self.pos[0] + [0, 0, self.support_z]
        self.reference.qpos[3:7] = self.quat[0]
        self.reference.qpos[self.qpos] = self.joints[0]
        mujoco.mj_kinematics(self.model, self.reference)

    def reset(self):
        self.preview_frame = None
        window = self.matcher.reset()
        pos, quat, _ = window
        rotation = yaw_rotation(quat[0])
        yaw = self.heading - np.arctan2(rotation[1, 0], rotation[0, 0])
        self.placement_quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        self.placement_xy = self.start_xy - rotate(self.placement_quat, pos[0])[:2]
        self.steps = 0
        self.history = TermMajorHistory(fallback_prop_terms(870, len(self.qpos)))
        self.last_action = np.zeros_like(self.init_joints)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        if "spawn_height" in self.terrain:
            self.support_z = self.terrain["spawn_height"]
        else:
            self.support_z = float(self.scanner.heights(self.data, self.start_xy[None])[0])
        self.set_reference(window)
        next_pose = self.reference.qpos.copy()
        next_pose[:3] = self.pos[1] + [0, 0, self.support_z]
        next_pose[3:7] = self.quat[1]
        next_pose[self.qpos] = self.joints[1]
        mujoco.mj_differentiatePos(self.model, self.data.qvel, CONTROL_DT, self.reference.qpos, next_pose)
        self.data.qvel[self.qvel] = np.clip(self.data.qvel[self.qvel], -self.velocity_limits, self.velocity_limits)
        self.data.qpos[:] = self.reference.qpos
        joint_ids = self.model.actuator_trnid[self.actuators, 0]
        bounds = self.model.jnt_range[joint_ids]
        mid = bounds.mean(axis=1)
        half = 0.45 * np.diff(bounds, axis=1).ravel()
        self.data.qpos[self.qpos] = np.clip(self.joints[0], mid - half, mid + half)
        self.data.qpos[2] += 0.075
        if self.escalators is not None:
            self.escalators.drive(self.data)
        for _ in range(60):
            mujoco.mj_forward(self.model, self.data)
            depth = max(
                (-contact.dist for contact in self.data.contact if self.ground_body(contact) is not None), default=0
            )
            if depth <= 1e-6:
                if self.height_source == "lidar":
                    self.height_scanner.reset()
                self.update_scan()
                return
            self.data.qpos[2] += depth + 0.002
        raise ValueError("The selected start point intersects terrain. Choose a different --start-xy.")

    def ground_body(self, contact):
        first, second = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
        first_robot, second_robot = self.model.body_rootid[[first, second]] == self.pelvis
        if first_robot != second_robot:
            return first if first_robot else second
        return None

    def step(self, action, axes, buttons):
        self.data.ctrl[self.actuators] = action * self.scale + self.init_joints
        if self.escalators is None:
            mujoco.mj_step(self.model, self.data, nstep=self.decimation)
        else:
            for _ in range(self.decimation):
                self.escalators.drive(self.data)
                mujoco.mj_step(self.model, self.data)
            self.escalators.drive(self.data)
        mujoco.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("Nonfinite MuJoCo state")
        self.last_action = action
        self.steps += 1
        grounded = {self.ground_body(contact) for contact in self.data.contact if contact.dist <= 0}
        feet = [body for body in self.feet if body in grounded]
        points = self.data.xpos[feet, :2] if feet else self.root_pos[None, :2]
        height = self.scanner.heights(self.data, points).mean()
        blend = 1 - np.exp(-CONTROL_DT / self.command["support_filter_seconds"])
        self.support_z += blend * (height - self.support_z)
        self.set_reference(self.matcher.tick(axes, buttons))
        if self.steps % self.scan_period == 0:
            self.update_scan()
        elif self.height_source == "lidar":
            self.height_scanner.update(self.data)

    def update_scan(self):
        self.scan, self.scan_points = self.height_scanner.scan(self.data, self.root_pos, self.data.xquat[self.pelvis])

    def flat_scan_height(self):
        if self.height_source == "lidar":
            center = np.square(self.scanner.xy).sum(axis=1).argmin()
            return self.scan[0, center]
        return self.scanner.heights(self.data, self.root_pos[None, :2])[0] - self.root_pos[2]

    def observations(self):
        quat, omega, gravity = self.imu.read(self.data)
        prop = self.history.update(
            dict(
                projected_gravity=gravity,
                base_ang_vel=omega,
                joint_pos=self.data.qpos[self.qpos] - self.init_joints,
                joint_vel=self.data.qvel[self.qvel],
                actions=self.last_action,
            )
        )
        ori = matrix_from_quat(quat_mul(quat_inv(quat[0]), self.quat[:-1]))[:, :, :2]
        ref_yaw = yaw_quat(self.quat[0])
        vel = quat_apply_inverse(ref_yaw, self.linear_vel)[:, :2]
        reference_vel = np.zeros_like(self.linear_vel)
        reference_vel[:, :2] = vel
        if self.velocity_correction:
            error = quat_apply_inverse(ref_yaw, self.pos[0] - self.root_pos)[:2]
            gate = np.clip(np.linalg.norm(vel, axis=1, keepdims=True) / self.command["velocity_gate_speed"], 0, 1)
            cap = self.command["velocity_cap"]
            gain = self.command.get("velocity_correction_gain") or self.command["velocity_gain"]
            reference_vel[:, :2] += np.clip(gate * gain * error, -cap, cap)
        joint_pos_ref = self.joints[:-1] - self.init_joints
        reference = np.concatenate(
            (joint_pos_ref.ravel(), self.joint_vel.ravel(), ori.ravel(), self.pos[:-1, 2], reference_vel.ravel())
        )
        return dict(prop=prop, rbt_cmd_mf=reference[None].astype(np.float32), terrain=self.scan)

    def reset_reasons(self):
        if "file_surface" in self.terrain:
            return []
        ref_pos = self.reference.xpos[self.pelvis]
        actual_quat = self.data.xquat[self.pelvis]
        gravity = np.array([0.0, 0.0, -1.0])
        expected = quat_apply_inverse(self.quat[0], gravity)
        actual = quat_apply_inverse(actual_quat, gravity)
        anchor = np.array([*self.root_pos[:2], ref_pos[2]])
        heading = yaw_quat(quat_mul(actual_quat, quat_inv(self.quat[0])))
        aligned = anchor + rotate(heading, self.reference.xpos[self.body_ids] - ref_pos)
        body_error = np.linalg.norm(aligned - self.data.xpos[self.body_ids], axis=-1)
        if self.terrain["kind"] not in ("flat", "spiral_staircase"):
            body_error[self.lower] -= self.command["tolerance_position_m"] * self.terrain["level"] / 9
        reasons = []
        if abs(self.root_pos[2] - ref_pos[2]) > 0.4:
            reasons.append("root_height")
        if np.dot(actual, expected) < np.cos(1.0):
            reasons.append("root_tilt")
        if body_error.max() > 0.65:
            reasons.append("body_error")
        if self.terrain["kind"] != "flat" and np.max(np.abs(self.root_pos[:2])) >= self.terrain["tile_size_m"] / 2:
            reasons.append("tile_exit")
        if self.reset_seconds and self.steps * CONTROL_DT >= self.reset_seconds:
            reasons.append("time_out")
        return reasons
