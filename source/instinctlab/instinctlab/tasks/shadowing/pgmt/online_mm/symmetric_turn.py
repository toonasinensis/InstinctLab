import numpy as np
from contextlib import contextmanager
from scipy.spatial.transform import Rotation

from .motion import NEUTRAL, MotionMatcher


def _yaw(quat):
    w, x, y, z = quat
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class T3SymmetricTurnMatcher(MotionMatcher):
    @contextmanager
    def open(self, joint_names):
        if len(joint_names) != 27 or "waist_yaw_joint" not in joint_names:
            raise ValueError("Symmetric turn references require T3_27 joints")
        reflected = list(joint_names)
        for i, name in enumerate(joint_names):
            side, _, rest = name.partition("_")
            if side in ("left", "right"):
                reflected[i] = ("right" if side == "left" else "left") + "_" + rest
        self.joint_mirror = [joint_names.index(name) for name in reflected]
        self.joint_sign = np.array([-1 if "roll" in name or "yaw" in name else 1 for name in joint_names])
        with super().open(joint_names):
            yield self

    def reset(self):
        self.neutral_ticks = 12
        self.mirrored = False
        self.alignment = None
        self.translation = np.zeros(3)
        self.previous = None
        self.residual = None
        self.blend_tick = 0
        return super().reset()

    def tick(self, axes=NEUTRAL, buttons=0):
        mirrored = self.mirrored
        if buttons or np.hypot(*axes[:2]) >= 0.05 or abs(axes[3]) >= 0.12 or max(map(abs, axes[4:])) >= 0.12:
            mirrored = False
            self.neutral_ticks = 0
        elif abs(axes[2]) < 0.12:
            self.neutral_ticks = min(12, self.neutral_ticks + 1)
        elif self.neutral_ticks == 12:
            mirrored = axes[2] < 0
        if mirrored:
            axes = (-axes[0], axes[1], -axes[2], *axes[3:])
        position, quat, joints = super().tick(axes, buttons)
        if mirrored:
            position = position * [1, -1, 1]
            quat = quat * [1, -1, 1, -1]
            joints = joints[:, self.joint_mirror] * self.joint_sign
        switched = mirrored != self.mirrored
        if self.alignment is None and not switched:
            self.previous = (position.copy(), quat.copy(), joints.copy())
            return self.previous
        if switched:
            previous_position, previous_quat, previous_joints = self.previous
            self.alignment = Rotation.from_rotvec([0, 0, _yaw(previous_quat[1]) - _yaw(quat[0])])
            self.translation = previous_position[1] - self.alignment.apply(position[0])
            self.translation[2] = 0
            self.mirrored = mirrored
        position = self.alignment.apply(position) + self.translation
        rotation = self.alignment * Rotation.from_quat(quat, scalar_first=True)
        if switched:
            angle = (Rotation.from_quat(previous_quat[1:3], scalar_first=True) * rotation[:2].inv()).as_rotvec()
            position_error = previous_position[1:3] - position[:2]
            joint_error = previous_joints[1:3] - joints[:2]
            self.residual = [(error[0], error[1] - error[0]) for error in (position_error, angle, joint_error)]
            self.blend_tick = 0
        if self.residual is not None:
            duration = 13
            phase = np.minimum((np.arange(len(position)) + self.blend_tick) / duration, 1)[:, None]
            blend = (1 + 2 * phase) * (1 - phase) ** 2
            tangent = duration * phase * (1 - phase) ** 2
            dp, dr, dj = (offset * blend + slope * tangent for offset, slope in self.residual)
            position += dp
            rotation = Rotation.from_rotvec(dr) * rotation
            joints = joints + dj
            self.blend_tick += 1
            if self.blend_tick >= duration:
                self.residual = None
        self.previous = (position, rotation.as_quat(scalar_first=True), joints.copy())
        return self.previous
