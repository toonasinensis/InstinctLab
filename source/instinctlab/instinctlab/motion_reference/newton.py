from __future__ import annotations

import numpy as np
import torch
from typing import TYPE_CHECKING

import warp as wp
from newton import JointType
from newton.selection import ArticulationView

from isaaclab.sim.utils import path_expr_to_glob
from isaaclab.utils.warp.math_ops import transform_to_vec_quat

from instinctlab.motion_reference.motion_reference_manager import MotionReferenceManagerBase
from instinctlab.utils.prims import resolve_articulation_root_expression

if TYPE_CHECKING:
    from instinctlab.motion_reference.motion_reference_cfg import MotionReferenceManagerCfg


class NewtonMotionReferenceManager(MotionReferenceManagerBase):
    """Motion-reference articulation access implemented directly with Newton views."""

    cfg: MotionReferenceManagerCfg

    # Warp writes the timestamps, so a Torch tensor version is not a clock.
    # Between sensor updates and resets repeated reads of the same buffers
    # need neither a GPU mask reduction nor a host synchronization.
    _frame_current = _data_current = False
    _unread_seconds = 0.0

    def _initialize_data(self):
        self._frame_current = self._data_current = False
        self._unread_seconds = 0.0
        super()._initialize_data()

    def update(self, dt: float, force_recompute: bool = False):
        self._frame_current = self._data_current = False
        super().update(dt, force_recompute)
        self._unread_seconds = 0.0 if force_recompute else self._unread_seconds + dt

    def _reset_data(self, env_ids: torch.Tensor):
        # PGMT also reassigns motions directly, at unchanged sensor time.
        self._frame_current = self._data_current = False
        self._unread_seconds = 0.0
        super()._reset_data(env_ids)

    def prefetch_control_step(self):
        """Avoid two GPU nonzero operations after a full unread sensor period.

        This clock is a lower bound across rows. A read, a forced update or
        even a partial reset restarts it. Sparse and augmented reads keep the
        original timestamp and assignment masks.
        """
        period = self.cfg.update_period
        if (
            not isinstance(period, (float, int))
            or self._unread_seconds < max(period, 1e-5)
            or len(self._motion_buffers) != 1
            or self._symmetric_augmentation_conditions_met
        ):
            return
        ids = self._ALL_INDICES
        name, buffer = next(iter(self._motion_buffers.items()))
        if self._motion_buffer_assignment[name] != slice(0, len(ids)):
            return
        clock = self._timestamp_torch
        buffer.fill_motion_data(ids, clock[:, None], self.env_origins, self._reference_frame)
        self._reference_frame_timestamp.copy_(clock)
        self._fill_selected_frames(ids)
        self._timestamp_last_update_torch.copy_(clock)
        self._is_outdated_torch.fill_(False)
        self._frame_current = self._data_current = True
        self._unread_seconds = 0.0

    @property
    def reference_frame(self):
        if self._frame_current:
            return self._reference_frame
        frame = super().reference_frame
        self._unread_seconds = 0.0
        self._frame_current = True
        return frame

    @property
    def data(self):
        if not self._data_current:
            self._update_outdated_buffers()
            self._unread_seconds = 0.0
            self._data_current = True
        return self._data

    def _create_articulation_view(self, prim_path: str):
        root_expr = resolve_articulation_root_expression(prim_path)
        articulation_view = ArticulationView(
            self._backend_manager.get_model(),
            path_expr_to_glob(root_expr),
            verbose=False,
            exclude_joint_types=[JointType.FREE, JointType.FIXED],
        )
        self._backend_manager.views[root_expr] = articulation_view
        return articulation_view

    @property
    def count(self) -> int:
        return self._view.count

    @property
    def max_dofs(self) -> int:
        return self._view.joint_dof_count

    def _view_joint_dof_names(self, view) -> list[str]:
        return list(view.joint_dof_names)

    def get_root_transforms(self) -> torch.Tensor:
        transforms = self._view.get_root_transforms(self._backend_manager.get_state_0())[:, 0]
        positions, quaternions = transform_to_vec_quat(transforms)
        return torch.cat([wp.to_torch(positions), wp.to_torch(quaternions)], dim=-1)

    def _get_backend_dof_positions(self) -> torch.Tensor:
        return wp.to_torch(self._view.get_dof_positions(self._backend_manager.get_state_0())[:, 0])

    def _get_backend_dof_velocities(self) -> torch.Tensor:
        return wp.to_torch(self._view.get_dof_velocities(self._backend_manager.get_state_0())[:, 0])

    def _get_backend_dof_limits(self) -> torch.Tensor:
        model = self._backend_manager.get_model()
        lower = wp.to_torch(self._view.get_attribute("joint_limit_lower", model)[:, 0])[0]
        upper = wp.to_torch(self._view.get_attribute("joint_limit_upper", model)[:, 0])[0]
        return torch.stack([lower, upper], dim=-1).unsqueeze(0)

    def _write_backend_reference_view_state(self, root_pose_w: torch.Tensor, joint_pos: torch.Tensor) -> None:
        state = self._backend_manager.get_state_0()
        mask = self._all_env_mask(root_pose_w.device)
        self._reference_view.set_root_transforms(state, self._to_warp(root_pose_w, wp.transformf), mask=mask)
        self._reference_view.set_root_velocities(
            state,
            self._to_warp(torch.zeros_like(root_pose_w[..., :6]), wp.spatial_vectorf),
            mask=mask,
        )
        self._reference_view.set_dof_positions(
            state,
            self._to_warp(joint_pos.unsqueeze(1), wp.float32),
            mask=mask,
        )
        self._reference_view.set_dof_velocities(
            state,
            self._to_warp(torch.zeros_like(joint_pos).unsqueeze(1), wp.float32),
            mask=mask,
        )

    def _all_env_mask(self, device: torch.device) -> wp.array:
        warp_device = "cuda" if device.type == "cuda" else "cpu"
        mask = np.ones(self.count, dtype=np.bool_)
        return wp.from_numpy(mask, dtype=wp.bool, device=warp_device)

    @staticmethod
    def _to_warp(values: torch.Tensor, dtype) -> wp.array:
        warp_device = "cuda" if values.device.type == "cuda" else "cpu"
        data = np.ascontiguousarray(values.detach().cpu().numpy())
        return wp.array(data, dtype=dtype, device=warp_device)

    def _invalidate_backend_impl(self) -> None:
        pass
