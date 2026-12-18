"""LAFAN named-NPZ input for the existing motion-reference pipeline."""

from __future__ import annotations

import json
import numpy as np
import torch
from pathlib import Path

from isaaclab.utils import configclass
from isaaclab.utils.math import convert_quat, quat_apply_inverse, quat_inv, quat_mul

from instinctlab.motion_reference import MotionSequence
from instinctlab.motion_reference.motion_files.amass_motion import AmassMotion
from instinctlab.motion_reference.motion_files.amass_motion_cfg import AmassMotionCfg
from instinctlab.utils.torch import ConcatBatchTensor

from ..selection import select_motion_files


class LafanNamedMotion(AmassMotion):
    """Preserve supplied velocities and link poses instead of differentiating them again."""

    def _refresh_motion_file_list(self) -> None:
        manifest_path = Path(self.cfg.manifest).expanduser()
        manifest = json.loads(manifest_path.read_text())
        files = select_motion_files([f["name"] for f in manifest["files"]], self.cfg.motion_names)
        self._all_motion_files = [str(Path(self.cfg.path).expanduser() / name) for name in files]
        self._init_motion_weights()

    def _read_motion_file(self, motion_file_idx: int) -> MotionSequence:
        path = Path(self._all_motion_files[motion_file_idx])
        with np.load(path, allow_pickle=False) as source:
            joints = [source["joint_names"].tolist().index(n) for n in self.isaac_joint_names]
            links = [source["body_names"].tolist().index(n) for n in self.link_of_interests]
            root = source["body_names"].tolist().index("pelvis")

            def tensor(name, ids):
                return torch.as_tensor(source[name][:, ids], dtype=torch.float32, device=self.buffer_device)

            position = tensor("body_pos_w", links)
            rotation = convert_quat(tensor("body_quat_w", links), to="xyzw")
            base_position = tensor("body_pos_w", root)
            base_rotation = convert_quat(tensor("body_quat_w", root), to="xyzw")
            linear = tensor("body_lin_vel_w", links)
            angular = tensor("body_ang_vel_w", links)
            base_linear = tensor("body_lin_vel_w", root)
            base_angular = tensor("body_ang_vel_w", root)
            root_q = base_rotation[:, None].expand_as(rotation)
            relative_position = position - base_position[:, None]
            rate = float(source["fps"].item())
            if rate != 50.0:
                raise ValueError(f"Expected 50 Hz LAFAN: {path}")
            return MotionSequence(
                joint_pos=tensor("joint_pos", joints),
                joint_vel=tensor("joint_vel", joints),
                base_pos_w=base_position,
                base_quat_w=base_rotation,
                base_lin_vel_w=base_linear,
                base_ang_vel_w=base_angular,
                link_pos_w=position,
                link_quat_w=rotation,
                link_lin_vel_w=linear,
                link_ang_vel_w=angular,
                link_pos_b=quat_apply_inverse(root_q, relative_position),
                link_quat_b=quat_mul(quat_inv(root_q), rotation),
                link_lin_vel_b=quat_apply_inverse(
                    root_q,
                    linear
                    - base_linear[:, None]
                    - torch.cross(base_angular[:, None].expand_as(relative_position), relative_position, dim=-1),
                ),
                link_ang_vel_b=quat_apply_inverse(root_q, angular - base_angular[:, None]),
                framerate=torch.tensor(rate),
                buffer_length=torch.tensor(len(position)),
            )

    def fill_init_reference_state(self, env_ids, env_origins, state_buffer):
        """Read the six reset fields at one common frame, preserving AMASS floor rounding."""
        if self.cfg.ensure_link_below_zero_ground:
            return super().fill_init_reference_state(env_ids, env_origins, state_buffer)
        bank = self._all_motion_sequences
        ids = self.env_ids_to_assigned_ids(env_ids).to(self.buffer_device)
        motion = self._assigned_env_motion_selection[ids]
        frame = (self._motion_buffer_start_time_s[ids] * bank.framerate[motion]).floor().long()
        frame = torch.minimum(frame.clamp_min(0), bank.buffer_length[motion] - 1)
        rows = bank.joint_pos._batch_starts[motion] + frame
        for name in ("joint_pos", "joint_vel", "base_pos_w", "base_quat_w", "base_lin_vel_w", "base_ang_vel_w"):
            value = getattr(bank, name)._concatenated_tensor[rows].to(self.output_device)
            if name == "base_pos_w":
                value += self._get_motion_based_origin(env_origins, env_ids)
                value[..., 2] += self.cfg.motion_start_height_offset
            getattr(state_buffer, name)[env_ids] = value

    def fill_motion_data(self, env_ids, sample_timestamp, env_origins, data_buffer):
        """Read all fields of a LAFAN frame using one shared concatenated index."""
        bank = self._all_motion_sequences
        ids = self.env_ids_to_assigned_ids(env_ids).to(self.buffer_device)
        motion = self._assigned_env_motion_selection[ids]
        time = self._motion_buffer_start_time_s[ids, None] + sample_timestamp.to(self.buffer_device)
        frames = torch.round(time * bank.framerate[motion, None])
        lengths = bank.buffer_length[motion, None]
        valid = frames < lengths
        data_buffer.validity[env_ids] = valid.to(self.output_device)
        # MotionSequence builds all 14 fields with the same clip lengths.
        # Keep the original last-frame padding and the validity flag separately.
        rows = bank.joint_pos._batch_starts[motion, None] + torch.where(valid, frames, lengths - 1).long()
        origin = self._get_motion_based_origin(env_origins, env_ids)
        for name in bank.attrs_with_frame_dim:
            value = getattr(bank, name)._concatenated_tensor[rows].to(self.output_device)
            if name == "base_pos_w":
                value = value + origin[:, None]
            elif name == "link_pos_w":
                value = value + origin[:, None, None]
            getattr(data_buffer, name)[env_ids] = value

        for name in (
            "joint_pos_mask",
            "joint_vel_mask",
            "base_pos_plane_mask",
            "base_pos_height_mask",
            "base_orientation_mask",
            "base_heading_mask",
            "link_pos_mask",
            "link_rot_mask",
        ):
            getattr(data_buffer, name).torch.index_fill_(0, env_ids, True)

    def _init_motion_bin_weights(self) -> None:
        # Include the final partial bin, reserving the entire 11-frame reference window.
        lengths = self._all_motion_sequences.buffer_length.to(self.buffer_device)
        counts = ((lengths - 11) // 50 + 1).long()
        self._motion_bin_weights = ConcatBatchTensor(batch_sizes=counts, data_shape=tuple(), device=self.buffer_device)
        self._motion_bin_weights._concatenated_tensor.fill_(1.0)

    def _sample_as_concat_motion_bins(self, assigned_ids: torch.Tensor) -> None:
        weights = self._motion_bin_weights
        selected = torch.multinomial(weights._concatenated_tensor, len(assigned_ids), replacement=True)
        motion_ids = torch.searchsorted(weights._batch_starts[1:], selected, right=True)
        bins = selected - weights._batch_starts[motion_ids]
        lengths = self._all_motion_sequences.buffer_length[motion_ids]
        lower = torch.maximum(bins * 50, torch.full_like(bins, 5))
        upper = torch.minimum((bins + 1) * 50 - 1, lengths - 11)
        frames = (
            lower + torch.floor(torch.rand(len(assigned_ids), device=self.buffer_device) * (upper - lower + 1)).long()
        )
        self._assigned_env_motion_selection[assigned_ids] = motion_ids
        self._motion_buffer_start_time_s[assigned_ids] = frames.float() / 50.0


@configclass
class LafanNamedMotionCfg(AmassMotionCfg):
    class_type: type | str = "{DIR}.motion:LafanNamedMotion"
    manifest: str = ""
    motion_names: list[str] | None = None
    motion_bin_length_s: float = 1.0
    env_starting_stub_sampling_strategy: str = "concat_motion_bins"
    ensure_link_below_zero_ground: bool = False
    motion_start_height_offset: float = 0.0
    motion_interpolate_func = None
    velocity_estimation_method = None
