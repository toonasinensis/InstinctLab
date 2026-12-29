"""LAFAN named-NPZ input for the existing motion-reference pipeline."""

from __future__ import annotations

import json
import torch
from functools import partial
from pathlib import Path

from isaaclab.utils import configclass
from isaaclab.utils.math import convert_quat, quat_apply_inverse, quat_inv, quat_mul

from instinctlab.motion_reference import MotionSequence
from instinctlab.motion_reference.motion_files.amass_motion import AmassMotion
from instinctlab.motion_reference.motion_files.amass_motion_cfg import AmassMotionCfg
from instinctlab.utils.torch import ConcatBatchTensor

from ..selection import select_motion_files
from .motion_chunks import frame_chunks, frame_ranges, named_frames


class LafanNamedMotion(AmassMotion):
    """Preserve supplied velocities and link poses instead of differentiating them again."""

    frame_gathers = None

    def _refresh_motion_file_list(self) -> None:
        manifest_path = Path(self.cfg.manifest).expanduser()
        manifest = json.loads(manifest_path.read_text())
        files = select_motion_files([f["name"] for f in manifest["files"]], self.cfg.motion_names)
        self._all_motion_files = [str(Path(self.cfg.path).expanduser() / name) for name in files]
        self._manifest_frames = {
            str(Path(self.cfg.path).expanduser() / row["name"]): row["frames"]
            for row in manifest["files"]
            if "frames" in row
        }
        if len(self._manifest_frames) != len(manifest["files"]):
            self._manifest_frames = {}
        self._init_motion_weights()

    def _load_motion_sequences(self):
        limit = self.cfg.load_chunk_frames
        if not limit or not self._manifest_frames:
            return super()._load_motion_sequences()
        lengths = [self._manifest_frames[p] for p in self._all_motion_files]
        if not lengths or min(lengths) < 1:
            raise ValueError("Invalid motion lengths in PGMT manifest")
        bank = MotionSequence.make_emtpy_concat_batch(
            buffer_lengths=lengths,
            num_joints=self.articulation_access.max_dofs,
            num_links=self.num_link_to_ref,
            device=self.buffer_device,
        )
        bank.framerate.fill_(50)
        bank.buffer_length.copy_(bank.joint_pos._batch_sizes)
        read = partial(named_frames, joint_names=self.isaac_joint_names, link_names=self.link_of_interests)
        for rows, fields in frame_chunks(self._all_motion_files, lengths, limit, read):
            target = {k: getattr(bank, k)._concatenated_tensor[rows] for k in bank.attrs_with_frame_dim}
            for name, frames in fields.items():
                if frames.shape != target[name].shape:
                    raise ValueError(f"Invalid shape for PGMT motion field {name}: {frames.shape}")
                target[name].copy_(frames)
            for key in ("base_quat_w", "link_quat_w"):
                target[key].copy_(convert_quat(target[key], to="xyzw"))
            del fields
        # Retain clip boundaries for long trajectories. Pack only short
        # ones so scripted rotations have enough rows to occupy the GPU.
        for _, rows in frame_ranges(lengths, min(limit, 4096)):
            target = {k: getattr(bank, k)._concatenated_tensor[rows] for k in bank.attrs_with_frame_dim}
            relative = self._relative_fields(target)
            for key, value in relative.items():
                target[key].copy_(value)
            del relative
        self._all_motion_sequences = bank

    @staticmethod
    def _relative_fields(fields):
        root_q = fields["base_quat_w"][:, None].expand_as(fields["link_quat_w"])
        relative_position = fields["link_pos_w"] - fields["base_pos_w"][:, None]
        angular = fields["base_ang_vel_w"][:, None]
        return dict(
            link_pos_b=quat_apply_inverse(root_q, relative_position),
            link_quat_b=quat_mul(quat_inv(root_q), fields["link_quat_w"]),
            link_lin_vel_b=quat_apply_inverse(
                root_q,
                fields["link_lin_vel_w"]
                - fields["base_lin_vel_w"][:, None]
                - torch.cross(angular.expand_as(relative_position), relative_position, dim=-1),
            ),
            link_ang_vel_b=quat_apply_inverse(root_q, fields["link_ang_vel_w"] - angular),
        )

    def _read_motion_file(self, motion_file_idx: int) -> MotionSequence:
        path = self._all_motion_files[motion_file_idx]
        fields = {
            k: torch.as_tensor(v, dtype=torch.float32, device=self.buffer_device)
            for k, v in named_frames(path, self.isaac_joint_names, self.link_of_interests).items()
        }
        for key in ("base_quat_w", "link_quat_w"):
            fields[key] = convert_quat(fields[key], to="xyzw")
        return MotionSequence(
            **fields,
            **self._relative_fields(fields),
            framerate=torch.tensor(50.0),
            buffer_length=torch.tensor(len(fields["joint_pos"])),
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
        if self.frame_gathers is not None and rows.is_cuda and rows.device == env_ids.device == origin.device:
            from .frame_gather import FrameGather

            gather = self.frame_gathers.get(id(data_buffer))
            if gather is None or gather.bank is not bank:
                gather = self.frame_gathers[id(data_buffer)] = FrameGather(bank, data_buffer)
            gather(env_ids, rows, origin)
            return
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
        # The generic constructor sums the sequence with Python's sum().
        # Avoid one CUDA operation per clip when the manifest is large.
        self._motion_bin_weights = ConcatBatchTensor(
            batch_sizes=counts.tolist(), data_shape=tuple(), device=self.buffer_device
        )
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
    load_chunk_frames: int = 0
    motion_names: list[str] | None = None
    motion_bin_length_s: float = 1.0
    env_starting_stub_sampling_strategy: str = "concat_motion_bins"
    ensure_link_below_zero_ground: bool = False
    motion_start_height_offset: float = 0.0
    motion_interpolate_func = None
    velocity_estimation_method = None
