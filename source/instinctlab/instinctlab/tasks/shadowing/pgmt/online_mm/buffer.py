import numpy as np
import torch
from contextlib import ExitStack
from pathlib import Path

from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms, convert_quat

from instinctlab.motion_reference import MotionSequence
from instinctlab.utils.math import quat_angular_velocity

from ..mdp.contact_labels import collision_vertices, labels_from_pose
from ..mdp.motion import LafanNamedMotion, LafanNamedMotionCfg, _named_motion_sequence
from .motion import CONTROL_DT, MotionMatcher


class OnlineMotion(LafanNamedMotion):
    generative = True

    def _refresh_motion_file_list(self):
        self._all_motion_files = [f"online_mm_{i}" for i in range(self.articulation_access.count)]
        self._init_motion_weights()

    def _load_motion_sequences(self):
        count = len(self._all_motion_files)
        self.streams = []
        self.handles = ExitStack()
        try:
            for _ in range(count):
                stream = MotionMatcher(self.cfg.library, self.cfg.path)
                self.streams.append(self.handles.enter_context(stream.open(self.isaac_joint_names)))
        except BaseException:
            self.handles.close()
            raise
        self.vertices = collision_vertices(Path(self.articulation_access.cfg.robot_model_path))
        self._all_motion_sequences = MotionSequence.make_emtpy_concat_batch(
            [11] * count, len(self.isaac_joint_names), len(self.link_of_interests), self.device
        )
        self._all_motion_sequences.framerate.fill_(50)
        shape = (11 * count, len(self.link_of_interests))
        self.reference_contact_labels = (
            torch.zeros(shape, dtype=torch.bool, device=self.device),
            torch.zeros(shape, dtype=torch.bool, device=self.device),
            torch.zeros(shape, device=self.device),
        )
        self.walking_clip_count = count
        self.motion_data_key = Path(self.cfg.path).name
        self.reset_streams(torch.arange(count, device=self.device))

    def _sample_as_concat_motion_bins(self, assigned_ids):
        self._assigned_env_motion_selection[assigned_ids] = assigned_ids.long()
        self._motion_buffer_start_time_s[assigned_ids] = 0

    def reset(self, env_ids, symmetric_augmentation_mask_buffer):
        self._sample_assigned_env_starting_stub(env_ids)
        symmetric_augmentation_mask_buffer[env_ids] = False

    def reset_streams(self, ids):
        self.write_windows(ids, [self.streams[i].reset() for i in ids.tolist()])

    def fill_motion_data(self, env_ids, sample_timestamp, env_origins, data_buffer):
        super().fill_motion_data(env_ids, sample_timestamp - sample_timestamp[:, :1], env_origins, data_buffer)

    @property
    def assigned_motion_lengths(self):
        return torch.full_like(self._motion_buffer_start_time_s, torch.inf)

    def write_windows(self, ids, windows):
        p, q, j = (torch.as_tensor(np.stack(parts), dtype=torch.float32, device=self.device) for parts in zip(*windows))
        q = convert_quat(q, to="xyzw")
        batch = len(windows)
        local = self.forward_kinematics_func(j.flatten(0, 1)).reshape(batch, 12, -1, 7)
        pos, rot = combine_frame_transforms(
            p[:, :, None].expand_as(local[..., :3]),
            q[:, :, None].expand_as(local[..., 3:]),
            local[..., :3],
            local[..., 3:],
        )

        def first(x):
            return x[:, :-1].flatten(0, 1)

        def linear(x):
            return (x.diff(dim=1) / CONTROL_DT).flatten(0, 1)

        def angular(x):
            return quat_angular_velocity(first(x), x[:, 1:].flatten(0, 1), CONTROL_DT)

        bodies = first(pos), first(rot), linear(pos), angular(rot)
        seq = _named_motion_sequence(first(j), linear(j), bodies, (first(p), first(q), linear(p), angular(q)), 50)
        rows = (ids[:, None] * 11 + torch.arange(11, device=self.device)).flatten()
        for name in MotionSequence.attrs_with_frame_dim:
            getattr(self._all_motion_sequences, name)._concatenated_tensor[rows] = getattr(seq, name)
        labels = labels_from_pose(
            bodies[0].cpu().numpy(),
            convert_quat(bodies[1], to="wxyz").cpu().numpy(),
            bodies[2].cpu().numpy(),
            self.link_of_interests,
            self.vertices,
        )
        for dest, key in zip(self.reference_contact_labels, ("contact", "valid", "bottom"), strict=True):
            dest[rows] = torch.as_tensor(labels[key], device=self.device)


@configclass
class OnlineMotionCfg(LafanNamedMotionCfg):
    class_type: type = OnlineMotion
    library: str = ""
    motion_bin_length_s: float | None = None
