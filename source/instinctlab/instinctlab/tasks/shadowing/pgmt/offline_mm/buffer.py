import hashlib
import json
import numpy as np
import torch
from pathlib import Path

from isaaclab.utils import configclass

from instinctlab.motion_reference import MotionSequence

from ..mdp.contact_labels import collision_vertices
from ..mdp.motion import LafanNamedMotion, LafanNamedMotionCfg
from ..online_mm.buffer import OnlineMotion


class PacketMotion(LafanNamedMotion):
    def _refresh_motion_file_list(self):
        source = Path(self.cfg.path)
        manifest = (source / "manifest.json").read_bytes()
        self.motion_data_key = hashlib.sha256(manifest).hexdigest()
        self.index = json.loads(manifest)
        if self.index["fps"] != 50 or self.index["points"] != 12:
            raise ValueError("Expected 50 Hz deployment references with 12 points")
        self.clips = self.index["clips"]
        self._all_motion_files = [str(source / (clip["name"] + ".npz")) for clip in self.clips]
        self._init_motion_weights()

    def _load_motion_sequences(self):
        lengths = [clip["ticks"] for clip in self.clips]
        self.cursor = torch.zeros(self.articulation_access.count, dtype=torch.long, device=self.device)
        self.ticks = torch.tensor(lengths, device=self.device)
        self.resume_tick = torch.tensor([c.get("resume_tick", c["ticks"]) for c in self.clips], device=self.device)
        self.starts = self.ticks.cumsum(0) - self.ticks
        self.stable = torch.zeros(sum(lengths), dtype=torch.bool, device=self.device)
        self.branch = torch.full_like(self.stable, -1, dtype=torch.long)
        self.aligned = torch.tensor(
            [clip.get("max_hold_yaw_deg", float("inf")) <= 5 for clip in self.clips], device=self.device
        )
        self.brake = torch.zeros_like(self.stable, dtype=torch.float32)
        self.profiles = {}
        for kind in ("walk", "stand", "turn", "backward"):
            self.profiles[kind] = torch.tensor(
                [i for i, clip in enumerate(self.clips) if clip["kind"] == kind], dtype=torch.long, device=self.device
            )
        self.vertices = collision_vertices(Path(self.articulation_access.cfg.robot_model_path))
        self._all_motion_sequences = MotionSequence.make_emtpy_concat_batch(
            [11 * n for n in lengths], len(self.isaac_joint_names), len(self.link_of_interests), self.device
        )
        self._all_motion_sequences.framerate.fill_(50)
        shape = (11 * sum(lengths), len(self.link_of_interests))
        self.reference_contact_labels = (
            torch.zeros(shape, dtype=torch.bool, device=self.device),
            torch.zeros(shape, dtype=torch.bool, device=self.device),
            torch.zeros(shape, device=self.device),
        )
        joints = [self.index["joints"].index(n) for n in self.isaac_joint_names]
        if set(self.index["joints"]) != set(self.isaac_joint_names):
            raise ValueError("MM joint set differs from training robot")
        begin = 0
        for i, (clip, name) in enumerate(zip(self.clips, self._all_motion_files, strict=True)):
            with np.load(name, allow_pickle=False) as data:
                poses = data["windows"]
                n = clip["ticks"]
                if poses.shape != (n, 12, 7 + len(joints)) or not np.isfinite(poses).all():
                    raise ValueError(f"Invalid reference packet in {name}")
                self.stable[begin : begin + n] = torch.as_tensor(data["stable"], device=self.device)
                for start in range(0, n, 256):
                    block = poses[start : start + 256]
                    ids = torch.arange(begin + start, begin + start + len(block), device=self.device)
                    windows = zip(block[..., :3], block[..., 3:7], block[..., 7:][..., joints], strict=True)
                    OnlineMotion.write_windows(self, ids, list(windows))
            if clip["kind"] == "brake":
                parent = self.profiles["walk"][clip["profile"]]
                row = self.starts[parent] + clip["parent_tick"]
                self.branch[row] = i
                self.brake[row] = clip["brake_m"]
            begin += n
        print(f"[Offline MM] {len(lengths)} clips, {begin} tick windows, manifest {self.motion_data_key}", flush=True)

    def _sample_as_concat_motion_bins(self, assigned_ids):
        self._assigned_env_motion_selection[assigned_ids] = self.profiles["walk"][0]
        self._motion_buffer_start_time_s[assigned_ids] = 0

    def reset(self, env_ids, symmetric_augmentation_mask_buffer):
        self.cursor[env_ids] = 0
        self._sample_assigned_env_starting_stub(env_ids)
        symmetric_augmentation_mask_buffer[env_ids] = False

    def fill_init_reference_state(self, env_ids, env_origins, state_buffer):
        self._motion_buffer_start_time_s[env_ids] = 0
        super().fill_init_reference_state(env_ids, env_origins, state_buffer)

    def fill_motion_data(self, env_ids, sample_timestamp, env_origins, data_buffer):
        timestamp = self.cursor[env_ids, None] * (11 / 50) + (sample_timestamp - sample_timestamp[:, :1])
        super().fill_motion_data(env_ids, timestamp, env_origins, data_buffer)

    @property
    def assigned_motion_lengths(self):
        return torch.full_like(self._motion_buffer_start_time_s, torch.inf)


@configclass
class PacketMotionCfg(LafanNamedMotionCfg):
    class_type: type = PacketMotion
    motion_bin_length_s: float | None = None
