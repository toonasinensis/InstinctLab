"""Height187 policy sensor. The simulator, dynamics and critic keep the live terrain."""

import torch
from tensordict import TensorDict

from instinctlab.tasks.shadowing.pgmt.tensor_math import yaw_angle

from .learners.pgmt_learner_utils import compile_function


class ActorScan:
    def __init__(self, mdp, generator, *, period_steps, offset_m, noise_m, compile_sample=False):
        if not isinstance(period_steps, int) or period_steps < 1 or offset_m < 0 or noise_m < 0:
            raise ValueError("Invalid actor scan period or noise bounds")
        self.period = period_steps
        self.offset_m = offset_m
        self.noise_m = noise_m
        self.generator = generator
        self.field = mdp.heightfield
        self.layout = mdp.state_layout
        self.section = mdp.observation_layout["terrain"]
        self.cells = torch.arange(len(self.field.local_xy), device=self.field.local_xy.device)
        self.sample = compile_function(self._sample, compile_sample)
        self.offset = None

    def _seeds(self, *shape):
        return torch.randint(2**31, shape, device=self.cells.device, dtype=torch.int32, generator=self.generator)

    def _pose(self, state):
        yaw = yaw_angle(state[:, self.layout["rotation"]])
        return torch.cat((state[:, self.layout["position"]], yaw[:, None]), dim=1)

    def _sample(self, pose, offset, seed):
        yaw = pose[:, 3]
        dx, dy, dz = offset.unbind(1)
        c, s = yaw.cos(), yaw.sin()
        # Shift in the sensor frame before interpolation. Positive dz raises the map.
        shift = torch.stack((c * dx - s * dy, s * dx + c * dy, torch.zeros_like(dz)), dim=1)
        heights, valid = self.field.local(pose[:, :3] + shift, yaw)
        torch._assert_async(valid.all(), "Actor scan outside terrain raster")
        return heights + dz[:, None] + self._noise(seed)

    def _noise(self, seed):
        # T3's counter-based integer mix reproduces all cells from one stored frame seed.
        x = (seed[:, None].long() + self.cells * 0x9E3779B9) & 0xFFFFFFFF
        x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
        x = ((x ^ (x >> 15)) * 0x4F1BBCDD) & 0xFFFFFFFF
        uniform = ((x ^ (x >> 16)) >> 8).float() * (2**-24)
        return (2 * uniform - 1) * self.noise_m

    def observation(self, clean, heights):
        return torch.cat((clean[:, : self.section.start], heights), dim=1)

    def collect(self, state, record):
        """Keep the capture pose even if the preceding refresh has left the replay ring."""
        step = record["episode_step"]
        offset = state.new_empty(len(step), 3).uniform_(-self.offset_m, self.offset_m, generator=self.generator)
        pose, seed = self._pose(state), self._seeds(len(step))
        if self.offset is not None:
            refresh = step.remainder(self.period) == 0
            offset = torch.where((step == 0)[:, None], offset, self.offset)
            pose = torch.where(refresh[:, None], pose, self.pose)
            seed = torch.where(refresh, seed, self.seed)
        self.offset, self.pose, self.seed = offset, pose, seed
        record.update(scan_offset=offset, scan_pose=pose, scan_seed=seed)
        return self.sample(pose, offset, seed)

    def prepare(self, data, horizon):
        """Draw once outside graph capture. Survival replay selects the same rows and seeds."""
        step = data["episode_step"][:, 0]
        return TensorDict(
            dict(
                start=step,
                offset=data["scan_offset"][:, 0],
                pose=data["scan_pose"][:, 0],
                seeds=torch.cat((data["scan_seed"][:, :1], self._seeds(len(step), horizon)), dim=1),
            ),
            batch_size=[len(step)],
        )

    def rollout(self, scan, state, step, held):
        if step == 0:
            return self.sample(scan["pose"], scan["offset"], scan["seeds"][:, 0])
        fresh = self.sample(self._pose(state), scan["offset"], scan["seeds"][:, step])
        refresh = (scan["start"] + step).remainder(self.period) == 0
        return torch.where(refresh[:, None], fresh, held)

    def refresh_rows(self, start):
        """Pack each refresh phase into a fixed-width gather for CUDA graphs.

        topk produces distinct padding indices. Overfull phases must switch
        the whole batch to the dense implementation before the graph runs.
        """
        phase = torch.arange(self.period, device=start.device)
        mask = (start[None] + phase[:, None]).remainder(self.period) == 0
        width = min(len(start), 128 * ((3 * len(start) + 256 * self.period - 1) // (256 * self.period)))
        indices = mask.int().topk(width, dim=1, sorted=False).indices
        return indices, (mask.sum(1) > width).any()

    def refresh_features(self, scan, state, step, rows, previous, encode):
        """Only fresh rows update the CNN. Gradients from all held uses add
        back into the feature of the original exposure, including its pose.
        """
        ids = rows[step % self.period]
        fresh = self.sample(self._pose(state[ids]), scan["offset"][ids], scan["seeds"][ids, step])
        active = (scan["start"][ids] + step).remainder(self.period) == 0
        updated = torch.where(active[:, None], encode(fresh), previous[ids])
        return torch.index_copy(previous, 0, ids, updated)
