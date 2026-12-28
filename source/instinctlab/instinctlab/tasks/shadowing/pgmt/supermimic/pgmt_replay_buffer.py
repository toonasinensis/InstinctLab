"""Terminal-inclusive replay with causal history, including ring wraparound.

PGMT retains actual terminal successor states, unlike the desktop state-only
buffer. A sampled sequence includes its terminal step and masks later resets.
"""

import torch
from tensordict import TensorDict

from .replay_buffer import FieldSpec, ReplayBuffer


class PGMTReplayBuffer(ReplayBuffer):
    # The runner regenerates reference targets from motion IDs, frames and placement.
    # PGMT uses previous_action for learning. prev_action is the native runner's copy.
    diagnostic_fields = frozenset(("previous_ref_velocity", "prev_action", "action_noise", "motion_time"))

    def __init__(self, capacity, history_length):
        self.history_length = history_length
        self.store_diagnostics = True
        self.capacity = capacity
        self._storage = None
        self._time_major = {}
        self._step = self.num_transitions = 0
        self.added = 0
        self.history_prefix = None

    def __len__(self):
        return self.size

    @property
    def pointer(self):
        return self._step

    @property
    def size(self):
        return self.num_transitions

    @property
    def data(self):
        return self._time_major.copy()

    def rows(self, ages):
        return (self.pointer - self.size + ages) % self.capacity

    @torch.no_grad()
    def insert(self, record):
        record = dict(record)
        if not self.store_diagnostics:
            record = {
                k: v for k, v in record.items() if k not in self.diagnostic_fields and not k.startswith("ref_ref_")
            }
        if "history" in record:
            history = record.pop("history")
            record["proprio"] = history[:, -1]
            if self.size == 0:
                with torch.inference_mode(False):
                    self.history_prefix = history[:, :-1].clone()
            elif self.size == self.capacity:
                ids = torch.arange(history.shape[0], device=history.device)
                oldest = self.histories(torch.zeros_like(ids), ids)
                assert self.history_prefix is not None
                self.history_prefix.copy_(oldest[:, 1:])
        record["terminated"] = record.get("failure", record["done"])
        record["truncated"] = record["done"] & ~record["terminated"]
        if self._storage is None:
            schema = {key: FieldSpec(dim=tuple(value.shape[1:]), dtype=value.dtype) for key, value in record.items()}
            with torch.inference_mode(False):
                super().__init__(schema, self.capacity, record["state"].shape[0], str(record["state"].device))
                # ReplayBuffer writes the same storage in place, including on ring wrap.
                self._time_major = {key: value.transpose(0, 1) for key, value in self._storage.items()}
        super().insert(TensorDict(record, batch_size=[self.num_envs]))
        self.added = min(self.added + 1, self.size)

    def histories(self, ages, env_ids):
        """Recover exactly the noisy native history, including resets and overwritten rows."""
        assert self.history_prefix is not None, "History was not stored in this replay"
        steps = self.data["episode_step"][self.rows(ages), env_ids]
        offsets = torch.arange(1 - self.history_length, 1, device=ages.device)
        history_ages = ages[..., None] + offsets
        history_ages = torch.maximum(history_ages, (ages - steps)[..., None])
        values = self.data["proprio"][self.rows(history_ages.clamp_min(0)), env_ids[..., None]]
        prefix = self.history_prefix[
            env_ids[..., None], (history_ages + self.history_length - 1).clamp(0, self.history_length - 2)
        ]
        return torch.where((history_ages < 0)[..., None], prefix, values)

    def sequences(self, env_ids, horizon, generator, history=True, ages=None, *, fields=None):
        if not 1 <= horizon <= self.size:
            raise ValueError("WM replay does not yet contain the requested horizon")
        device = env_ids.device
        age = (
            ages
            if ages is not None
            else torch.randint(self.size - horizon + 1, env_ids.shape, device=device, generator=generator)
        )
        rows = self.rows(age[:, None] + torch.arange(horizon, device=device))
        storage = self.data
        data = {key: storage[key][rows, env_ids[:, None]] for key in (storage if fields is None else fields)}
        if not self.store_diagnostics:
            for key in ("contact", "next_contact"):
                if key in data and data[key].dtype == torch.bool:
                    data[key] = data[key].float()
        if history and self.history_prefix is not None:
            data["history"] = self.histories(age[:, None] + torch.arange(horizon, device=device), env_ids[:, None])
        done = data["done"] if "done" in data else storage["done"][rows, env_ids[:, None]]
        alive = (~done).float().cumprod(1)
        data["mask"] = torch.cat((torch.ones_like(alive[:, :1]), alive[:, :-1]), 1)
        data["env_id"] = env_ids
        data["replay_age"] = age
        return data

    def prepare_recovery(self, options, command, frames):
        self.fall_by_motion = command.fall_by_motion
        # Construct once per collection. Only sample from training environments.
        data = self.data
        ages = torch.arange(self.size, device=data["done"].device)
        rows = self.rows(ages)
        wm = options.world_model
        stride = wm.holdout_stride
        keep = torch.ones(self.num_envs, device=ages.device, dtype=torch.bool) if not wm.wm_holdout else torch.arange(self.num_envs, device=ages.device) % stride != 0
        active = (data["recovery_gate"][rows] >= .5) & keep[None]
        self.wm_pool = active[:self.size - wm.horizon + 1].nonzero()
        h = max(options.policy.horizon, wm.horizon, *wm.validation_horizons)
        pool = active[:self.size - h + 1].nonzero()
        row, env = self.rows(pool[:, 0]), pool[:, 1]
        valid = data["frame"][row, env] + h + frames < command.label_lengths[data["motion"][row, env]]
        self.actor_pool = pool[valid]

    def mix(self, ids, ages, generator, actor=False):
        pool = self.actor_pool if actor else self.wm_pool
        fraction = self.actor_fraction if actor else self.wm_fraction
        # Fill the quota from recovery starts; replace excess positives with
        # negatives from the original random draw where available.
        # Draw only within eligible slots. Preserve all other indices and ages.
        eligible = self.data["recovery_enabled"][self.rows(ages), ids]
        slots = eligible.nonzero().flatten()
        full_ids, full_ages = ids, ages
        ids, ages = ids[slots], ages[slots]
        size = len(ids)
        count = round(size * fraction) if len(pool) else 0
        active = self.data["recovery_gate"][self.rows(ages), ids] >= .5
        neg = (~active).nonzero().flatten()
        if len(neg) < size-count and len(neg):
            extra = torch.randint(len(neg), (size-count-len(neg),), device=ids.device, generator=generator)
            neg = torch.cat((neg, neg[extra]))
        if count and len(neg):
            neg = neg[:size-count]
            pick = pool[torch.randint(len(pool), (count,), device=ids.device, generator=generator)]
            ids = torch.cat((ids[neg], pick[:, 1]))
            ages = torch.cat((ages[neg], pick[:, 0]))
            perm = torch.randperm(size, device=ids.device, generator=generator)
            ids, ages = ids[perm], ages[perm]
        ids = full_ids.scatter(0, slots, ids)
        ages = full_ages.scatter(0, slots, ages)
        actual = (self.data["recovery_gate"][self.rows(ages), ids] >= .5).float().mean()
        if actor:
            self.actor_actual = actual
        else:
            self.wm_actual = actual
        return ids, ages

    def clear(self):
        self._step = self.num_transitions = 0
        self.added = 0
