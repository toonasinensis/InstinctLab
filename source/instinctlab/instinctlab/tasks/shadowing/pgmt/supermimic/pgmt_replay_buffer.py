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
    # Consumed before replay by the reward observer and return sampler.
    collection_fields = (
        "native_reward",
        "native_foot_reward",
        "native_analytic_reward",
        "ref_level",
        "ref_family",
        "next_support",
    )

    def __init__(self, capacity, history_length):
        self.history_length = history_length
        self.store_diagnostics = True
        self.deduplicate = False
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
        if self.deduplicate:
            for key in self.collection_fields:
                record.pop(key, None)
            # Raw PGMT proprio ends in the unscaled last action, including resets.
            previous = record.pop("previous_action")
            width = previous.shape[-1]
            actual = record["proprio"][:, -width:]
            torch._assert_async(
                (actual.view(torch.int32) == previous.view(torch.int32)).all(),
                "Replay requires an exact last_action match. Disable deduplicate_replay for modified observations.",
            )
        record["terminated"] = record.get("failure", record["done"])
        record["truncated"] = record["done"] & ~record["terminated"]
        if self._storage is None:
            state = record["state"]
            schema = {key: FieldSpec(dim=tuple(value.shape[1:]), dtype=value.dtype) for key, value in record.items()}
            with torch.inference_mode(False):
                super().__init__(schema, self.capacity, state.shape[0], str(state.device))
                # ReplayBuffer writes the same storage in place, including on ring wrap.
                self._time_major = {key: value.transpose(0, 1) for key, value in self._storage.items()}
                if self.deduplicate:
                    self._time_major["previous_action"] = self._time_major["proprio"][..., -width:]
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

    def clear(self):
        self._step = self.num_transitions = 0
        self.added = 0
