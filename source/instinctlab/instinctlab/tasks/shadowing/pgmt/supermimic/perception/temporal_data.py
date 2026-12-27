"""Load disjoint first episodes. No reference, label or true state enters the encoder."""

import hashlib
import json
import random
import torch
from collections import defaultdict

from .temporal import step_edge, visibility


def split(rows):
    clips = defaultdict(set)
    for r in rows:
        clips[r["category"]].add(r["clip"])
    rng = random.Random(42)
    held = set()
    for category in sorted(clips):
        held.update(rng.sample(sorted(clips[category]), 2 if category == "Walk" else 1))
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        motion = r["clip"] in held
        terrain = r["level"] == 8
        groups[("both" if motion else "terrain") if terrain else ("motion" if motion else "train")].append(i)
    return groups, sorted(held)


def donor_indices(rows):
    """Same motion, reference frame and yaw. Require a different terrain cell."""
    options = defaultdict(list)
    for i, r in enumerate(rows):
        options[r["clip"], r["frame"]].append(i)
    result = []
    for i, r in enumerate(rows):
        ids = options[r["clip"], r["frame"]]
        alternatives = [j for j in ids if rows[j]["terrain"] != r["terrain"]]
        if not alternatives:
            raise ValueError("No alternate terrain")
        result.append(alternatives[i % len(alternatives)])
    return result


class Trajectories:
    def __init__(self, directory, device):
        shards = []
        manifest = []
        parts = sorted(directory.glob("[0-9]/capture/manifest.json"))
        if len(parts) not in (2, 4):
            raise ValueError("Expected two legacy or four expanded shards")
        for path in parts:
            part = path.parents[1].name
            root = directory / part / "capture"
            info = json.loads((root / "manifest.json").read_text())
            manifest.append(info)
            for name in info["shards"]:
                shards.append(torch.load(root / name, map_location="cpu", weights_only=True))
        for key in ("checkpoint_sha256", "table_sha256", "seed", "sampling"):
            assert len({m.get(key) for m in manifest}) == 1
        if manifest[0].get("sampling") and len(parts) != 4:
            raise ValueError("Incomplete expanded dataset")
        self.rows = [r for data in shards for r in data["rows"]]
        assert len({r["case_id"] for r in self.rows}) == len(self.rows)
        self.groups, self.held = split(self.rows)
        self.device = device
        self.intrinsics = shards[0]["intrinsics"]
        self.donor = torch.tensor(donor_indices(self.rows), device=device)
        self.digest = hashlib.sha256(json.dumps(self.rows, sort_keys=True).encode()).hexdigest()
        for name in ("raw", "prop", "height", "near", "live", "valid", "xyz", "camera", "robot"):
            values = [s.pop(name) for s in shards]
            assert all(x.shape[1] == 100 for x in values)
            setattr(self, name, torch.cat(values).to(device))
        assert not ((~self.live[:, :-1]) & self.live[:, 1:]).any()
        self.ok = self.live & self.valid & (self.raw > 0).flatten(2).any(-1)
        assert torch.isfinite(self.height[self.ok]).all()
        # All groups use identical windows and identical supervision, including reset.
        train_ids = torch.tensor(self.groups["train"], device=device)
        idx, t = self.ok[train_ids].unfold(1, 8, 1).all(-1).nonzero(as_tuple=True)
        self.windows = torch.stack((train_ids[idx], t), 1)
        self.resets = self.windows[t == 0]
        self.offsets = torch.arange(-20, 8, device=device)

    def sample(self, prefix, generator, size=64):
        def pick(table, n):
            return table[torch.randint(len(table), (n,), generator=generator, device=self.device)]

        cold = size // 8
        ids, start = torch.cat((pick(self.resets, cold), pick(self.windows, size - cold))).unbind(1)
        time = start[:, None] + self.offsets[20 - prefix :]
        index = (ids[:, None], time.clamp_min(0))
        valid = (time >= 0) & self.ok[index]
        return self.raw[index], self.prop[index], valid, self.height[ids[:, None], time[:, prefix:]].float()

    def masks(self, ids):
        visible, history, unseen = visibility(
            self.xyz[ids], self.camera[ids], self.raw[ids], self.robot[ids], self.intrinsics
        )
        live = self.ok[ids, :, None]
        return dict(
            all=live.expand_as(visible),
            now=live & visible,
            history=live & history,
            unseen=live & unseen & (torch.arange(self.raw.shape[1], device=ids.device)[None, :, None] >= 20),
            early_unseen=live & unseen & (torch.arange(self.raw.shape[1], device=ids.device)[None, :, None] < 20),
            mature_history=live & history & (torch.arange(self.raw.shape[1], device=ids.device)[None, :, None] >= 20),
            feet=live & self.near[ids],
            foot_history=live & self.near[ids] & history,
            edge=live & step_edge(self.xyz[ids]),
        )
