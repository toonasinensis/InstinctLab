"""Evaluate a frozen Height187 model on future simulator transitions, without retaining training graphs."""

import copy
import torch
import torch.distributed as dist

from instinctlab.tasks.shadowing.pgmt.tensor_math import yaw_angle

from ..pgmt_models import PGMTDynamics
from ..utils.pgmt_terrain import TERRAIN_FAMILIES as HEIGHT187_FAMILIES
from .pgmt_wm_learner import PGMTRollout

TERRAIN_FAMILIES = (*HEIGHT187_FAMILIES, "stepping_stones")


def frozen_model(source):
    # Never copy an instance-bound compiled predict_delta.
    if type(source) is not PGMTDynamics:
        raise ValueError("Delayed validation requires the Height187 state dynamics")
    rep = copy.deepcopy(source.representation, {id(source.terrain): source.terrain})
    with torch.random.fork_rng(devices=[]):
        model = PGMTDynamics(
            rep,
            source.terrain,
            source.cfg,
            source.context_width,
            source.contact_indices,
            source.terrain_encoder[0].in_features,
            source.execution,
        )
    # The terrain and foot geometry are read-only. The expanded weights come from the snapshot.
    if source.foot_patch is not None:
        model.enable_foot_patch(source.foot_patch, seed=0)
    model.to(next(source.parameters()).device)
    model.load_state_dict(source.state_dict())
    return model.eval().requires_grad_(False)


def stratified_ids(family, level, count, seed):
    """Systematic sample of shuffled environments sorted by terrain stratum."""
    n = len(family)
    count = min(count, n)
    rng = torch.Generator(device=family.device).manual_seed(seed)
    order = torch.randperm(n, generator=rng, device=family.device)
    key = family.long() * 10 + level.long()
    order = order[key[order].argsort(stable=True)]
    offset = torch.rand((), generator=rng, device=family.device)
    return order[((torch.arange(count, device=family.device) + offset) * n / count).long().clamp_max(n - 1)]


class DelayedValidation:
    fields = (
        "state",
        "action",
        "previous_action",
        "next_state",
        "contact",
        "next_contact",
        "family",
        "level",
        "failure",
    )

    def __init__(self, learner, rank):
        self.cfg = learner.cfg
        self.rank = rank
        self.predictor = PGMTRollout(frozen_model(learner.dynamics), learner.context)
        self.pending = None

    @torch.no_grad()
    def step(self, model, replay, iteration, collected, flat):
        result = {}
        horizon = max(self.cfg.validation_horizons)
        if self.pending is not None:
            origin, start, was_flat = self.pending
            added = collected - start
            if flat != was_flat or not 0 <= added <= len(replay):
                self.pending = None
            elif added >= horizon:
                result = self.evaluate(replay, len(replay) - added, origin)
                result["snapshot_iteration"] = origin
                result["lag"] = iteration - origin
                self.pending = None
        if iteration % self.cfg.validation_interval == 0:
            self.predictor.dynamics.load_state_dict(model.state_dict())
            self.pending = iteration, collected, flat
        return result

    @torch.no_grad()
    def evaluate(self, replay, age, iteration):
        horizons = self.cfg.validation_horizons
        row = replay.rows(age)
        storage = replay.data
        ids = stratified_ids(
            storage["family"][row], storage["level"][row], self.cfg.validation_batch, iteration * 1009 + self.rank
        )
        ages = torch.full_like(ids, age)
        data = replay.sequences(ids, max(horizons), None, history=False, ages=ages, fields=self.fields)
        pred = self.predictor.predict(data, max(horizons))
        groups = data["family"][:, 0].long() * 10 + data["level"][:, 0].long()
        # Reduce raw sums and denominators together. No rank-local averaging or per-stratum collectives.
        rows = [self.statistics(data, pred, h, groups) for h in horizons]
        # Re-anchor the shortest horizon on actual terminations, including the last physical transition.
        short = min(horizons)
        failed = data["failure"].bool() & data["mask"].bool()
        which, end = failed[:, short - 1 :].nonzero(as_tuple=True)
        if len(which):
            tail = replay.sequences(ids[which], short, None, history=False, ages=ages[which] + end, fields=self.fields)
            rows.append(self.statistics(tail, self.predictor.predict(tail, short), short, groups[which]))
        else:
            rows.append(torch.zeros_like(rows[0]))
        sums = torch.stack(rows)
        if dist.is_initialized():
            dist.all_reduce(sums)
        metrics = {}
        for name, table in zip([f"h{h}" for h in horizons] + [f"failure/h{short}"], sums.cpu(), strict=True):
            self.summarize(metrics, name, table.sum(0).tolist())
            if name.startswith("failure"):
                continue
            for i, family in enumerate(TERRAIN_FAMILIES):
                block = table[i * 10 : (i + 1) * 10]
                if block[:, 0].sum() > 0:
                    self.summarize(metrics, f"{family}/{name}", block.sum(0).tolist())
                    for level, values in enumerate(block.tolist()):
                        if values[0]:
                            self.summarize(metrics, f"{family}/L{level}/{name}", values)
        return metrics

    def statistics(self, data, result, horizon, groups):
        model = self.predictor.dynamics
        layout = model.representation.layout
        t = horizon - 1
        valid = result["mask"][:, t]
        errors = result["errors"][:, t]
        columns = [torch.ones_like(valid), valid]
        for field in ("position", "rotation", "joint_position"):
            columns.append(errors[:, layout.delta[field]].square().mean(-1) * valid)

        def scan(state):
            return model.terrain.local(
                state[:, layout.state["position"]], yaw_angle(state[:, layout.state["rotation"]])
            )

        estimate, ok = scan(result["states"][:, t])
        actual, real_ok = scan(data["next_state"][:, t])
        scan_mask = valid * ok * real_ok
        columns.extend([scan_mask, (estimate - actual).abs().mean(-1) * scan_mask])
        if result["probabilities"] is not None:
            feet = self.predictor.contact_ids
            target = data["next_contact"][:, t].index_select(-1, feet).bool()
            switch = target != data["contact"][:, t].index_select(-1, feet).bool()
            estimate = result["probabilities"][:, t] > model.cfg.contact_threshold
            columns.extend(
                [
                    2 * (estimate & target).sum(1) * valid,
                    (estimate.int() + target.int()).sum(1) * valid,
                    switch.sum(1) * valid,
                    ((estimate != target) & switch).sum(1) * valid,
                ]
            )
        values = torch.stack(columns, 1)
        return values.new_zeros((10 * len(TERRAIN_FAMILIES), len(columns))).index_add_(0, groups, values)

    @staticmethod
    def summarize(metrics, name, values):
        total, valid, root, rotation, joint, nscan, mae, *contacts = values
        metrics[name + "/count"] = total
        metrics[name + "/valid_count"] = valid
        if total:
            metrics[name + "/valid_fraction"] = valid / total
        if not valid:
            return
        for field, error in (("root_m", root), ("rotation_rad", rotation), ("joint_rad", joint)):
            metrics[name + "/" + field] = (error / valid) ** 0.5
        if nscan:
            metrics[name + "/heightmap_mae_m"] = mae / nscan
        if contacts:
            num, denom, switches, wrong = contacts
            if denom:
                metrics[name + "/foot_contact_f1"] = num / denom
            metrics[name + "/switch_count"] = switches
            if switches:
                metrics[name + "/switch_error_rate"] = wrong / switches
