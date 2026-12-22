"""SuperMimic-style autoregressive WM learner with PGMT terminal masks and BCE.

Sampling is external to captured updates. Loss is evaluated on integrated states;
normalization updates consume only newly collected training environments.
"""

import torch
from torch.nn import functional as F
from typing import TypedDict

from instinctlab.tasks.shadowing.pgmt.supermimic.distributed import DDP_CAPTURE_WARMUP, distributed_objective
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_learner_utils import (
    CapturedUpdate,
    compile_function,
    graph_state,
)
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.wm_learner import (
    WorldModelLearner as SuperMimicWorldModelLearner,
)
from instinctlab.tasks.shadowing.pgmt.tensor_math import yaw_angle

from .learner_utils import _capture_stream_and_pool
from .pgmt_learner_utils import build_optimizers, hidden_matrices, optimize


class Prediction(TypedDict):
    disagreement: torch.Tensor | None
    auxiliary_states: torch.Tensor | None
    loss: torch.Tensor
    states: torch.Tensor
    errors: torch.Tensor
    mask: torch.Tensor
    probabilities: torch.Tensor | None


class PGMTWorldModelLearner(SuperMimicWorldModelLearner):
    training_fields = ("state", "action", "previous_action", "next_state", "next_contact")

    def __init__(self, dynamics, context, cfg, optimizer_cfg, execution):
        self.context, self.optimizer_cfg, self.execution = context, optimizer_cfg, execution
        self.contact_ids = torch.as_tensor(dynamics.contact_indices, device=context.device, dtype=torch.long)
        super().__init__(dynamics, dynamics.representation, cfg, device=str(context.device))
        self.optimizer = self.optimizers[0]
        capture_stream = None
        if execution.distributed_wm_cuda_graph:
            capture_stream, _ = _capture_stream_and_pool(next(dynamics.parameters()).device)
        self.loss_forward = distributed_objective(
            dynamics, compile_function(self.loss, execution.compile != "none"), capture_stream=capture_stream
        )
        self.updates = 0
        self.frozen_validation = None

    def _build_optimizers(self):
        return [
            build_optimizers(
                self.dynamics, hidden_matrices(self.dynamics.trunk, output_in_sequence=False), self.optimizer_cfg
            )
        ]

    def _loss_weights(self):
        # PGMT's integrated-state error includes quaternion and terminal masks.
        return {}

    def _compile(self, fn):
        return compile_function(fn, self.execution.compile != "none")

    def _capture(self, fn, state):
        if self.execution.distributed_wm_cuda_graph:
            return CapturedUpdate(fn, self.graph_state, max(self.execution.capture_warmup, DDP_CAPTURE_WARMUP))
        return CapturedUpdate(fn, self.graph_state, self.execution.capture_warmup) if self.execution.cuda_graph else fn

    def release_distributed_graph(self):
        if self.execution.distributed_wm_cuda_graph:
            self._captured_update.reset()

    def _prepare_batches(self, batches):
        return batches

    def _batch_loss(self, td):
        loss, contact = self.loss_forward(td.to_dict())
        return loss, contact.reshape(1)

    def _optimize(self, loss):
        return optimize(self.optimizer, loss, self._all_params, self.optimizer_cfg)

    def _summarize(self, stats, norms):
        # Preserve PGMT last-minibatch loss and maximum gradient norm.
        return dict(loss=stats[-1][0], contact_bce=stats[-1][1], grad_norm=torch.stack(norms).amax())

    @property
    def capture_status(self):
        return {"wm": isinstance(self._captured_update, CapturedUpdate) and self._captured_update.captured}

    def graph_state(self):
        return graph_state([self.dynamics, self.dynamics.terrain], [self.optimizer]) + [self.context, self.contact_ids]

    def update(self, batches):
        result = super().update(batches)
        self.updates += len(batches)
        return result

    def prediction_initial(self, data):
        return data["state"][:, 0], None

    def prediction_step(self, state, carry, data, step, heights):
        state, logits = self.dynamics.predict_transition(
            state, data["action"][:, step], data["previous_action"][:, step], heights, self.context[data["env_id"]]
        )
        return state, logits, carry

    def ensemble_step(self, state, data, step, heights, scale):
        model = self.dynamics
        successor, logits, disagreement, predictions, contacts = model.predict_transition(
            state,
            data["action"][:, step],
            data["previous_action"][:, step],
            heights,
            self.context[data["env_id"]],
            members=True,
        )
        if "bootstrap" not in data:
            return successor, logits, disagreement, None
        # Each head trains on a resampled set of whole sequences. Roll the mean forward
        # just as the actor does, but supervise each member before averaging.
        k = model.cfg.ensemble_size

        def repeat(x):
            return x[:, None].expand(-1, k, -1).flatten(0, 1)

        rep = model.representation
        states = rep.integrate(repeat(state), predictions.flatten(0, 1))
        errors = rep.state_error(states, repeat(data["next_state"][:, step]))
        losses = (errors / scale).square().mean(-1).reshape(-1, k)
        target = data["next_contact"][:, step].index_select(-1, self.contact_ids)
        bce = F.binary_cross_entropy_with_logits(contacts, target[:, None].expand_as(contacts), reduction="none")
        losses = losses + model.cfg.contact_bce_weight * bce.mean(-1)
        return successor, logits, disagreement, (losses * data["bootstrap"]).mean(-1)

    def predict(self, data, horizon: int) -> Prediction:
        model = self.dynamics
        rep = model.representation
        state, carry = self.prediction_initial(data)
        norm = model.delta_norm if model.error_norm is None else model.error_norm
        scale = rep.nominal_error if rep.cfg.loss_scale == "bryson" else torch.maximum(norm.std(), rep.error_floor)
        states, probabilities, losses, errors, masks, auxiliary = [], [], [], [], [], []
        disagreements = []
        valid_prefix = state.new_ones(len(state))
        for step in range(horizon):
            heights, valid = model.terrain.local(
                state[:, rep.layout.state["position"]], yaw_angle(state[:, rep.layout.state["rotation"]])
            )
            member_loss = None
            if model.cfg.ensemble_size > 1:
                state, logits, u, member_loss = self.ensemble_step(state, data, step, heights, scale)
                disagreements.append(u)
            else:
                state, logits, carry = self.prediction_step(state, carry, data, step, heights)
            if carry is not None:
                auxiliary.append(carry)
            error = rep.state_error(state, data["next_state"][:, step])
            loss = (error / scale).square().mean(-1)
            if logits is not None:
                target = data["next_contact"][:, step].index_select(-1, self.contact_ids)
                loss = loss + model.cfg.contact_bce_weight * F.binary_cross_entropy_with_logits(
                    logits, target, reduction="none"
                ).mean(-1)
                probabilities.append(logits.sigmoid())
            valid_prefix = valid_prefix * valid
            masks.append(data["mask"][:, step] * valid_prefix)
            states.append(state)
            losses.append(loss if member_loss is None else member_loss)
            errors.append(error)
        mask = torch.stack(masks, 1)
        loss = (torch.stack(losses, 1) * mask).sum() / mask.sum().clamp_min(1)
        result: Prediction = dict(
            loss=loss,
            disagreement=torch.stack(disagreements, 1) if disagreements else None,
            auxiliary_states=torch.stack(auxiliary, 1) if auxiliary else None,
            states=torch.stack(states, 1),
            errors=torch.stack(errors, 1),
            mask=mask,
            probabilities=torch.stack(probabilities, 1) if probabilities else None,
        )
        return result

    def loss(self, data):
        result = self.predict(data, self.cfg.horizon)
        return self.prediction_loss(result, data)

    def prediction_loss(self, result, data):
        p, mask = result["probabilities"], result["mask"]
        metric = result["loss"].new_zeros(())
        if p is not None:
            with torch.no_grad():
                target = data["next_contact"][:, : p.shape[1]].index_select(-1, self.contact_ids)
                epsilon = self.dynamics.cfg.probability_epsilon
                bce = F.binary_cross_entropy(p.clamp(epsilon, 1 - epsilon), target, reduction="none").mean(-1)
                metric = (bce * mask).sum() / mask.sum().clamp_min(1)
        return result["loss"], metric

    @torch.no_grad()
    def update_normalization(self, replay, env_ids):
        model, rep = self.dynamics, self.dynamics.representation
        ids = env_ids[env_ids % self.cfg.holdout_stride != 0]
        inputs, deltas, errors = [], [], []
        ages = torch.arange(len(replay) - replay.added, len(replay), device=ids.device)
        for row in replay.rows(ages):
            data = {key: replay.data[key][row, ids] for key in ("state", "action", "previous_action", "next_state")}
            heights, valid = model.terrain.local(
                data["state"][:, rep.layout.state["position"]],
                yaw_angle(data["state"][:, rep.layout.state["rotation"]]),
            )
            inputs.append(
                model.inputs(data["state"], data["action"], data["previous_action"], heights, self.context[ids])[valid]
            )
            deltas.append(rep.target(data["state"], data["next_state"])[valid])
            if model.error_norm is not None:
                errors.append(rep.state_error(data["next_state"], data["state"])[valid])
        model.input_norm.update(torch.cat(inputs))
        model.delta_norm.update(torch.cat(deltas))
        if model.error_norm is not None:
            model.error_norm.update(torch.cat(errors))
        replay.added = 0

    def sample(self, replay, env_ids, generator, *, validation=False, horizon=None, fields=None):
        selected = env_ids % self.cfg.holdout_stride == 0
        eligible = env_ids[selected if validation else ~selected]
        count = self.cfg.validation_batch if validation else self.cfg.batch_size
        ids = eligible[torch.randint(len(eligible), (count,), device=eligible.device, generator=generator)]
        batch = replay.sequences(ids, horizon or self.cfg.horizon, generator, history=False, fields=fields)
        k = self.dynamics.cfg.ensemble_size
        if not validation and k > 1:
            draws = torch.randint(count, (count, k), device=ids.device, generator=generator)
            counts = torch.zeros_like(draws, dtype=torch.float32)
            batch["bootstrap"] = counts.scatter_add_(0, draws, torch.ones_like(counts))
        return batch

    @torch.no_grad()
    def validate(self, replay, env_ids, generator):
        horizon = max(self.cfg.validation_horizons)
        if self.frozen_validation is None:
            self.frozen_validation = self.sample(replay, env_ids, generator, validation=True, horizon=horizon)
        current = self.sample(replay, env_ids, generator, validation=True, horizon=horizon)
        metrics = {}
        layout = self.dynamics.representation.layout
        for name, data in (("fixed", self.frozen_validation), ("current", current)):
            result = self.predict(data, horizon)
            for length in self.cfg.validation_horizons:
                weight = result["mask"][:, length - 1]
                mean = lambda value: (value * weight).sum() / weight.sum().clamp_min(1)
                prefix = f"{name}/h{length}/"
                if result["disagreement"] is not None:
                    # Compare cumulative disagreement to normalized endpoint error on held-out Newton data.
                    kept = weight.bool()
                    u = result["disagreement"][:, :length].mean(1)[kept]
                    err = result["errors"][:, length - 1][kept] / self.dynamics.representation.nominal_error
                    if u.numel() >= 2:
                        x = u - u.mean()
                        y = err.square().mean(-1).sqrt()
                        y = y - y.mean()
                        denom = x.norm() * y.norm()
                        if denom > 0:
                            metrics[prefix + "uncertainty_error_pearson"] = float(x.dot(y) / denom)
                for field, tag in (
                    ("position", "root_m"),
                    ("rotation", "rotation_rad"),
                    ("joint_position", "joint_rad"),
                ):
                    err = result["errors"][:, length - 1, layout.delta[field]]
                    metrics[prefix + tag] = float(mean(err.square().mean(-1)).sqrt())
                state, target = result["states"][:, length - 1], data["next_state"][:, length - 1]
                scan, valid = self.dynamics.terrain.local(
                    state[:, layout.state["position"]], yaw_angle(state[:, layout.state["rotation"]])
                )
                real_scan, real_valid = self.dynamics.terrain.local(
                    target[:, layout.state["position"]], yaw_angle(target[:, layout.state["rotation"]])
                )
                scan_weight = weight * valid * real_valid
                metrics[prefix + "heightmap_mae_m"] = float(
                    ((scan - real_scan).abs().mean(-1) * scan_weight).sum() / scan_weight.sum().clamp_min(1)
                )
                if result["probabilities"] is not None:
                    predicted = result["probabilities"][:, length - 1] > self.dynamics.cfg.contact_threshold
                    actual = data["next_contact"][:, length - 1].index_select(-1, self.contact_ids).bool()
                    denominator = mean(predicted.sum(-1) + actual.sum(-1))
                    metrics[prefix + "foot_contact_f1"] = float(
                        2 * mean((predicted & actual).sum(-1)) / denominator.clamp_min(torch.finfo(weight.dtype).eps)
                    )
                metrics[prefix + "valid_fraction"] = float(weight.mean())
            if name == "current" and "family" in data:
                metrics.update(self._family_metrics(result, data["family"][:, 0]))
        return metrics

    def _family_metrics(self, result, family):
        """Current-replay WM errors split by terrain family (the frozen set may cover flat warmup only)."""
        from ..utils.pgmt_terrain import TERRAIN_FAMILIES

        layout, metrics = self.dynamics.representation.layout, {}
        for index in family.unique().tolist():
            label = TERRAIN_FAMILIES[index] if index < len(TERRAIN_FAMILIES) else f"family{index}"
            chosen = (family == index).float()
            for length in self.cfg.validation_horizons:
                weight = result["mask"][:, length - 1] * chosen
                if float(weight.sum()) == 0:  # no valid rollout of this family at this horizon: skip, don't log 0
                    continue
                for field, tag in (("position", "root_m"), ("joint_position", "joint_rad")):
                    err = result["errors"][:, length - 1, layout.delta[field]].square().mean(-1)
                    metrics[f"current/{label}/h{length}/{tag}"] = float(
                        ((err * weight).sum() / weight.sum().clamp_min(1)).sqrt()
                    )
        return metrics

    def state_dict(self):
        return dict(
            model=self.dynamics.state_dict(),
            optimizer=self.optimizer.state_dict(),
            updates=self.updates,
            frozen_validation=self.frozen_validation,
        )

    def load_state_dict(self, state):
        if isinstance(self._captured_update, CapturedUpdate):
            self._captured_update.reset()

        self.dynamics.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
        self.frozen_validation = state["frozen_validation"]
