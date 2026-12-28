"""Neural models contain no training loop, simulator, or reward policy."""

import torch
import torch.distributed as dist
from dataclasses import replace
from torch import nn
from torch.utils.checkpoint import checkpoint

from instinct_rl.modules.normalizer import EmpiricalNormalization

from .config import DynamicsCfg, ExecutionCfg
from .foot_patch import FootPatch
from .models import Dynamics as SuperMimicDynamics
from .pgmt_representation import DeltaRepresentation


def _merge_ema(mean, variance, count, delta, batch_var, n):
    """EMA of first and second moments, expressed around the old mean for stability."""
    rate = torch.where(count == 0, 1.0, 0.01).float()
    variance.lerp_(batch_var, rate)
    variance.add_(delta.square() * (rate * (1 - rate)))
    mean.add_(delta * rate)
    count.add_(n.to(count.dtype))


class PolicyInputBatch:
    """Accumulate real observations only. Keep all persistent state in the playback normalizer."""

    def __init__(self, norm, history_width, history_length, joints):
        self.norm = norm
        self.history_length = history_length
        self.action = slice(history_width - history_length * joints, history_width)
        width = norm._mean.shape[-1] - norm.scan_width
        self.pending = norm._mean.new_zeros(2 * width + 1)

    @torch.no_grad()
    def observe(self, observation, action):
        # All action lags use the distribution sent to the simulator, including collection noise.
        sums, squares = self.pending[:-1].chunk(2)
        shifted = observation[:, : sums.numel()] - self.norm._mean[:, : sums.numel()]
        shifted[:, self.action] = (action - self.norm._mean[:, self.action][:, : action.shape[-1]]).repeat(
            1, self.history_length
        )
        sums.add_(shifted.sum(0))
        squares.add_(shifted.square().sum(0))
        self.pending[-1].add_(len(observation))

    @torch.no_grad()
    def finish(self):
        if dist.is_initialized():
            dist.all_reduce(self.pending)
        n = self.pending[-1]
        torch._assert_async(torch.isfinite(self.pending).all() & (n > 0), "Invalid policy normalization batch")
        delta, second = (self.pending[:-1] / n).chunk(2)
        norm = self.norm
        mean, var = norm._mean[0, : len(delta)], norm._var[0, : len(delta)]
        _merge_ema(mean, var, norm.count, delta, (second - delta.square()).clamp_min_(0), n)
        std = norm._std[0, : len(delta)]
        std.copy_(var.sqrt())
        # Frozen players and the training normalizer both divide by (_std + eps).
        std[self.action].clamp_min_(0.05).sub_(norm.eps)
        self.pending.zero_()


class RunningMoments(nn.Module):
    """SuperMimic's online global moments, collected independently of forwards."""

    def __init__(self, width, epsilon=1e-2, max_count=2e8):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("variance", torch.ones(width))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.epsilon = epsilon
        self.max_count = max_count

    @torch.no_grad()
    def update(self, values, *, ema=False):
        if not ema and self.count >= self.max_count:
            return 0
        values = values.reshape(-1, self.mean.numel()).float()
        shifted = values - self.mean
        stats = torch.cat((shifted.sum(0), shifted.square().sum(0), values.new_tensor([len(values)])))
        if dist.is_initialized():
            dist.all_reduce(stats)
        total_batch = stats[-1]
        samples = int(total_batch.item())
        if not samples:
            return 0
        if not torch.isfinite(stats).all():
            raise FloatingPointError("Nonfinite world-model normalization data")
        summed, squared = stats[:-1].chunk(2)
        delta = summed / total_batch
        variance = (squared / total_batch - delta.square()).clamp_min(0)
        if ema:
            _merge_ema(self.mean, self.variance, self.count, delta, variance, total_batch)
            return samples
        total = self.count + total_batch
        self.variance.copy_(
            (self.variance * self.count + variance * total_batch + delta.square() * self.count * total_batch / total)
            / total
        )
        self.mean.add_(delta * (total_batch / total))
        self.count.copy_(total)
        return samples

    def std(self):
        return (self.variance + self.epsilon**2).sqrt()

    def forward(self, values):
        return (values - self.mean) / self.std()


def mlp(widths):
    layers = []
    for index, (left, right) in enumerate(zip(widths[:-1], widths[1:])):
        layers.append(nn.Linear(left, right))
        if index < len(widths) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class PGMTPolicy(nn.Module):
    """Reuse PGMT CNN/TF weights and observation semantics through one policy interface."""

    def __init__(self, network, normalizer, execution: ExecutionCfg):
        super().__init__()
        self.network, self.execution = network, execution
        object.__setattr__(self, "normalizer", normalizer)
        self.network.amp, self.network.amp_heads = execution.bf16, execution.bf16_heads
        if hasattr(network, "actor_bf16"):
            network.actor_bf16 = execution.actor_bf16
        elif execution.actor_bf16:
            raise ValueError("actor_bf16 requires the Height187 multi-encoder actor")

    def normalized_action(self, observation, encoded_scan=None):
        inputs = self.network.inputs(self.normalizer(observation))
        return self.network.action_from_inputs(*inputs, encoded_scan=encoded_scan)

    def forward(self, observation, encoded_scan=None):
        if self.execution.fused_actor or encoded_scan is not None:
            if self.execution.actor_recompute and torch.is_grad_enabled():
                return checkpoint(
                    self.normalized_action,
                    observation,
                    encoded_scan,
                    use_reentrant=False,
                    preserve_rng_state=False,
                    early_stop=False,
                )
            return self.normalized_action(observation, encoded_scan)
        inputs = self.network.inputs(self.normalizer(observation))
        if self.execution.actor_recompute and torch.is_grad_enabled():
            return checkpoint(
                self.network.action_from_inputs,
                *inputs,
                use_reentrant=False,
                preserve_rng_state=False,
                early_stop=False
            )
        return self.network.action_from_inputs(*inputs)

    def finish_collection(self):
        if hasattr(self.network, "intent"):
            self.network.intent = self.network.intent.detach()

    def collect(self, observation):
        # Native forward records encoder/selector diagnostics used by the viewer.
        return self.network(self.normalizer(observation))


class PGMTDynamics(SuperMimicDynamics):
    def __init__(
        self,
        representation,
        terrain,
        cfg: DynamicsCfg,
        context_width: int,
        contact_ids,
        scan_points: int,
        execution: ExecutionCfg,
    ):
        nn.Module.__init__(self)
        self.representation, self.cfg = representation, cfg
        self.execution = replace(execution, bf16=True) if execution.wm_bf16 else execution
        self.rollout_weights = None
        self.context_width = context_width
        object.__setattr__(self, "terrain", terrain)
        layout = representation.layout
        self.predict_contact, self.predict_force = cfg.predict_contact, False
        self.contact_input = False
        self.contact_indices = tuple(contact_ids)
        self.foot_patch = None
        self.input_norm = RunningMoments(
            layout.feature_width + 2 * layout.joints + context_width, representation.cfg.state_norm_epsilon
        )
        self.delta_norm = RunningMoments(representation.prediction_dim, representation.cfg.delta_norm_epsilon)
        self.error_norm = (
            None
            if representation.cfg.kind == "delta"
            else RunningMoments(layout.delta.width, representation.cfg.delta_norm_epsilon)
        )
        self.terrain_encoder = mlp((scan_points, *cfg.terrain_widths))
        # The legacy terrain encoder ends with SiLU; retain that exact architecture.
        self.terrain_encoder.append(nn.SiLU())
        layers, width = [], self.input_norm.mean.numel() + cfg.terrain_widths[-1]
        for _ in range(cfg.hidden_layers):
            layers.extend((nn.Linear(width, cfg.hidden_width), nn.LayerNorm(cfg.hidden_width), nn.SiLU()))
            width = cfg.hidden_width
        self.trunk = nn.Sequential(*layers)
        self.delta_head = nn.Linear(width, representation.prediction_dim)
        self.contact_head = nn.Linear(width, len(contact_ids)) if cfg.predict_contact else None
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def enable_foot_patch(self, patch: FootPatch, seed: int):
        """Extend the freshly initialized Base without perturbing its shared parameters or RNG."""
        old = self.trunk[0]
        device = old.weight.device
        layer = nn.utils.skip_init(nn.Linear, old.in_features + patch.width, old.out_features, device=device)
        generator = torch.Generator(device=device).manual_seed(seed + 90001)
        with torch.no_grad():
            bound = layer.in_features**-0.5
            layer.weight.uniform_(-bound, bound, generator=generator)
            layer.weight[:, : old.in_features].copy_(old.weight)
            layer.bias.copy_(old.bias)
        self.trunk[0] = layer
        # Collect the extra channels with the normal input moments, including
        # the same training-only rows and distributed reduction.
        self.input_norm = RunningMoments(self.input_norm.mean.numel() + patch.width, self.input_norm.epsilon).to(device)
        self.foot_patch = patch

    def inputs(self, state, action, previous_action, heights, context, *, clearance=None):
        position = state[..., self.representation.layout.state["position"]]
        ground, _ = self.terrain.query(position[..., :-1])
        parts = (self.representation.represent(state, ground), action, previous_action)
        if self.foot_patch is not None:
            parts += (self.foot_patch(state) if clearance is None else clearance,)
        # PGMTMDP.value_features reads the physical context from the final channels.
        return torch.cat((*parts, context), -1)

    def prepare_rollout_weights(self):
        """Read fresh parameters after the WM update, inside the actor graph."""
        if not self.execution.bf16 or self.trunk[0].weight.requires_grad:
            raise ValueError("Shared rollout casts require a frozen BF16 dynamics trunk")
        self.rollout_weights = tuple((layer.weight.bfloat16(), layer.bias.bfloat16()) for layer in self.trunk[::3])

    def predict_delta(self, normalized, heights):
        with torch.autocast(
            device_type=heights.device.type, dtype=torch.bfloat16, enabled=self.execution.bf16 and heights.is_cuda
        ):
            terrain = self.terrain_encoder(heights)
            if self.foot_patch is None:
                features = (normalized, terrain)
            else:
                end = normalized.shape[-1] - self.context_width
                start = end - self.foot_patch.width
                features = (normalized[:, :start], normalized[:, end:], terrain, normalized[:, start:end])
            hidden = torch.cat(features, -1)
            if self.rollout_weights is not None:
                for i in range(0, len(self.trunk), 3):
                    hidden = torch.nn.functional.linear(hidden, *self.rollout_weights[i // 3])
                    norm = self.trunk[i + 1]
                    if self.execution.fused_frozen_wm:
                        from .frozen_dynamics import frozen_norm_silu

                        last = i + 3 == len(self.trunk)
                        hidden = frozen_norm_silu(
                            hidden, norm.weight, norm.bias, norm.eps, last and not self.execution.bf16_heads
                        )
                    else:
                        hidden = self.trunk[i + 2](norm(hidden))
            else:
                hidden = self.trunk(hidden)
            if self.execution.bf16 and not self.execution.bf16_heads:
                with torch.autocast(device_type=heights.device.type, enabled=False):
                    return self.predict_heads(hidden.float())
            return self.predict_heads(hidden)

    def predict_heads(self, hidden):
        return self.delta_head(hidden).float(), (
            self.contact_head(hidden).float() if self.contact_head is not None else None
        )

    def predict_transition(self, state, action, previous_action, heights, context, *, recompute=False, clearance=None):
        normalized = self.input_norm(self.inputs(state, action, previous_action, heights, context, clearance=clearance))
        if recompute and torch.is_grad_enabled():
            delta, logits = checkpoint(
                self.predict_delta, normalized, heights, use_reentrant=False, preserve_rng_state=False, early_stop=False
            )
        else:
            delta, logits = self.predict_delta(normalized, heights)
        prediction = delta * self.delta_norm.std() + self.delta_norm.mean
        return self.representation.integrate(state, prediction), logits

    def forward(self, rep_state, action, aux_state, sim_ctx, *, previous_action, recompute=False):
        state = self.representation.reconstruct_full_state(aux_state, rep_state)
        from instinctlab.tasks.shadowing.pgmt.tensor_math import yaw_angle

        heights, _ = self.terrain.local(
            state[..., self.representation.layout.state["position"]],
            yaw_angle(state[..., self.representation.layout.state["rotation"]]),
        )
        successor, logits = self.predict_transition(
            state, action, previous_action, heights, sim_ctx, recompute=recompute
        )
        return self.representation.extract_aux_state(successor), self.representation.represent(successor)


class Value(nn.Module):
    def __init__(self, width: int, hidden: tuple[int, ...], *, bf16=False):
        super().__init__()
        self.bf16 = bf16
        self.network = mlp((width, *hidden, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):
        if self.bf16 and features.is_cuda:
            # Quantizing the value head itself can erase small differences in returns.
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                for index in range(len(self.network) - 1):
                    features = self.network[index](features)
            return self.network[-1](features.float()).squeeze(-1)
        return self.network(features).squeeze(-1)


class PolicyNormalizer(EmpiricalNormalization):
    def __init__(self, shape, scan_width, **kwargs):
        super().__init__(shape, **kwargs)
        self.scan_width = scan_width

    def update(self, x):
        with torch.inference_mode(False), torch.no_grad():
            super().update(x)

    def forward(self, x):
        normalized = super().forward(x)
        return torch.cat((normalized[..., : -self.scan_width], x[..., -self.scan_width :]), -1)


def initialize_shared_dynamics(dynamics, seed: int, substeps: int):
    """Keep shared hidden/contact tensors invariant to prediction-head width.

    This optional comparison rule preserves the established PGMT initialization;
    it does not belong to the supervised learner or run at any training update.
    """
    rep = dynamics.representation
    if not dynamics.cfg.match_delta_initialization or rep.cfg.kind != "velocity":
        return
    device = next(dynamics.parameters()).device
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed)
        reference_rep = DeltaRepresentation(
            rep.layout, replace(rep.cfg, kind="delta"), rep.dt, substeps, rep.root_com
        ).to(device)
        reference = PGMTDynamics(
            reference_rep,
            dynamics.terrain,
            dynamics.cfg,
            dynamics.context_width,
            dynamics.contact_indices,
            dynamics.terrain_encoder[0].in_features,
            dynamics.execution,
        ).to(device)
    source = dict(reference.named_parameters())
    with torch.no_grad():
        for name, value in dynamics.named_parameters():
            if name in source and source[name].shape == value.shape:
                value.copy_(source[name])
