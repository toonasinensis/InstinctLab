"""Actor/critic learner adapted from SuperMimic's ActorCriticPolicyLearner.

BPTT traverses the environment, then critic regression uses detached imagined
features and lambda-return targets. Sampling, random permutations and EMA updates
remain outside captured optimizer updates.
"""

import copy
import torch
import torch.distributed as dist
from tensordict import TensorDict

from instinctlab.tasks.shadowing.pgmt.supermimic.distributed import DDP_CAPTURE_WARMUP, distributed_objective
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_learner_utils import (
    CapturedUpdate,
    compile_function,
    graph_state,
)
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.policy_learner import (
    ActorCriticPolicyLearner as SuperMimicPolicyLearner,
)

from ...selection import CLIP_DIRECTIONS
from ...tensor_math import quat_apply_inverse
from ..config import OptimizerCfg
from .learner_utils import _capture_stream_and_pool
from .pgmt_learner_utils import build_optimizers, hidden_matrices, optimize
from .pgmt_survival import SurvivalReplay, survival_rows
from .policy_learner import gae_returns

WINDOW_CLIP_FAMILIES = len(CLIP_DIRECTIONS)
WINDOW_CLIP_EPSILON = 1e-12
# Context-relative thresholds: (family, level) cells and (motion, phase bin) cells.
# Indices beyond the table are clamped into the last row/column.
WINDOW_CLIP_LEVELS = 10
WINDOW_CLIP_MOTIONS = 256
WINDOW_CLIP_PHASES = 1024
WINDOW_CLIP_FRAME_HZ = 50  # replay ``frame`` advances one reference frame per 0.02 s control step
WINDOW_CLIP_STAIRS = CLIP_DIRECTIONS.index("stairs_up")  # also the pooled family ID
WINDOW_CLIP_STAIRS_DOWN = CLIP_DIRECTIONS.index("stairs_down")
WINDOW_CLIP_PHASE_PRIOR = 16.0  # pseudo-count that shrinks rarely seen (motion, phase) cells to b = 0


RETAINED_CACHE_TAG = "pgmt-r6-retained-v1"


def grouped_quantile(values, group, groups, fraction):
    """Linear nanquantile per cell using O(windows + cells) memory.

    Stable grouping preserves the order by value. The extra group absorbs
    NaNs so that neither masking nor empty groups require a host-side count.
    """
    group = group.long().masked_fill(values.isnan(), groups)
    by_value = values.argsort()
    order = by_value[group[by_value].argsort(stable=True)]
    counts = group.new_zeros(groups + 1).scatter_add_(0, group, torch.ones_like(group))[:-1]
    start = counts.cumsum(0) - counts
    rank = (counts - 1).clamp_min(0).to(values.dtype) * fraction
    left = rank.long()
    index = torch.stack((start + left, start + rank.ceil().long())).clamp_max(len(values) - 1)
    low, high = values[order[index]].unbind()
    return torch.lerp(low, high, rank - left).masked_fill(counts == 0, float("nan"))


def configure_retained_backward():
    """Do not reuse an Inductor graph that can donate tensors after its first VJP."""
    from torch._functorch import config as functorch_config
    from torch.compiler import config as compiler_config

    functorch_config.donated_buffer = False
    tag = compiler_config.cache_key_tag
    if not tag.endswith(RETAINED_CACHE_TAG):
        compiler_config.cache_key_tag = f"{tag}-{RETAINED_CACHE_TAG}" if tag else RETAINED_CACHE_TAG


class PGMTActorCriticPolicyLearner(SuperMimicPolicyLearner):
    def __init__(self, policy, value, wm_env, cfg, actor_cfg, critic_cfg, execution, generator, gradient_generator):
        self.policy, self.value, self.wm_env = policy, value, wm_env
        self.cfg, self.actor_cfg, self.critic_cfg = cfg, actor_cfg, critic_cfg
        self.generator, self.gradient_generator = generator, gradient_generator
        self.execution = execution
        self.compact_clip = execution.compact_clip
        self.cache_actor_scan = execution.cache_actor_scan
        self.fused_actor = execution.fused_actor
        # Only the value-gradient objective differentiates the same compiled graph twice.
        if cfg.value_gradient_weight and execution.compile != "none":
            configure_retained_backward()
        # EMA of the per-family median window action-gradient norm (0 = not seen yet -> no clipping).
        device = next(value.parameters()).device
        if execution.shared_critic_buffer:
            # The buffer belongs to neither graph's transient memory pool. The
            # actor fills it in order before the critic starts. The first GEMM
            # would cast the detached features to this same dtype in autocast.
            dtype = torch.bfloat16 if value.bf16 and device.type == "cuda" else torch.float32
            wm_env.critic_buffer = torch.empty(
                (cfg.batch_size, cfg.horizon + 1, value.network[0].in_features), dtype=dtype, device=device
            )
        self.reuse_wm_weights = execution.reuse_wm_weights and device.type == "cuda"
        if execution.fused_frozen_wm and not execution.reuse_wm_weights:
            raise ValueError("The fused frozen WM requires reuse_wm_weights")
        self.window_clip_median = torch.zeros(WINDOW_CLIP_FAMILIES, device=device)
        # Context mode: log threshold = a[family, level] + b[motion, phase] (see PolicyLearnerCfg).
        self.window_clip_level = torch.zeros(WINDOW_CLIP_FAMILIES, WINDOW_CLIP_LEVELS, device=device)
        self.window_clip_level_seen = torch.zeros(WINDOW_CLIP_FAMILIES, WINDOW_CLIP_LEVELS, device=device)
        self.window_clip_phase = torch.zeros(WINDOW_CLIP_MOTIONS, WINDOW_CLIP_PHASES, device=device)
        # log-space floor from the previous update (window_clip_max_fraction); -inf = no floor yet.
        self.window_clip_floor = torch.full((WINDOW_CLIP_FAMILIES, WINDOW_CLIP_LEVELS), float("-inf"), device=device)
        self.window_clip_phase_frames = max(1, round(cfg.window_clip_phase_seconds * WINDOW_CLIP_FRAME_HZ))
        if cfg.window_clip_dynamic:
            shape = (WINDOW_CLIP_LEVELS - 5,)
            if cfg.window_clip_grouping == "direction":
                shape = (2, *shape)
            self.window_clip_p85 = torch.zeros(shape, device=device)
        self._window_clip = None
        super().__init__(policy.network, value, wm_env, cfg, device=str(next(value.parameters()).device))
        self.actor_optimizer, self.value_optimizer = self.actor_optimizers[0], self.critic_optimizers[0]
        self._actor_update = self._captured_update
        actor_stream = None
        if execution.distributed_actor_cuda_graph:
            actor_stream, _ = _capture_stream_and_pool(next(policy.network.parameters()).device)
        if cfg.window_clip == "exact":
            # The exact path reduces actor gradients during its surrogate backward.
            self.recompute_objective = distributed_objective(
                policy.network, self._window_clip_surrogate, capture_stream=actor_stream
            )
        else:
            objective = self.imagine
            if cfg.window_clip_split_survival:
                self.survival_replay = SurvivalReplay(wm_env, device, execution.compile != "none")
                objective = self._sparse_objective
            self.actor_objective = distributed_objective(policy.network, objective, capture_stream=actor_stream)
        critic_stream = None
        if execution.distributed_critic_cuda_graph:
            critic_stream, _ = _capture_stream_and_pool(device)
        self.critic_objective = distributed_objective(value, self._critic_objective, capture_stream=critic_stream)
        self.ema = copy.deepcopy(policy.network).eval().requires_grad_(False)
        self.value_forward = compile_function(value.forward, execution.compile != "none")
        self.objective_forward = compile_function(self.objective, execution.compile != "none")
        self.actor_updates = self.critic_updates = 0
        self.gradient_data = None

        def critic_state():
            return graph_state([value], [self.value_optimizer]) + self._critic_buffers()

        if execution.distributed_critic_cuda_graph:
            self._critic_update = CapturedUpdate(
                self._critic, critic_state, max(execution.capture_warmup, DDP_CAPTURE_WARMUP)
            )
        elif execution.cuda_graph:
            self._critic_update = CapturedUpdate(self._critic, critic_state, execution.capture_warmup)
        else:
            self._critic_update = self._critic

    def _build_optimizers(self, module):
        if module is self.value:
            return [build_optimizers(module, hidden_matrices(module.network), self.critic_cfg)]
        if getattr(module, "split_encoder", False):
            self.encoder_cfg = OptimizerCfg(kind="muon", lr=2e-4)
            enc = module.encoder
            self.encoder_params = list(enc.parameters())
            ids = {id(p) for p in self.encoder_params}
            self.head_params = [p for p in module.parameters() if id(p) not in ids]
            self.encoder_optimizer = build_optimizers(enc, [enc.projection[0].weight], self.encoder_cfg)
            self.aux_grad = [torch.zeros_like(p) for p in self.encoder_params] if module.joint_reconstruction else []
            heads = torch.nn.ParameterList(self.head_params)
            return [
                build_optimizers(heads, hidden_matrices(module.action_head), self.actor_cfg),
                self.encoder_optimizer,
            ]
        return [build_optimizers(module, hidden_matrices(module.action_head), self.actor_cfg)]

    def _build_critic_optimizers(self, module):
        return self._build_optimizers(module)

    def _compile_actor(self, module):
        # PGMT compiles its structured action_from_inputs callable in setup.
        return module

    def _capture(self, fn, state):
        if self.execution.distributed_actor_cuda_graph:
            return CapturedUpdate(fn, state, max(self.execution.capture_warmup, DDP_CAPTURE_WARMUP))
        return CapturedUpdate(fn, state, self.execution.capture_warmup) if self.execution.cuda_graph else fn

    def _value_bound(self):
        return self.cfg.value_upper_bound

    def _graph_state(self):
        return self.graph_state()

    def _summarize(self, totals, count):
        if count == 1 and self.execution.shared_critic_buffer:
            return totals
        return {key: value / count for key, value in totals.items()}

    def _critic_buffers(self):
        return [self.wm_env.critic_buffer] if self.execution.shared_critic_buffer else []

    @property
    def capture_status(self) -> dict[str, bool]:
        return {
            name: isinstance(update, CapturedUpdate) and update.captured
            for name, update in (("actor", self._actor_update), ("critic", self._critic_update))
        }

    def release_distributed_graphs(self):
        # Release recorded collectives before the training entry point destroys NCCL.
        if self.execution.distributed_critic_cuda_graph:
            self._critic_update.reset()
        if self.execution.distributed_actor_cuda_graph:
            self._actor_update.reset()

    def graph_state(self):
        env = self.wm_env
        return (
            graph_state(
                [self.policy.network, self.policy.normalizer, self.value, env.dynamics, env.dynamics.terrain],
                self.actor_optimizers,
            )
            + getattr(self, "aux_grad", [])
            + [env.xi, env.foot_rewards.scale]
            + self._window_clip_tables()
            + self._critic_buffers()
        )

    def _window_clip_tables(self):
        if self.cfg.window_clip == "none":
            return []
        tables = [
            self.window_clip_median,
            self.window_clip_level,
            self.window_clip_level_seen,
            self.window_clip_phase,
            self.window_clip_floor,
        ]
        if self.cfg.window_clip_dynamic:
            tables.append(self.window_clip_p85)
        return tables

    cache_actor_scan = False
    fused_actor = False
    reuse_wm_weights = False
    _dense_scans = False

    def _prepare_scan_rows(self, inputs):
        rows, overflow = self.wm_env.actor_scan.refresh_rows(inputs["scan", "start"])
        if dist.is_initialized():
            dist.all_reduce(overflow, op=dist.ReduceOp.MAX)
        dense = bool(overflow)
        if not dense:
            inputs["refresh_rows"] = rows
        if dense == self._dense_scans:
            return
        # A resumed replay initially has only a few eligible window ages.
        # Retry packing during warmup, resetting static inputs on *both*
        # transitions. All ranks must capture the same layout in the same order.
        self._dense_scans = dense
        if dense and isinstance(self._actor_update, CapturedUpdate) and self._actor_update.captured:
            # A late skew switches permanently to avoid repeated recapture.
            self.cache_actor_scan = False
        for update in (self._actor_update, self._critic_update):
            if isinstance(update, CapturedUpdate):
                update.reset()
        mode = "dense" if dense else "packed"
        print(f"[PGMT] Switched actor scan refresh to {mode}", flush=True)

    def update(self, inputs, *, train_actor=True):
        if train_actor and self.cache_actor_scan:
            self._prepare_scan_rows(inputs)
        self.policy.network.train()
        self.policy.normalizer.eval()
        self.wm_env.dynamics.eval().requires_grad_(False)
        self.value.requires_grad_(False)
        # Clear old supervised gradients so frozen-model checks have meaning.
        for parameter in self.wm_env.dynamics.parameters():
            parameter.grad = None
        try:
            if train_actor:
                if getattr(self.wm_env, "graph_overflow", False):
                    self.actor.train()
                    self.wm_env.representation.eval().requires_grad_(False)
                    result = self._update_from(inputs.unsqueeze(0))
                else:
                    result = super().update(inputs.unsqueeze(0))
                self.actor_updates += 1
            else:
                with torch.no_grad():
                    result = self.imagine(inputs)
                result["grad_norm"] = result["loss"].new_zeros(())
            if any(parameter.grad is not None for parameter in self.wm_env.dynamics.parameters()):
                raise AssertionError("Actor update wrote world-model parameter gradients")
        finally:
            if self.reuse_wm_weights:
                self.wm_env.dynamics.rollout_weights = None
            self.wm_env.dynamics.requires_grad_(True)
            self.value.requires_grad_(True)
        if hasattr(self.wm_env, "release_rollout"):
            self.wm_env.release_rollout()
        # Excluding the terminal column leaves a gap between batches. Copy
        # directly into the captured critic's contiguous inputs before flattening.
        features, targets = result["features"], result["targets"].flatten()
        orders = torch.stack(
            [
                torch.randperm(len(targets), device=targets.device, generator=self.generator)
                for _ in range(self.cfg.critic_epochs)
            ]
        )
        critic_input = TensorDict(dict(targets=targets, orders=orders), batch_size=[])
        if not self.execution.shared_critic_buffer:
            critic_input["features"] = features
        # Actor and critic graphs may reuse the same pool. Preserve the actor's
        # small diagnostics before replaying the critic, never the full rollout.
        if train_actor and self.capture_status["actor"]:
            result = {k: v.detach().clone() for k, v in result.items() if k not in ("features", "targets", "valid")}
        use_graph = train_actor and not getattr(self.wm_env, "graph_overflow", False)
        critic = (self._critic_update if use_graph else self._critic)(critic_input)
        self.critic_updates += self.cfg.critic_epochs * self.cfg.critic_minibatches
        if train_actor:
            self.update_ema()
        return dict(
            actor_loss=result["loss"].detach(),
            critic_loss=critic["loss"],
            actor_grad_norm=result["grad_norm"],
            critic_grad_norm=critic["grad_norm"],
            imagination_survival=result["survival"],
            reward_means=result["reward_means"],
            **{key: value for key, value in critic.items() if key.startswith("ValueGradient/")},
            **{
                key: value
                for key, value in result.items()
                if key in ("velocity_loss", "start_gradient") or key.startswith(("Encoder/", "WindowClip/"))
            },
        )

    def imagine(self, inputs):
        """The learner owns actor execution, value bootstrap and return targets."""
        clip = self.cfg.window_clip != "none" and torch.is_grad_enabled()
        if self.reuse_wm_weights:
            self.wm_env.dynamics.prepare_rollout_weights()
        observation = self.wm_env.reset(inputs)
        initial_obs = observation["actor"]
        if clip:
            data = inputs["data"]
            key = "clip_direction" if self.cfg.window_clip_grouping == "direction" else "family"
            family = data[key][:, 0].long().clamp(0, WINDOW_CLIP_FAMILIES - 1)
            level = data["level"][:, 0].long().clamp(0, WINDOW_CLIP_LEVELS - 1)
            motion = data["motion"][:, 0].long().clamp(0, WINDOW_CLIP_MOTIONS - 1)
            phase = (data["frame"][:, 0].long() // self.window_clip_phase_frames).clamp(0, WINDOW_CLIP_PHASES - 1)
            threshold = self._window_clip_threshold(family, level, motion, phase)
            self._window_clip = dict(
                family=family,
                level=level,
                motion=motion,
                phase=phase,
                threshold=threshold,
                energy=torch.zeros_like(threshold),
                actions=[],
                actor_inputs=[],
            )
            if self.cfg.window_clip_dynamic:
                # One-pass BPTT only has the previous global batch's distribution.
                raised = self._raise_stair_threshold(threshold, family, level, self.window_clip_p85 * 1.07)
                self._window_clip.update(raised=raised > threshold, threshold=raised)
            if self.cfg.window_clip_keep_failures:
                # Match the offline keepfail rule on the recorded policy horizon.
                failure = inputs["data", "failure"][:, : self.cfg.horizon].flatten(1).any(dim=1)
                self._window_clip["protected_failures"] = failure
                self._window_clip["threshold"] = threshold.masked_fill(failure, float("inf"))
        cached = "refresh_rows" in inputs
        if cached:
            encoded = self.policy.encode_scan(self.wm_env.held_scan)
        for step in range(self.cfg.horizon):
            if cached:
                if step:
                    encoded = self.wm_env.actor_scan.refresh_features(
                        inputs["scan"],
                        self.wm_env.state,
                        step,
                        inputs["refresh_rows"],
                        encoded,
                        self.policy.encode_scan,
                    )
                action = self.policy(observation["actor"], encoded)
            else:
                action = self.policy(observation["actor"])
            if clip and self.cfg.window_clip == "suffix":
                action.register_hook(
                    self._suffix_hook(
                        self._window_clip["threshold"], self._window_clip["energy"], self.cfg.window_clip_soft
                    )
                )
            elif clip:
                self._window_clip["actor_inputs"].append(observation["actor"])
                self._window_clip["actions"].append(action)
            if self.fused_actor:
                observation = self.wm_env.step_actor(action)
            else:
                observation, _, _, _ = self.wm_env.step(action)
        trajectory = self.wm_env.evaluate_trajectory()
        features = trajectory.pop("features")
        terminal_value = self.value_forward(trajectory.pop("terminal_features", features[:, -1]))
        if self.cfg.value_upper_bound is not None:
            terminal_value = terminal_value.clamp(max=self.cfg.value_upper_bound)
        scale = self.cfg.terminal_value_gradient
        if scale != 1.0:
            # Same objective value, scaled actor gradient through V(s_H) (its state gradient is unreliable).
            terminal_value = scale * terminal_value + (1.0 - scale) * terminal_value.detach()
        with torch.no_grad():
            values = self.value_forward(features.detach())
        importance = inputs.get("importance", None)
        if clip and (self.cfg.window_clip_dynamic or self.cfg.window_clip_split_survival):
            risk = 1 - trajectory["survival"].detach().prod(1)
            self._window_clip["midrisk"] = (risk >= 0.1) & (risk <= 0.9)
            if self.cfg.window_clip_split_survival:
                rows = survival_rows(risk)
                survival = trajectory["survival"]
                selected = survival.detach()[rows]
                self._window_clip.update(
                    rows=rows,
                    survival=selected,
                    rewards=trajectory["rewards"].detach()[rows],
                    terminal=terminal_value.detach()[rows],
                )
                if importance is not None:
                    self._window_clip["rewards"] *= importance[rows, None]
                    self._window_clip["terminal"] *= importance[rows]
                # Keep the forward return intact. Only these survival derivatives move to replay.
                trajectory["survival"] = survival.index_copy(0, rows, selected)
        loss, targets = self.objective_forward(
            trajectory["rewards"], trajectory["survival"], terminal_value, values, importance
        )
        # This auxiliary loss belongs to the primary path only, never to survival replay.
        diagnostics = {}
        if hasattr(self.policy.network, "estimate_velocity"):
            state = inputs["data", "state"][:, 0]
            target = quat_apply_inverse(state[:, 3:7], state[:, 7:10]).detach()
            prediction = self.policy.network.estimate_velocity(self.policy.normalizer(initial_obs))
            velocity_loss = (prediction - target).square().mean()
            if importance is not None:
                velocity_loss = ((prediction - target).square().mean(-1) * importance).mean()
            diagnostics["velocity_loss"] = velocity_loss.detach()
            loss = loss + velocity_loss
            if clip and self.cfg.window_clip == "exact":
                self._window_clip["velocity_target"] = target
        return dict(
            loss=loss,
            **diagnostics,
            features=features[:, :-1].detach(),
            targets=targets,
            survival=trajectory["survival"].prod(1).detach().mean(),
            valid=trajectory["valid"],
            reward_means=trajectory["reward_means"].detach(),
        )

    def _sparse_objective(self, inputs):
        """Overlap the selected survival path with BPTT and reduce the sum once in DDP."""
        result = self.imagine(inputs)
        clip = self._window_clip
        params = list(self.policy.network.parameters())
        aux = self.survival_replay.stream
        if aux is not None:
            main = torch.cuda.current_stream(aux.device)
            aux.wait_stream(main)
        primary = torch.autograd.grad(result["loss"], params)
        with torch.cuda.stream(aux):
            survival, energy, drift = self.survival_replay(self, inputs, clip)
            extra = torch.autograd.grad(survival, params)
        if aux is not None:
            main.wait_stream(aux)
        clip["survival_energy"] = energy
        rows = clip["rows"]
        clip["other_energy"] = clip["energy"][rows]
        clip["energy"].index_add_(0, rows, energy)
        result["WindowClip/replay_survival_max_error"] = drift
        # DDP sees one backward on the sum. Each underlying graph was consumed only once.
        surrogate = sum(((p - p.detach()) * (g + h)).sum() for p, g, h in zip(params, primary, extra, strict=True))
        result["loss"] = result["loss"].detach() + surrogate
        return result

    def _discount_products(self, survival):
        discount = self.cfg.gamma * survival
        # CUDA cumprod backward reads a scalar on the host. A parallel prefix
        # product stays on the device and preserves gradients when survival is zero.
        stride = 1
        while stride < discount.shape[1]:
            discount = torch.cat((discount[:, :stride], discount[:, stride:] * discount[:, :-stride]), dim=1)
            stride *= 2
        before = torch.cat((discount.new_ones(len(discount), 1), discount[:, :-1]), 1)
        return before, discount[:, -1]

    def objective(self, rewards, survival, terminal_value, values, importance=None):
        before, end = self._discount_products(survival)
        objective = (before * rewards).sum(1) + end * terminal_value
        with torch.no_grad():
            targets = gae_returns(
                values[:, :-1].T,
                values[:, -1],
                rewards.detach().T,
                1 - survival.detach().T,
                self.cfg.gamma,
                self.cfg.lam,
            ).T
        if self.cfg.value_upper_bound is not None:
            targets = targets.clamp(max=self.cfg.value_upper_bound)
        if importance is not None:
            objective = objective * importance
        return -objective.mean(), targets

    def _split_step(self, loss):
        # Policy backward includes both actor and encoder DDP reductions. Auxiliary
        # gradients were already globally normalized at the same encoder weights.
        self.actor_optimizer.zero_grad()
        self.encoder_optimizer.zero_grad()
        loss.backward()
        grads = [p.grad for p in self.encoder_params]
        policy_norm = torch.stack([g.square().sum() for g in grads]).sum().sqrt()
        if self.aux_grad:
            torch._foreach_add_(grads, self.aux_grad)
        actor_norm = torch.nn.utils.clip_grad_norm_(self.head_params, self.actor_cfg.max_grad_norm)
        if self.actor_cfg.clip_grad_value > 0:
            torch.nn.utils.clip_grad_value_(self.head_params, self.actor_cfg.clip_grad_value)
        enc_norm = torch.nn.utils.clip_grad_norm_(self.encoder_params, self.encoder_cfg.max_grad_norm)
        torch._assert_async(torch.isfinite(actor_norm + enc_norm), "Nonfinite split gradient")
        self.actor_optimizer.step()
        self.encoder_optimizer.step()
        return actor_norm.detach(), policy_norm.detach()

    def _train_batch(self, inputs):
        if "observation_noise" in inputs and "contexts" not in inputs:
            # Construct the reference windows on the capture stream. Only starts
            # and noise need persistent inputs, not a second full H x B window.
            inputs = inputs.clone(recurse=False)
            inputs["contexts"] = self.wm_env.rollout_contexts(inputs["data"])
        if self.cfg.value_gradient_weight:
            inputs = inputs.clone()
            initial = inputs["data", "state"][:, 0].detach().requires_grad_()
            inputs["data", "state"] = torch.cat((initial[:, None], inputs["data", "state"][:, 1:]), 1)
        exact = self.cfg.window_clip == "exact"
        # The exact mode reduces gradients across ranks in its surrogate backward, not here.
        result = self.imagine(inputs) if exact else self.actor_objective(inputs)
        torch._assert_async(result["valid"].all(), "Imagined rollout left valid reference/terrain domain")
        if self.cfg.value_gradient_weight:
            target = torch.autograd.grad(-len(initial) * result["loss"], initial, retain_graph=True)[0]
            self.gradient_data = dict(
                state=initial.detach(),
                target=target.detach(),
                history=inputs["data", "history"][:, 0].detach(),
                support=inputs["data", "support"][:, 0].detach(),
                context=inputs["contexts"][0].to_dict(),
                noise=inputs["observation_noise"][0].to_dict(),
                ids=inputs["data", "env_id"],
                scale=(inputs["data", "next_state"][:, 0] - initial.detach())
                .std(0)
                .clamp_min(self.cfg.gradient_scale_floor),
            )
        loss = result["loss"]
        if exact:
            clip = self._window_clip
            gradient = torch.stack(torch.autograd.grad(loss, clip["actions"]), 1).float()  # (B, H, A) of d loss / d a_t
            norm = gradient.flatten(1).norm(dim=1)
            weight = self._window_weight(norm, clip["threshold"], self.cfg.window_clip_soft)
            weighted = (weight[:, None, None] * gradient).transpose(0, 1)  # (H, B, A)
            loss = self.recompute_objective(torch.stack(clip["actor_inputs"]), weighted.detach())
        if hasattr(self, "encoder_optimizer"):
            result["grad_norm"], result["Encoder/policy_gradient_norm"] = self._split_step(loss)
        else:
            result["grad_norm"] = optimize(
                self.actor_optimizer, loss, list(self.policy.network.parameters()), self.actor_cfg
            )
        if self.cfg.window_clip != "none":
            clip, self._window_clip = self._window_clip, None
            if not exact:
                norm = clip["energy"].sqrt()
                weight = self._window_weight(norm, clip["threshold"], self.cfg.window_clip_soft)
            if "importance" in inputs.keys():
                result["start_gradient"] = norm.detach()
            result.update(
                self._update_window_clip(
                    norm,
                    weight,
                    clip["family"],
                    level=clip["level"],
                    motion=clip["motion"],
                    phase=clip["phase"],
                    threshold=clip["threshold"],
                    diagnostics=clip if "midrisk" in clip else None,
                )
            )
            if self.cfg.window_clip_keep_failures:
                result["WindowClip/protected_failure_fraction"] = clip["protected_failures"].float().mean()
        encoder = getattr(self.policy.network, "encoder", None)
        if encoder is not None:
            gradients = [p.grad.square().sum() for p in encoder.parameters() if p.grad is not None]
            result["Encoder/encoder_gradient_norm"] = (
                torch.stack(gradients).sum().sqrt().detach() if gradients else result["loss"].new_zeros(())
            )
        result["loss"] = result["loss"].detach()
        return result

    def _critic(self, inputs):
        orders = [order.tensor_split(self.cfg.critic_minibatches) for order in inputs["orders"].unbind(0)]
        features = self.wm_env.critic_buffer if self.execution.shared_critic_buffer else inputs["features"]
        result = self._regress_critic(features.flatten(0, 1), inputs["targets"], orders)
        self.gradient_data = None
        return result

    def _critic_loss(self, features, targets, ids, epoch):
        return self.critic_objective(features, targets, ids, epoch)

    def _critic_objective(self, features, targets, ids, epoch):
        # Skip the bootstrap row in each sequence without copying a full
        # [batch, horizon, features] tensor or changing the target order.
        positions = ids + ids // self.cfg.horizon if self.execution.shared_critic_buffer else ids
        loss = (self.value_forward(features[positions]) - targets[ids]).square().mean()
        stats = dict(value_loss=loss.detach())
        if self.gradient_data is not None and epoch == 0:
            count = min(self.cfg.gradient_batch_size, len(self.gradient_data["state"]))
            indices = torch.randperm(
                len(self.gradient_data["state"]), device=ids.device, generator=self.gradient_generator
            )[:count]
            surrogate, error, cosine = self.gradient_loss(indices)
            loss = loss + self.cfg.value_gradient_weight * surrogate
            stats.update({"ValueGradient/relative_error": error, "ValueGradient/cosine": cosine})
        return loss, stats

    def _critic_optimize(self, loss):
        return optimize(self.value_optimizer, loss, list(self.value.parameters()), self.critic_cfg)

    def _critic_summary(self, statistics):
        result = dict(
            loss=torch.stack([s["value_loss"] for s in statistics]).mean(),
            grad_norm=torch.stack([s["grad_norm"] for s in statistics]).amax(),
        )
        for key in ("ValueGradient/relative_error", "ValueGradient/cosine"):
            values = [s[key] for s in statistics if key in s]
            if values:
                result[key] = torch.stack(values).mean()
        return result

    def gradient_loss(self, indices):
        data = self.gradient_data
        assert data is not None
        state = data["state"][indices].detach().requires_grad_()
        context = {key: value[indices] for key, value in data["context"].items()}
        noise = {key: value[indices] for key, value in data["noise"].items()}

        def features(value):
            return self.wm_env.features(
                value, data["history"][indices], data["support"][indices], context, data["ids"][indices], noise
            )[0]

        x = features(state)
        leaf = x.detach().requires_grad_()
        u = torch.autograd.grad(self.value(leaf).sum(), leaf, create_graph=True)[0]
        prediction = torch.autograd.grad(x, state, grad_outputs=u.detach())[0].detach().requires_grad_()
        scale = data["scale"]
        rotation_slice = self.wm_env.dynamics.representation.layout.state["rotation"]

        def tangent(value):
            rotation = state[:, rotation_slice].detach()
            angular = value[:, rotation_slice] - (value[:, rotation_slice] * rotation).sum(-1, keepdim=True) * rotation
            return torch.cat((value[:, : rotation_slice.start], angular, value[:, rotation_slice.stop :]), -1)

        predicted, target = tangent(prediction) * scale, tangent(data["target"][indices]) * scale
        error = (predicted - target).square().sum() / target.square().sum().clamp_min(self.cfg.denominator_epsilon)
        direction = tangent(torch.autograd.grad(error, prediction)[0])
        with torch.no_grad():
            epsilon = self.cfg.gradient_epsilon / (direction / scale).norm(dim=-1).clamp_min(
                self.cfg.denominator_epsilon
            )

            def shifted(sign):
                value = state + sign * epsilon[:, None] * direction
                rotation = torch.nn.functional.normalize(value[:, rotation_slice], dim=-1)
                return torch.cat((value[:, : rotation_slice.start], rotation, value[:, rotation_slice.stop :]), -1)

            jacobian = (features(shifted(1)) - features(shifted(-1))) / (2 * epsilon[:, None])
            cosine = torch.nn.functional.cosine_similarity(predicted, target, dim=-1).mean()
        return (u * jacobian).sum(), error.detach(), cosine

    @staticmethod
    def _window_weight(norm, threshold, soft):
        """Per-window weight: min(1, thr/|g|), or 1/sqrt(1 + (|g|/thr)^2) when soft; thr = inf gives 1."""
        if soft:
            return torch.rsqrt(1 + (norm / threshold).square())
        return (threshold / norm.clamp_min(WINDOW_CLIP_EPSILON)).clamp(max=1.0)

    @staticmethod
    def _suffix_hook(threshold, energy, soft=False):
        """Backward visits t = H-1 .. 0, so ``energy`` holds |g_{i,t:H}|^2 when step t's hook runs."""

        def hook(gradient):
            energy.add_(gradient.detach().float().square().sum(-1))
            if soft:
                scale = torch.rsqrt(1 + energy / threshold.square())
            else:
                scale = (threshold / energy.sqrt().clamp_min(WINDOW_CLIP_EPSILON)).clamp(max=1.0)
            return gradient * scale.to(gradient.dtype)[:, None]

        return hook

    def _window_clip_threshold(self, family, level, motion, phase):
        mult = self.cfg.window_clip_mult
        floor = self.window_clip_floor[family, level].exp()  # 0 when no floor is set (or the cap is off)
        if self.cfg.window_clip_threshold == "context":
            seen = self.window_clip_level_seen[family, level] > 0
            base = torch.maximum(mult * self.window_clip_level[family, level].exp(), floor)
            threshold = base * self.window_clip_phase[motion, phase].exp()
            return torch.where(seen, threshold, torch.full_like(threshold, float("inf")))
        median = self.window_clip_median[family]
        return torch.where(median > 0, torch.maximum(mult * median, floor), torch.full_like(median, float("inf")))

    @staticmethod
    def _stair_p85(sizes, cells, direction=None):
        """Use the same level's pooled estimate when a direction has fewer than 96 global windows."""
        ids = torch.arange(5, WINDOW_CLIP_LEVELS, device=sizes.device)[:, None]
        matches = cells[None] == ids
        if direction is not None:
            matches = torch.stack(
                (matches, matches & (direction == WINDOW_CLIP_STAIRS), matches & (direction == WINDOW_CLIP_STAIRS_DOWN))
            )
        p85 = torch.where(matches, sizes, float("nan")).nanquantile(0.85, dim=-1)
        enough = matches.sum(-1) >= 96
        if direction is None:
            return torch.where(enough, p85, 0.0)
        pooled = torch.where(enough[0], p85[0], 0.0)
        return torch.where(enough[1:], p85[1:], pooled)

    @staticmethod
    def _raise_stair_threshold(threshold, family, level, p85):
        stairs = family == WINDOW_CLIP_STAIRS
        index = (level - 5).clamp_min(0)
        if p85.ndim == 2:
            down = family == WINDOW_CLIP_STAIRS_DOWN
            stairs = stairs | down
            estimate = p85[down.long(), index]
        else:
            estimate = p85[index]
        floor = torch.where(stairs & (level >= 5), estimate, 0.0)
        return torch.maximum(threshold, torch.minimum(floor, 2 * threshold))

    def _window_clip_surrogate(self, actor_inputs, weighted_gradient):
        # d/dtheta sum_t <mu_theta(o_t), w_i g_{i,t}> = sum_i w_i dLoss_i/dtheta, with o_t held fixed.
        # One actor call per step keeps the rollout's batch shape (compiled kernels, conv workspace).
        loss = sum(
            (self.policy(observation.detach()) * gradient).sum()
            for observation, gradient in zip(actor_inputs.unbind(0), weighted_gradient.unbind(0))
        )

        if "velocity_target" in self._window_clip:
            velocity = self.policy.network.estimate_velocity(self.policy.normalizer(actor_inputs[0].detach()))
            loss = loss + (velocity - self._window_clip["velocity_target"]).square().mean()
        return loss

    @staticmethod
    def _gather_windows(*values):
        """Concatenate per-window tensors over DDP ranks (fixed shapes, CUDA-graph capturable with NCCL), so every
        rank updates its threshold tables from the same global batch and the tables stay identical."""
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return values
        local = torch.stack([value.float() for value in values])
        world = dist.get_world_size()
        if dist.get_backend() == "nccl":
            gathered = local.new_empty((world,) + local.shape)
            dist.all_gather_into_tensor(gathered, local)
        else:
            parts = [torch.empty_like(local) for _ in range(world)]
            dist.all_gather(parts, local)
            gathered = torch.stack(parts)
        merged = gathered.transpose(0, 1).flatten(1)
        return tuple(row if value.is_floating_point() else row.long() for row, value in zip(merged, values))

    @torch.no_grad()
    def _update_window_clip(
        self, norm, weight, family, level=None, motion=None, phase=None, threshold=None, diagnostics=None
    ):
        fields = dict(
            norm=norm, weight=weight, family=family, level=level, motion=motion, phase=phase, threshold=threshold
        )
        if diagnostics is not None:
            fields["midrisk"] = diagnostics["midrisk"]
            if self.cfg.window_clip_dynamic:
                fields["raised"] = diagnostics["raised"].float()
            if self.cfg.window_clip_split_survival:
                rows = diagnostics["rows"]
                # Unselected windows use joint clipping for both components.
                fields["selected"] = torch.zeros_like(norm).index_fill_(0, rows, 1)
                fields["survival"] = norm.index_copy(0, rows, diagnostics["survival_energy"].sqrt())
                fields["other"] = norm.index_copy(0, rows, diagnostics["other_energy"].sqrt())
        fields = {k: v for k, v in fields.items() if v is not None}
        batch = dict(zip(fields, self._gather_windows(*fields.values()), strict=True))
        norm, weight, family = batch["norm"], batch["weight"], batch["family"]
        level, motion, phase, threshold = (batch.get(k) for k in ("level", "motion", "phase", "threshold"))
        decay = self.cfg.window_clip_decay
        ids = torch.arange(WINDOW_CLIP_FAMILIES, device=norm.device)[:, None]
        median = torch.where(family[None] == ids, norm[None], torch.full_like(norm[None], float("nan"))).nanquantile(
            0.5, dim=1
        )
        previous = self.window_clip_median
        blended = torch.where(previous > 0, decay * previous + (1 - decay) * median, median)
        previous.copy_(torch.where(median.isnan(), previous, blended))
        if self.cfg.window_clip_threshold == "context":
            self._update_context_tables(norm, family, level, motion, phase)
        if self.cfg.window_clip_max_fraction > 0:
            self._update_window_clip_floor(norm, family, level, motion, phase)
        energy = norm.square()
        clipped = (weight < 1) if threshold is None else (norm > threshold)
        stats = {
            "WindowClip/clipped_fraction": clipped.float().mean(),
            "WindowClip/removed_energy": 1 - (weight.square() * energy).sum() / energy.sum().clamp_min(
                WINDOW_CLIP_EPSILON
            ),
        }
        directional = self.cfg.window_clip_grouping == "direction"
        names = CLIP_DIRECTIONS if directional else [f"family{i}" for i in range(5)]
        for index, name in enumerate(names):
            stats[f"WindowClip/median_{name}"] = previous[index].clone()
        if level is not None:
            stairs = family == WINDOW_CLIP_STAIRS
            if directional:
                stairs = stairs | (family == WINDOW_CLIP_STAIRS_DOWN)
            for name, mask in (("stairs_L0_4", stairs & (level < 5)), ("stairs_L5_9", stairs & (level >= 5))):
                stats[f"WindowClip/clipped_fraction_{name}"] = (
                    clipped & mask
                ).float().sum() / mask.float().sum().clamp_min(1)
        if diagnostics is not None:
            hard = stairs & (level >= 5)
            midrisk = hard & batch["midrisk"].bool()
            if self.cfg.window_clip_dynamic:
                cells = torch.where(stairs, level, -1)
                self.window_clip_p85.copy_(self._stair_p85(norm, cells, family if directional else None))
                raised = batch["raised"]
                stats["WindowClip/raised_fraction"] = raised.mean()
                stats["WindowClip/raised_fraction_stairs_L5_9"] = raised.sum() / hard.sum().clamp_min(1)
            if self.cfg.window_clip_split_survival:
                clipped, other = batch["survival"] > threshold, batch["other"] > threshold
                stats["WindowClip/split_fraction"] = batch["selected"].mean()
                stats["WindowClip/survival_clipped_fraction"] = clipped.float().mean()
                stats["WindowClip/other_clipped_fraction"] = other.float().mean()
                stats["WindowClip/midrisk_other_clipped_stairs"] = (midrisk & other).sum() / midrisk.sum().clamp_min(1)
            stats["WindowClip/midrisk_count_stairs"] = midrisk.float().sum()
            stats["WindowClip/midrisk_clipped_stairs"] = (midrisk & clipped).sum() / midrisk.sum().clamp_min(1)
        return stats

    compact_clip = False

    def _cell_quantile(self, values, cell, groups, q):
        if self.compact_clip:
            return grouped_quantile(values, cell, groups, q)
        ids = torch.arange(groups, device=values.device)[:, None]
        return torch.where(cell[None] == ids, values[None], float("nan")).nanquantile(q, dim=1)

    def _update_window_clip_floor(self, norm, family, level, motion, phase):
        """floor = log of the (1 - max_fraction) quantile of this update's norms, per family (family mode, shared by
        all levels) or per (family, level) after removing the phase residual (context mode); kept where absent."""
        q = 1 - self.cfg.window_clip_max_fraction
        log_norm = norm.clamp_min(WINDOW_CLIP_EPSILON).log()
        floor = self.window_clip_floor
        if self.cfg.window_clip_threshold == "context":
            cell = family * WINDOW_CLIP_LEVELS + level
            values = log_norm - self.window_clip_phase[motion, phase]
            quantile = self._cell_quantile(values, cell, floor.numel(), q)
            floor.view(-1).copy_(torch.where(quantile.isnan(), floor.view(-1), quantile))
        else:
            ids = torch.arange(WINDOW_CLIP_FAMILIES, device=norm.device)[:, None]
            quantile = torch.where(
                family[None] == ids, log_norm[None], torch.full_like(log_norm[None], float("nan"))
            ).nanquantile(q, dim=1)
            floor.copy_(torch.where(quantile.isnan()[:, None], floor, quantile[:, None].expand_as(floor)))

    def _update_context_tables(self, norm, family, level, motion, phase):
        """Fixed-shape (CUDA-graph safe) update of log|g| ~ a[family, level] + b[motion, phase].

        a: EMA (decay per update) of the per-cell median of log|g| (the family threshold split by level).
        b: running median of the residual log|g| - a: each update moves b by
        window_clip_phase_rate * n / (n + WINDOW_CLIP_PHASE_PRIOR) * (2 * fraction above b - 1) for a cell
        with n windows in the batch, so rare phases stay near 0 and tiny gradients of windows that end early
        cannot drag b down the way a mean of logs would.  a does not see b, so the split cannot drift.
        """
        decay = self.cfg.window_clip_decay
        log_norm = norm.clamp_min(WINDOW_CLIP_EPSILON).log()
        level_cell = family * WINDOW_CLIP_LEVELS + level
        phase_cell = motion * WINDOW_CLIP_PHASES + phase
        a, seen, b = (
            self.window_clip_level.view(-1),
            self.window_clip_level_seen.view(-1),
            self.window_clip_phase.view(-1),
        )
        median = self._cell_quantile(log_norm, level_cell, a.numel(), 0.5)
        present = ~median.isnan()
        blended = torch.where(seen > 0, decay * a + (1 - decay) * median, median)
        a.copy_(torch.where(present, blended, a))
        seen.copy_(torch.where(present, torch.ones_like(seen), seen))
        if self.cfg.window_clip_phase_rate == 0:
            return
        above = (log_norm - a[level_cell] > b[phase_cell]).float()
        signs = torch.zeros_like(b).index_add_(0, phase_cell, 2 * above - 1)
        count = torch.zeros_like(b).index_add_(0, phase_cell, torch.ones_like(above))
        b.add_(self.cfg.window_clip_phase_rate * signs / (count + WINDOW_CLIP_PHASE_PRIOR))

    @torch.no_grad()
    def update_ema(self):
        if hasattr(self, "encoder_optimizer"):
            # Match E0's separate encoder decay. Never apply the actor EMA a second time.
            head = [p for n, p in self.ema.named_parameters() if not n.startswith("encoder.")]
            torch._foreach_lerp_(head, self.head_params, 1 - self.cfg.ema_decay)
            decay = min(0.99, self.actor_updates / (self.actor_updates + 9))
            torch._foreach_lerp_(list(self.ema.encoder.parameters()), self.encoder_params, 1 - decay)
        else:
            torch._foreach_lerp_(
                list(self.ema.parameters()), list(self.policy.network.parameters()), 1 - self.cfg.ema_decay
            )
        for averaged, current in zip(self.ema.buffers(), self.policy.network.buffers(), strict=True):
            averaged.copy_(current)

    def state_dict(self):
        state = dict(
            actor=self.policy.network.state_dict(),
            value=self.value.state_dict(),
            ema=self.ema.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(),
            **(
                {"encoder_optimizer": self.encoder_optimizer.state_dict()} if hasattr(self, "encoder_optimizer") else {}
            ),
            value_optimizer=self.value_optimizer.state_dict(),
            actor_updates=self.actor_updates,
            critic_updates=self.critic_updates,
        )
        if self.cfg.window_clip != "none":
            state["window_clip_median"] = self.window_clip_median.clone()
            state["window_clip_level"] = self.window_clip_level.clone()
            state["window_clip_level_seen"] = self.window_clip_level_seen.clone()
            state["window_clip_phase"] = self.window_clip_phase.clone()
            state["window_clip_floor"] = self.window_clip_floor.clone()
            if self.cfg.window_clip_dynamic:
                state["window_clip_p85"] = self.window_clip_p85.clone()
        return state

    def load_state_dict(self, state):
        if isinstance(self._actor_update, CapturedUpdate):
            self._actor_update.reset()
        if isinstance(self._critic_update, CapturedUpdate):
            self._critic_update.reset()

        self.policy.network.load_state_dict(state["actor"])
        self.value.load_state_dict(state["value"])
        self.ema.load_state_dict(state["ema"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        if hasattr(self, "encoder_optimizer"):
            self.encoder_optimizer.load_state_dict(state["encoder_optimizer"])
        self.value_optimizer.load_state_dict(state["value_optimizer"])
        self.actor_updates, self.critic_updates = state["actor_updates"], state["critic_updates"]
        names = (
            "window_clip_median",
            "window_clip_level",
            "window_clip_level_seen",
            "window_clip_phase",
            "window_clip_floor",
        )
        for name in names:
            if name in state:
                getattr(self, name).copy_(state[name])
        if self.cfg.window_clip_dynamic:
            self.window_clip_p85.copy_(state["window_clip_p85"])
