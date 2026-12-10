"""SSR v3 runner: reuse the ssr_walkrun online predictor pipeline with GuidanceV3."""

import torch

from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField
from instinctlab.tasks.shadowing.pgmt.ssr_walkrun.runner import SSRRunner
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_policy_learner import PGMTActorCriticPolicyLearner
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_sim_context import ordinary

from .guidance import GuidanceV3


class SSRPolicyLearnerV3(PGMTActorCriticPolicyLearner):
    """Critic update is always CUDA-Graph captured (it never touches SSR). The actor update is
    captured unless ``capture_actor`` is False; ``SSRRunnerV3`` sets it from the runner config
    (``ssr_actor_cuda_graph``), which is execution-only and validated by ``parity.py``."""

    capture_actor = True

    def _capture(self, fn, state):
        if not self.capture_actor and getattr(fn, "__func__", None) is type(self)._update_from:
            return fn
        return super()._capture(fn, state)


class SSRRunnerV3(SSRRunner):
    expected_motions = None  # Full walk_run_plain manifest; checked by the manifest itself.
    supports_distributed = True
    policy_learner_type = SSRPolicyLearnerV3

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        # Weight 0 never builds the imagined SSR graph, so the actor capture is always safe there.
        capture = bool(train_cfg.get("ssr_actor_cuda_graph", True)) or train_cfg["ssr"]["weight"] == 0
        self.policy_learner_type = type(
            "SSRPolicyLearnerV3Configured", (SSRPolicyLearnerV3,), {"capture_actor": capture}
        )
        super().__init__(env, train_cfg, log_dir, device)

    def _init_policy(self):
        super()._init_policy()
        cfg = self.train_cfg["ssr"]
        support = HeightField.from_context(self.command.terrain, cfg["support_resolution"]).to(self.device)
        self.guidance = GuidanceV3(
            self.rewards,
            self.analytic_foot.grid,
            cfg,
            self.train_cfg["seed"] + 17017,
            support,
            compile_support_lookup=self.options.execution.compile != "none",
        )
        ids = torch.arange(self.env.num_envs, device=self.device)
        with torch.no_grad():
            state = self.rewards.state()
            previous = self.env.unwrapped.action_manager.action
            x = self.guidance.features(state, previous, previous, self.rewards.context(), ids)
        self.guidance.initialize(x.shape[-1], self.device)
        self.wm_env.guidance = self.guidance
        print(
            "SSR_V3_SUPPORT",
            dict(resolution=support.resolution, shape=list(support.heights.shape[-2:]), cfg=cfg),
            flush=True,
        )

    def _step_and_store(self, actions, curr_states, actor_td=None, extra_fields=None):
        self.ssr_contact0 = ordinary(self.command.contacts.contact[:, self.command.foot_ids].float())
        return super()._step_and_store(actions, curr_states, actor_td, extra_fields)

    def _capture_transition(self, dt):
        super()._capture_transition(dt)
        bodies = self.rewards.bodies(self.terminal["next_state"], self.ids)
        self.guidance.record_touchdowns(
            bodies,
            self.ssr_contact0,
            self.terminal["next_contact"][:, self.command.foot_ids],
            self.env.unwrapped.reset_buf.bool(),
            self.terminal["ref_family"].long().reshape(-1),
        )

    def _update_policy(self, train_actor):
        result = super()._update_policy(train_actor)
        result.update(self.guidance.take_touchdown_metrics())
        return result
