"""On-policy Height187 training on Newton transitions."""

import math
import time
import torch
import torch.distributed as dist
from dataclasses import asdict
from pathlib import Path
from torch.nn import functional as F

from instinct_rl.algorithms import PPO
from instinct_rl.modules.actor_critic import ActorCritic
from instinct_rl.storage.rollout_storage import RolloutStorage

from isaaclab.utils import string_to_callable

from .analytic_foot_rewards import AnalyticFootRewards
from .foot_rewards import FootContactRewards
from .supermimic.config import from_dict
from .supermimic.distributed import world_size
from .supermimic.layouts import RobotLayout
from .supermimic.pgmt_models import PolicyNormalizer, RunningMoments, Value
from .supermimic.pgmt_representation import REPRESENTATIONS
from .supermimic.pgmt_sim_context import simulator_context
from .supermimic.runners.pgmt_checkpoint import environment_state, restore_terrain_assignment
from .supermimic.utils.pgmt_logger import PGMTLogger
from .supermimic.utils.pgmt_mdp import capture_real_rewards
from .supermimic.utils.pgmt_rewards import AnalyticRewards
from .terrain_ppo import TerrainStorage


class Height187ActorCritic(ActorCritic):
    def _build_actor(self, num_actions):
        return self.base_actor

    def _build_critic(self, num_values=1):
        return self.base_value.network

    def __init__(self, actor, value, num_actions, obs_width, value_width, noise):
        # ActorCritic builds its modules in __init__; avoid registering the same module twice.
        object.__setattr__(self, "base_actor", actor)
        object.__setattr__(self, "base_value", value)
        obs_format = {"policy": {"input": (obs_width,)}, "critic": {"input": (value_width,)}}
        super().__init__(obs_format, num_actions, init_noise_std=noise)
        del self.base_actor, self.base_value
        self.std.requires_grad_(False)


class Height187PPORunner:
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.env, self.native, self.cfg = env, env.unwrapped, train_cfg
        self.device = torch.device(device)
        self.world_size = world_size()
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.log_root = None if log_dir is None else Path(log_dir)
        self.options = from_dict(train_cfg["supermimic"])
        self.command = self.native.command_manager.get_term("motion")
        self.ids = torch.arange(env.num_envs, device=self.device)
        self.observation, _ = env.get_observations()
        self.rewards = AnalyticRewards(self.native, self.native.pgmt_heightfield)
        self.foot_rewards = FootContactRewards(self.rewards, train_cfg["foot_contact"])
        self.analytic_foot = (
            AnalyticFootRewards(self.rewards, train_cfg["analytic_foot"])
            if train_cfg["analytic_foot"]["enabled"]
            else None
        )
        self.layout = RobotLayout(env.num_actions)
        rep = self.options.representation
        self.representation = REPRESENTATIONS[rep.kind](
            self.layout, rep, self.native.step_dt, self.native.cfg.decimation, self.rewards.root_com[0]
        ).to(self.device)
        self.context = simulator_context(self.native)
        self.max_level = self.native.scene.terrain.cfg.terrain_generator.num_rows - 1
        self.family_count = self.command.stratum_failure.shape[0]
        self.value_norm = RunningMoments(self.layout.feature_width + self.context.shape[-1], rep.state_norm_epsilon).to(
            self.device
        )
        actor_cfg = dict(train_cfg["policy"])
        actor_type = string_to_callable(actor_cfg.pop("class_name"))
        obs_width = self.observation.shape[-1]
        value_width = obs_width + self.value_norm.mean.numel() + 3 + self.family_count
        normalizer_cfg = {k: v for k, v in train_cfg["normalizers"]["policy"].items() if k != "class_name"}
        scan_width = math.prod(actor_cfg["scan_shape"])
        if scan_width != 187 or obs_width != 1678 + scan_width:
            raise ValueError(f"Height187 PPO expected 1865 actor inputs with a 187-point scan, got {obs_width}")
        self.normalizer = PolicyNormalizer(obs_width, scan_width, **normalizer_cfg).to(self.device).eval()
        self.batch_normalizer = PolicyNormalizer(obs_width, scan_width, **normalizer_cfg).to(self.device).eval()
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            torch.manual_seed(train_cfg["seed"])
            actor = actor_type(env.num_actions, **actor_cfg)
            torch.manual_seed(train_cfg["seed"] + self.options.seeds.value)
            value = Value(value_width, self.options.policy.critic_hidden)
        self.actor_critic = Height187ActorCritic(
            actor, value, env.num_actions, obs_width, value_width, self.options.collection.action_noise
        ).to(self.device)
        algorithm_cfg = {key: value for key, value in train_cfg["algorithm"].items() if key != "class_name"}
        self.alg = PPO(self.actor_critic, device=device, **algorithm_cfg)
        self.alg.transition = RolloutStorage.Transition()
        self.alg.storage = TerrainStorage(
            env.num_envs,
            train_cfg["num_steps_per_env"],
            [obs_width],
            [value_width],
            [env.num_actions],
            num_rewards=1,
            device=self.device,
        )
        self.collection_steps = self.current_learning_iteration = 0
        collection = self.options.collection
        self.normalizer_steps = collection.initial_steps + int(
            collection.warmup_iterations * collection.steps_per_update
        )
        self.flat_steps = self.normalizer_steps + int(train_cfg["flat_warmup_updates"] * collection.steps_per_update)
        self.logger = PGMTLogger(
            env,
            self,
            self.foot_rewards,
            self.analytic_foot,
            self.log_root,
            run_name=train_cfg["run_name"],
            num_envs=env.num_envs,
            max_episode_length=self.native.max_episode_length,
            device=device,
        )
        self.native.add_transition_observer(self._capture_transition)

    def _value_state(self, ids):
        c = self.command
        state = self.rewards.state()[ids]
        ground = self.rewards.heightfield.query(state[:, :2])[0]
        raw = torch.cat((self.representation.represent(state, ground), self.context[ids]), -1)
        motion = c.motion_ids[ids]
        length = c.label_lengths[motion]
        frame = (c.frame_ids[ids] - c.label_starts[motion]).clamp_min(0).minimum(length - 1)
        tail = torch.cat(
            (
                (c.terrain.support_z[ids] - state[:, 2])[:, None],
                c.terrain.level[ids, None].float() / self.max_level,
                F.one_hot(c.terrain.family[ids].long(), self.family_count).float(),
                (frame.float() / length)[:, None],
            ),
            -1,
        )
        return raw, tail

    def _capture_transition(self, dt):
        c = self.command
        fields = dict(
            next_state=self.rewards.state(),
            next_contact=c.contacts.contact.float(),
            ref_ref_contact=c.reference_contacts.float(),
            ref_ref_valid=c.reference_contact_valid.float(),
            derivative_valid=c.contacts.valid_derivative.float(),
        )
        self.reward_terms = capture_real_rewards(
            self.rewards, self.foot_rewards, self.analytic_foot, self.ids, dt, fields
        )
        self.logger.episode_rewards.add(self.reward_terms, self.native.reset_buf.bool())
        self.timeout_ids = self.native.extras["bootstrap_time_outs"].nonzero(as_tuple=True)[0]
        if self.timeout_ids.numel():
            obs = self.native.extras["terminal_observations"]["policy"][self.timeout_ids]
            obs = self.batch_normalizer(obs)
            raw, tail = self._value_state(self.timeout_ids)
            self.timeout_values = self.actor_critic.evaluate(torch.cat((obs, self.value_norm(raw), tail), -1))

    def _reset_observations(self, *, stagger=False):
        self.observation, _ = self.env.reset()
        self.logger.episode_rewards.running.zero_()
        if self.analytic_foot is not None:
            self.analytic_foot.memory.zero_()
        if stagger and "initial_time_out" in self.native.termination_manager.active_terms:
            self.native.termination_manager.get_term_cfg("initial_time_out").func.stagger()

    def _begin_rollout(self):
        if self.command.flat_warmup_active and self.collection_steps >= self.flat_steps:
            self.command.finish_flat_warmup()
            self._reset_observations(stagger=True)
        gate = float(not self.command.flat_warmup_active)
        self.actor_critic.actor.terrain_gate.fill_(gate)
        self.command.metrics["terrain_gate"].fill_(gate)
        self.batch_normalizer.load_state_dict(self.normalizer.state_dict())
        length = self.cfg["num_steps_per_env"]
        for boundary in (self.flat_steps, self.normalizer_steps):
            if boundary > self.collection_steps:
                length = min(length, boundary - self.collection_steps)
        self.alg.storage.num_transitions_per_env = length
        if length * self.env.num_envs < self.alg.num_mini_batches:
            raise ValueError("Height187 PPO needs at least one sample per minibatch, including phase boundaries")
        return length

    def _inputs(self):
        actor_obs = self.batch_normalizer(self.observation)
        raw, tail = self._value_state(self.ids)
        critic_obs = torch.cat((actor_obs, self.value_norm(raw), tail), -1)
        return actor_obs, critic_obs, raw

    @torch.no_grad()
    def _rollout(self):
        length = self._begin_rollout()
        step_metrics, reward_means, value_samples, episode_lengths = [], [], [], []
        timeouts = 0
        for _ in range(length):
            obs, critic, raw = self._inputs()
            value_samples.append(raw)
            if (
                self.collection_steps < self.normalizer_steps
                and self.options.collection.update_normalizer_during_warmup
            ):
                self.normalizer.update(self.observation)
            steps = max(self.collection_steps - self.normalizer_steps, 0)
            # Base alternates two and three real steps per actor update.
            updates = math.ceil((steps + 1) / self.options.collection.steps_per_update) - 1
            self.foot_rewards.set_updates(updates)
            action = self.alg.act(obs, {"critic": critic})
            ep_length = self.native.episode_length_buf + 1
            self.observation, _, done, info = self.env.step(action)
            reward = self.reward_terms.sum(-1, keepdim=True)
            if self.timeout_ids.numel():
                reward[self.timeout_ids] += self.alg.gamma * self.timeout_values
                timeouts += self.timeout_ids.numel()
            info.pop("time_outs", None)
            self.alg.process_env_step(reward, done, info, None, None)
            self.collection_steps += 1
            step_metrics.append(info["step"])
            reward_means.append(self.reward_terms.mean(0))
            episode_lengths.append(ep_length[done.bool()])
        self.alg.compute_returns({"critic": self._inputs()[1]})
        self.normalizer.sync_across_processes()
        self.value_norm.update(torch.cat(value_samples))
        metrics = {key: torch.stack([step[key] for step in step_metrics]).mean() for key in step_metrics[0]}
        metrics.update(self.logger.reward_metrics("RealReward", torch.stack(reward_means).mean(0).cpu()))
        metrics.update(self.logger.episode_rewards.take())
        episodes = torch.cat(episode_lengths)
        if episodes.numel():
            metrics["Episode/mean_episode_length"] = episodes.float().mean()
        metrics.update(
            {
                "Curriculum/flat_warmup": float(self.command.flat_warmup_active),
                "Contact/scale": self.foot_rewards.scale,
                "PPO/timeout_bootstraps": timeouts,
                "Performance/collection_steps": self.collection_steps,
                "Performance/collected_this_round": length,
                "Performance/sim_transitions": self.collection_steps * self.env.num_envs * self.world_size,
            }
        )
        return metrics

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if init_at_random_ep_len or self.cfg.get("initialize_checkpoint"):
            raise ValueError("Height187 PPO uses native episode starts and its own checkpoint format")
        if self.log_root is None:
            raise ValueError("Height187 PPO training requires a log directory")
        if num_learning_iterations < self.current_learning_iteration:
            raise ValueError("The total PPO iteration budget precedes the checkpoint")
        self.log_root.mkdir(parents=True, exist_ok=True)
        self.alg.distributed_data_parallel()
        self.normalizer.init_broadcast()
        self.logger.open()
        try:
            while self.current_learning_iteration < num_learning_iterations:
                start = time.perf_counter()
                metrics = self._rollout()
                collected = time.perf_counter()
                losses, stats = self.alg.update(self.current_learning_iteration)
                self.current_learning_iteration += 1
                metrics.update({"Train/" + key: value for key, value in (losses | stats).items()})
                peak = torch.tensor(torch.cuda.max_memory_allocated(self.device), device=self.device, dtype=torch.long)
                if dist.is_initialized():
                    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                metrics.update(
                    {
                        "Train/learning_rate": self.alg.learning_rate,
                        "Performance/peak_memory_bytes": peak,
                        "Performance/collection_seconds": collected - start,
                        "Performance/iteration_seconds": time.perf_counter() - start,
                    }
                )
                i = self.current_learning_iteration
                self.logger.record(metrics, "train", i, i, i)
                if i % self.cfg["save_interval"] == 0 or i == num_learning_iterations:
                    self.save(self.log_root / f"model_{i}.pt")
        finally:
            self.logger.close()

    def _checkpoint_contract(self):
        return dict(
            num_envs=self.env.num_envs,
            sampling=self.command.sampling_contract,
            reward=self.rewards.contract,
            steps=self.cfg["num_steps_per_env"],
            flat_steps=self.flat_steps,
            options=asdict(self.options),
            scan=self.native.cfg.height_scan,
            scan_mode=self.native.cfg.heightfield_scan_mode,
            contact=self.cfg["foot_contact"],
            analytic=self.cfg["analytic_foot"],
            algorithm=self.cfg["algorithm"],
        )

    def save(self, path):
        state = dict(
            environment={
                key: value.cpu() if torch.is_tensor(value) else value for key, value in environment_state(self).items()
            },
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device),
        )
        ranks = [state]
        if self.world_size > 1:
            ranks = [None] * self.world_size if self.rank == 0 else None
            dist.gather_object(state, ranks, dst=0)
        if self.rank == 0:
            path = Path(path)
            tmp = path.with_suffix(".pt.tmp")
            torch.save(
                {
                    **self.alg.state_dict(),
                    "iter": self.current_learning_iteration,
                    "policy_normalizer_state_dict": self.normalizer.state_dict(),
                    "value_normalizer_state_dict": self.value_norm.state_dict(),
                    "scan187": {
                        "scan": self.native.cfg.height_scan,
                        "heightfield_resolution": self.native.cfg.heightfield_resolution,
                        "heightfield_scan_mode": self.native.cfg.heightfield_scan_mode,
                    },
                    "height187_ppo": {
                        "contract": self._checkpoint_contract(),
                        "ranks": ranks,
                        "collection_steps": self.collection_steps,
                        "learning_rate": self.alg.learning_rate,
                    },
                },
                tmp,
            )
            tmp.replace(path)
        if self.world_size > 1:
            dist.barrier()

    def load(self, path):
        saved = torch.load(path, map_location=self.device, weights_only=True)
        state = saved["height187_ppo"]
        if state["contract"] != self._checkpoint_contract() or len(state["ranks"]) != self.world_size:
            raise ValueError("Height187 PPO resume requires matching settings and rank count")
        self.alg.load_state_dict(saved)
        self.alg.learning_rate = state["learning_rate"]
        self.normalizer.load_state_dict(saved["policy_normalizer_state_dict"])
        self.value_norm.load_state_dict(saved["value_normalizer_state_dict"])
        self.current_learning_iteration, self.collection_steps = saved["iter"], state["collection_steps"]
        local = state["ranks"][self.rank]
        torch.set_rng_state(local["torch_rng"].cpu())
        torch.cuda.set_rng_state(local["cuda_rng"].cpu(), self.device)
        restore_terrain_assignment(self.command, self.native.scene.terrain, local["environment"])
        self.native.termination_manager.terminated.zero_()
        self._reset_observations(stagger=True)

    def add_git_repo_to_log(self, _path):
        # The experiment launcher records the source snapshot.
        pass
