"""Exercise the PGMT optimizer and checkpoint paths with two CPU ranks."""

import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import unittest
from pathlib import Path
from tensordict import TensorDict
from types import SimpleNamespace
from unittest.mock import patch

from instinctlab.tasks.shadowing.pgmt.ssr_walkrun.guidance import OnlineFootholdGuidance
from instinctlab.tasks.shadowing.pgmt.ssr_walkrun.model import ContactPredictor, PredictorCfg
from instinctlab.tasks.shadowing.pgmt.ssr_walkrun.runner import SSRRunner
from instinctlab.tasks.shadowing.pgmt.supermimic import config
from instinctlab.tasks.shadowing.pgmt.supermimic.distributed import reduce_wm_bf16
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_policy_learner import PGMTActorCriticPolicyLearner
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_wm_learner import PGMTWorldModelLearner
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import Value
from instinctlab.tasks.shadowing.pgmt.supermimic.runners import pgmt_checkpoint


class ToyNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.action_head = torch.nn.Sequential(torch.nn.Linear(1, 1))

    def forward(self, value):
        return self.action_head(value)

    def represent(self, value):
        return self(value)


class ToyWorldModel(PGMTWorldModelLearner):
    def loss(self, data):
        prediction = self.dynamics.trunk(data["x"])
        loss = (prediction - 1).square().mean()
        return loss, loss.detach().new_zeros(())


class ToyPolicy(PGMTActorCriticPolicyLearner):
    def imagine(self, inputs):
        state = self.wm_env.dynamics.trunk(self.policy.network(inputs["x"]))
        return dict(
            loss=(state - 1).square().mean(),
            features=state[:, None].detach(),
            targets=torch.ones_like(state),
            survival=state.new_ones(()),
            valid=torch.ones_like(state, dtype=torch.bool),
            reward_means=state.new_zeros(1),
        )


def assert_shared(module):
    for parameter in module.parameters():
        expected = parameter.detach().clone()
        dist.broadcast(expected, src=0)
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


def fit_shared_predictor(rank, generator):
    cfg = dict(gaussian_radius_cells=1, updates_per_refresh=2, batch_size=32, min_updates=2, max_validation_error=10.0)
    guide = OnlineFootholdGuidance(
        SimpleNamespace(command=SimpleNamespace(foot_ids=[0, 1])), torch.zeros(2, 1, 3), cfg, 42
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        guide.model = ContactPredictor(PredictorCfg(3)).requires_grad_(False)
    guide.optimizer = torch.optim.Adam(guide.model.parameters(), lr=5e-4)
    inputs = torch.linspace(-1, 1, 32 * 20 * 3).reshape(32, 20, 3)
    x = inputs + rank
    targets = (x[..., :2] * 0.02)[..., None, :].expand(-1, -1, 2, -1)
    valid = torch.ones(32, 20, 2, dtype=torch.bool)
    holdout = torch.arange(20) < 4
    guide.fit(x, targets, valid, holdout, generator)
    train = torch.cat((inputs[:, ~holdout], inputs[:, ~holdout] + 1)).flatten(0, 1)
    torch.testing.assert_close(guide.model.input_mean, train.mean(0))
    torch.testing.assert_close(guide.model.input_std, train.std(0, unbiased=False))
    assert guide.metrics["SSR/train_samples"] == 1024 and guide.metrics["SSR/validation_samples"] == 256
    assert_shared(guide.model)
    # A rank with no valid footsteps still has to participate in every collective.
    guide.fit(x, targets, valid & (rank == 0), holdout, generator)
    assert guide.updates == 4 and guide.active.item() == 1.0
    assert guide.metrics["SSR/train_samples"] == 512 and guide.metrics["SSR/validation_samples"] == 128
    assert_shared(guide.model)
    assert all(p.grad is None and not p.requires_grad for p in guide.model.parameters())
    return guide


def worker(rank, directory):
    torch.set_num_threads(1)
    directory = Path(directory)
    dist.init_process_group("gloo", init_method=(directory / "init").as_uri(), rank=rank, world_size=2)
    try:
        # DDP delegates division by world size to the custom hook. Check the
        # actual average as well as cross-rank equality on consecutive steps.
        layer = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(3, 1, bias=False))
        layer.register_comm_hook(dist.get_world_size(), reduce_wm_bf16)
        for scale in (1.0, 0.001):
            inputs = torch.tensor([[1.5, 2.0, -1.1], [3.0, -0.2, 0.9]]) * scale
            layer.zero_grad(set_to_none=True)
            layer(inputs[rank]).sum().backward()
            expected = (inputs.bfloat16() / 2).sum(0, keepdim=True).float()
            torch.testing.assert_close(layer.module.weight.grad, expected, atol=0, rtol=0)
        torch.manual_seed(42 + rank)
        generator = torch.Generator().manual_seed(123 + rank)
        execution = config.ExecutionCfg(compile="none", cuda_graph=False)
        optimizer = config.OptimizerCfg(lr=0.05)
        dynamics = torch.nn.Module()
        dynamics.trunk = torch.nn.Sequential(torch.nn.Linear(1, 1))
        dynamics.contact_indices = (0,)
        dynamics.representation = ToyNetwork()
        world_model = ToyWorldModel(dynamics, torch.zeros(1), config.WorldModelLearnerCfg(), optimizer, execution)
        policy = SimpleNamespace(network=ToyNetwork(), normalizer=torch.nn.Identity())
        value = Value(1, (2,))
        wm_env = SimpleNamespace(dynamics=dynamics, representation=dynamics.representation)
        learner = ToyPolicy(
            policy,
            value,
            wm_env,
            config.PolicyLearnerCfg(critic_epochs=1, critic_minibatches=1),
            optimizer,
            optimizer,
            execution,
            generator,
            generator,
        )
        sample = TensorDict({"x": torch.tensor([[1.0 + rank], [2.0 + rank]])}, batch_size=[])
        for train_actor in (False, True, True):
            world_model.update(torch.stack([sample]))
            learner.update(sample, train_actor=train_actor)
            for module in (dynamics, policy.network, value, learner.ema):
                assert_shared(module)

        runner = SimpleNamespace(
            rank=rank,
            world_size=2,
            device=torch.device("cpu"),
            actor=policy.network,
            value=value,
            policy_learner=learner,
            world_model_learner=world_model,
            generators={"replay": generator},
            normalizers={"policy": policy.normalizer},
            options=config.SuperMimicCfg(collection=config.CollectionCfg(freeze_after=100)),
            terrain_input_samples=101,
            current_learning_iteration=2,
            learner_round=3,
            warmup_complete=True,
            collection_steps=32,
            step_accumulator=0.5,
            normalize_during_warmup=True,
            command=SimpleNamespace(sampling_contract={}),
            train_cfg={"foot_contact": {}, "analytic_foot": {}},
            env=SimpleNamespace(
                unwrapped=SimpleNamespace(
                    cfg=SimpleNamespace(
                        mdp_schema="test",
                        height_scan={},
                        heightfield_resolution=0.05,
                    )
                )
            ),
        )
        path = directory / "model_2.pt"
        local = {"level": torch.tensor([rank])}
        expected_rng, expected_generator = torch.get_rng_state(), generator.get_state()
        execution = {"actor_recompute": True, "wm_recompute": True, "bf16": False}
        with (
            patch.object(
                pgmt_checkpoint, "contract", side_effect=lambda _: {"options": {"execution": execution.copy()}}
            ),
            patch.object(pgmt_checkpoint, "environment_state", return_value=local),
            patch.object(pgmt_checkpoint, "restore_environment") as restore,
            patch.object(torch, "save", wraps=torch.save) as save,
        ):
            pgmt_checkpoint.save(runner, path)
            writes = [call.args[1] for call in save.call_args_list if isinstance(call.args[1], Path)]
            assert writes == ([path.with_suffix(".pt.tmp")] if rank == 0 else [])
            dist.barrier()
            torch.manual_seed(99)
            generator.manual_seed(99)
            runner.terrain_input_samples = 0
            runner.current_learning_iteration = 0
            execution["actor_recompute"] = False
            pgmt_checkpoint.load(runner, path)
            torch.testing.assert_close(restore.call_args.args[1]["level"], local["level"])
            torch.testing.assert_close(torch.get_rng_state(), expected_rng)
            torch.testing.assert_close(generator.get_state(), expected_generator)
            assert runner.terrain_input_samples == 101
            assert runner.current_learning_iteration == 2

            # Reuse a low-memory checkpoint for a faster rollout, then go back.
            execution["wm_recompute"] = False
            pgmt_checkpoint.load(runner, path)
            retained_path = directory / "retained.pt"
            pgmt_checkpoint.save(runner, retained_path)
            dist.barrier()
            execution["wm_recompute"] = True
            pgmt_checkpoint.load(runner, retained_path)
            assert runner.current_learning_iteration == 2
            torch.testing.assert_close(generator.get_state(), expected_generator)

            execution["wm_bf16"] = True
            pgmt_checkpoint.load(runner, path)
            mixed_path = directory / "mixed.pt"
            pgmt_checkpoint.save(runner, mixed_path)
            dist.barrier()
            execution["wm_bf16"] = False
            with unittest.TestCase().assertRaisesRegex(ValueError, "Resume configuration differs"):
                pgmt_checkpoint.load(runner, mixed_path)
            execution["bf16"] = True
            with unittest.TestCase().assertRaisesRegex(ValueError, "Resume configuration differs"):
                pgmt_checkpoint.load(runner, path)
            execution["bf16"] = False

            runner.ssr_generator = runner.generators["ssr"] = torch.Generator().manual_seed(504 + rank)
            runner.guidance = fit_shared_predictor(rank, runner.ssr_generator)
            runner.wm_env = SimpleNamespace(ssr_imagination_batch_size=128)
            runner.logger = SimpleNamespace(ssr_episode=SimpleNamespace(running=torch.ones(1)))
            expected_model = {key: value.clone() for key, value in runner.guidance.model.state_dict().items()}
            expected_ssr_rng = runner.ssr_generator.get_state()
            path = directory / "ssr_model_2.pt"
            save.reset_mock()
            SSRRunner.save(runner, path)
            writes = [call.args[1] for call in save.call_args_list if isinstance(call.args[1], Path)]
            assert writes == ([path.with_suffix(".pt.tmp")] if rank == 0 else [])
            dist.barrier()

            runner.ssr_generator.manual_seed(99)
            runner.guidance.model.input_mean.zero_()
            runner.guidance.active.zero_()
            runner.guidance.updates = 0
            SSRRunner.load(runner, path)
            torch.testing.assert_close(runner.ssr_generator.get_state(), expected_ssr_rng)
            torch.testing.assert_close(runner.guidance.model.state_dict(), expected_model)
            assert runner.guidance.updates == 4 and runner.guidance.active.item() == 1.0
    finally:
        dist.destroy_process_group()


class DistributedTests(unittest.TestCase):
    def test_world_model_precision_is_separate_from_actor_checkpoint_options(self):
        runner = SimpleNamespace(
            env=SimpleNamespace(num_envs=1, unwrapped=SimpleNamespace(cfg=SimpleNamespace())),
            command=SimpleNamespace(sampling_contract={}),
            rewards=SimpleNamespace(contract={}),
            train_cfg=dict(policy={}, foot_contact={}, analytic_foot={}, flat_warmup_updates=0, termination_softness=0),
            checkpoint_extra_contract=dict,
        )
        for enabled in (True, False):
            runner.options = config.SuperMimicCfg(execution=config.ExecutionCfg(wm_bf16=enabled))
            saved = pgmt_checkpoint.contract(runner)
            self.assertEqual(saved.get("wm_bf16", False), enabled)
            self.assertNotIn("wm_bf16", saved["options"]["execution"])
            self.assertFalse(saved["options"]["execution"]["bf16"])

    def test_two_rank_training_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(worker, args=(directory,), nprocs=2)
