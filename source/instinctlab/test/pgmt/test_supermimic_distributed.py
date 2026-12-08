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

from instinctlab.tasks.shadowing.pgmt.supermimic import config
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


def worker(rank, directory):
    torch.set_num_threads(1)
    directory = Path(directory)
    dist.init_process_group("gloo", init_method=(directory / "init").as_uri(), rank=rank, world_size=2)
    try:
        torch.manual_seed(42 + rank)
        generator = torch.Generator().manual_seed(123 + rank)
        execution = config.ExecutionCfg(compile="none", cuda_graph=False)
        optimizer = config.OptimizerCfg(lr=0.05)
        dynamics = torch.nn.Module()
        dynamics.trunk = torch.nn.Sequential(torch.nn.Linear(1, 1))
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
        with (
            patch.object(pgmt_checkpoint, "contract", return_value={}),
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
            runner.current_learning_iteration = 0
            pgmt_checkpoint.load(runner, path)
            torch.testing.assert_close(restore.call_args.args[1]["level"], local["level"])
            torch.testing.assert_close(torch.get_rng_state(), expected_rng)
            torch.testing.assert_close(generator.get_state(), expected_generator)
            assert runner.current_learning_iteration == 2
    finally:
        dist.destroy_process_group()


class DistributedTests(unittest.TestCase):
    def test_two_rank_training_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(worker, args=(directory,), nprocs=2)
