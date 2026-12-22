"""Height187 sensor tests without a simulator, motion files or training."""

import math
import torch
import unittest
from types import SimpleNamespace

from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField
from instinctlab.tasks.shadowing.pgmt.supermimic.actor_scan import ActorScan
from instinctlab.tasks.shadowing.pgmt.supermimic.envs.pgmt_world_model_env import PGMTWorldModelEnv
from instinctlab.tasks.shadowing.pgmt.supermimic.layouts import RobotLayout
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_replay_buffer import PGMTReplayBuffer


class ActorScanTests(unittest.TestCase):
    def setUp(self):
        axis = torch.linspace(-3, 3, 121)
        # z = 0.5 x + y makes both the coordinate frame and gradients observable.
        self.field = HeightField(
            0.5 * axis[None, :] + axis[:, None],
            (-3, -3),
            0.05,
            scan=dict(size=(1.6, 1.0), spacing=0.1, offset=(0.4, 0.0)),
        )
        mdp = SimpleNamespace(
            heightfield=self.field, state_layout=RobotLayout(29).state, observation_layout={"terrain": slice(2, 189)}
        )
        self.sensor = ActorScan(mdp, torch.Generator().manual_seed(42), period_steps=5, offset_m=0.05, noise_m=0.03)
        self.state = torch.zeros(2, 71)
        self.state[:, 6] = 1

    def test_local_xy_rotation_z_and_noise(self):
        pose = torch.tensor([[0.0, 0.0, 0.0, math.pi / 2]])
        seed = torch.tensor([123])
        offset = torch.tensor([[0.04, 0.02, 0.05]])
        scan = self.sensor.sample(pose, offset, seed)
        clean, _ = self.field.local(pose[:, :3], pose[:, 3])
        torch.testing.assert_close(scan - clean - self.sensor._noise(seed), torch.full_like(scan, 0.08))
        noise = self.sensor._noise(torch.arange(256))
        self.assertLessEqual(noise.abs().max(), 0.03)
        self.assertAlmostEqual(noise.std().item(), 0.03 / math.sqrt(3), places=3)
        self.assertGreater(noise[0].unique().numel(), 180)

    def test_async_reset_hold_and_replay_after_ring_wrap(self):
        replay = PGMTReplayBuffer(2, 10)
        for i in range(5):
            self.state[:, 0] = i * 0.1
            record = dict(
                state=self.state.clone(), episode_step=torch.tensor([i, i % 3]), done=torch.zeros(2, dtype=torch.bool)
            )
            heights = self.sensor.collect(self.state, record)
            replay.insert(record)
            if i == 0:
                initial, offset = heights, record["scan_offset"]
            torch.testing.assert_close(initial[0], heights[0])
        self.assertFalse(torch.equal(offset[1], record["scan_offset"][1]))
        torch.testing.assert_close(offset[0], record["scan_offset"][0])
        self.assertLessEqual(record["scan_offset"].abs().max(), 0.05)
        data = replay.sequences(torch.arange(2), 1, None, ages=torch.ones(2, dtype=torch.long))
        inputs = self.sensor.prepare(data, 5)
        held = self.sensor.rollout(inputs, self.state, 0, None)
        torch.testing.assert_close(held, heights)
        state = self.state.clone().requires_grad_()
        refreshed = self.sensor.rollout(inputs, state, 1, held)
        torch.testing.assert_close(refreshed[1], held[1])
        self.assertFalse(torch.equal(refreshed[0], held[0]))
        # The sparse survival pass must see the same scan and differentiate the capture pose.
        subset = self.sensor.rollout(inputs[:1], state[:1], 1, held[:1])
        torch.testing.assert_close(subset, refreshed[:1])
        later = self.sensor.rollout(inputs, state.detach(), 2, refreshed)
        later[:, 0].sum().backward()
        torch.testing.assert_close(state.grad[:, :3], torch.tensor([[0.5, 1.0, -1.0], [0.0, 0.0, 0.0]]))

    def test_actor_isolated_from_critic_and_dynamics(self):
        wm = object.__new__(PGMTWorldModelEnv)
        wm.ids = torch.arange(2)
        wm.observation = torch.randn(2, 189)
        wm.current_features = torch.randn(2, 12)
        base = wm.get_observations().clone()
        wm.actor_scan = self.sensor
        wm.held_scan = torch.randn(2, 187)
        obs = wm.get_observations()
        torch.testing.assert_close(obs["actor"][:, :2], base["actor"][:, :2])
        torch.testing.assert_close(obs["actor"][:, 2:], wm.held_scan)
        torch.testing.assert_close(obs["critic"], base["critic"])
        torch.testing.assert_close(wm.observation, base["actor"])
