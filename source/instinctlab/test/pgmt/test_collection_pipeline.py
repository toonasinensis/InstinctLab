"""P2 collection and optimizer invariants, without launching a simulator."""

import numpy as np
import torch
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from isaaclab.utils.noise.noise_model import uniform_noise

from instinctlab.tasks.shadowing.pgmt.mdp import platform_spawn, terrain_observations
from instinctlab.tasks.shadowing.pgmt.mdp.motion_chunks import contact_frames, frame_chunks, named_frames
from instinctlab.tasks.shadowing.pgmt.supermimic import distributed
from instinctlab.tasks.shadowing.pgmt.supermimic.runners import terrain_sampling
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.terminal_checks import height187_terminal_checks


class CollectionPipelineTests(unittest.TestCase):
    def test_serial_runner_preserves_policy_override_signature(self):
        from instinctlab.tasks.shadowing.pgmt.supermimic.runners.supermimic_runner import SuperMimicRunner

        # Other tasks override _update_policy(train_actor) without staged inputs.
        events = []
        runner = SimpleNamespace(
            world_model_learner=SimpleNamespace(update=lambda x: events.append(x)),
            _sample_wm_batches=lambda: "fit",
            _update_policy=lambda train_actor: events.append(train_actor),
        )
        _, update = SuperMimicRunner._fit_and_prepare_policy(runner, True)
        self.assertEqual(events, ["fit"])
        update(True)
        self.assertEqual(events, ["fit", True])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA actor inference")
    def test_collect_inference_uses_updated_weights_and_normalizer(self):
        from instinctlab.tasks.shadowing.pgmt.models.restored_cnn import CnnActor
        from instinctlab.tasks.shadowing.pgmt.supermimic.config import ExecutionCfg
        from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PGMTPolicy, PolicyNormalizer
        from instinctlab.tasks.shadowing.pgmt.supermimic.utils.pgmt_mdp import CollectionGraph

        net = CnnActor().cuda().eval()
        normalizer = PolicyNormalizer(net.observation_width, 187).cuda().eval()
        policy = PGMTPolicy(net, normalizer, ExecutionCfg(actor_bf16=True))
        graph = CollectionGraph(policy.collect, 3)
        with torch.inference_mode():
            for i in range(8):
                obs = torch.randn(128, net.observation_width, device="cuda")
                net.terrain_gate.fill_(i / 7)
                net.decoder[-1].bias.add_(0.01)
                normalizer._mean.add_(0.005)
                torch.testing.assert_close(graph(obs), policy.collect(obs), rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "shape"):
                graph(obs[:16])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA reference gather")
    def test_reference_gather_keeps_padding_and_untouched_rows(self):
        from instinctlab.motion_reference import MotionReferenceData, MotionSequence
        from instinctlab.tasks.shadowing.pgmt.mdp.frame_gather import FIELDS, MASKS, FrameGather

        device = torch.device("cuda", torch.cuda.current_device())
        bank = MotionSequence.make_emtpy_concat_batch([7, 18, 12], 29, 14, device)
        for name in FIELDS:
            getattr(bank, name)._concatenated_tensor.normal_()
        for width in (1, 11):
            data = MotionReferenceData.make_empty(8, width, 29, 14, device)
            gather = FrameGather(bank, data)
            for ids in (torch.tensor([], device=device, dtype=torch.int32), torch.tensor([7, 4, 0, 1], device=device)):
                for dst in gather.masks:
                    dst.zero_()
                rows = torch.tensor([0, 24, 36, 8], device=device)[: len(ids), None]
                rows = (rows + torch.arange(width, device=device)).clamp_max(36)
                origin = torch.randn(len(ids), 3, device=device)
                expected = [x.clone() for x in gather.targets]
                for name, src, dst in zip(FIELDS, gather.sources, expected, strict=True):
                    selected = src[rows]
                    if name == "base_pos_w":
                        selected += origin[:, None]
                    elif name == "link_pos_w":
                        selected += origin[:, None, None]
                    dst[ids] = selected
                gather(ids, rows, origin)
                torch.testing.assert_close(gather.targets, tuple(expected), rtol=0, atol=0)
                for key in MASKS:
                    mask = getattr(data, key).torch
                    wanted = torch.zeros_like(mask)
                    wanted[ids] = True
                    self.assertTrue(torch.equal(mask, wanted))

    def test_terminal_checks_keep_noise_and_bounds_and_reject_custom_terms(self):
        noise = SimpleNamespace(func=uniform_noise, n_min=-0.1, n_max=0.1, operation="add")
        policy = SimpleNamespace(func=terrain_observations.velocity, noise=noise, history_length=4, modifiers=None)
        critic = SimpleNamespace(func=terrain_observations.critic_state, noise=None, modifiers=None)
        scan = SimpleNamespace(func=None, noise=None, modifiers=None)
        manager = SimpleNamespace(
            active_terms=["policy", "critic"],
            _group_obs_term_delay_buffer={},
            _group_obs_term_cfgs={"policy": [policy, scan], "critic": [critic]},
            group_obs_term_dim={"policy": [(12,), (187,)], "critic": [(128,)]},
        )
        env = SimpleNamespace(num_envs=32, device="cpu", observation_manager=manager)
        with patch.object(terrain_observations, "bilinear_elevation") as check:
            scan.func = check
            start = torch.get_rng_state()
            uniform_noise(torch.zeros(32, 3), noise)
            state = torch.get_rng_state()
            for func in (uniform_noise, "isaaclab.utils.noise.noise_model:uniform_noise"):
                noise.func = func
                torch.set_rng_state(start)
                height187_terminal_checks(env)()
                self.assertTrue(torch.equal(torch.get_rng_state(), state))
                check.assert_called_with(env)
            noise.func = torch.randn_like
            self.assertIsNone(height187_terminal_checks(env))
            noise.func = uniform_noise
            scan.func = lambda x: x
            self.assertIsNone(height187_terminal_checks(env))
            scan.func = check
            manager._group_obs_term_delay_buffer["policy"] = {"scan": object()}
            self.assertIsNone(height187_terminal_checks(env))

    def test_cached_spawn_preserves_root_and_exterior_rng(self):
        cfg = SimpleNamespace(
            spawn_platform_margin=0.12,
            off_platform_half_width=1.1,
            off_platform_spawn_probability=0.5,
            off_platform_spawn_half_width=3.0,
        )
        extents = torch.tensor([[1.3, 1.1], [0.8, 0.9], [1.1, 2.1]])
        columns = torch.tensor([2, 0, 0, 1, 1, 2])
        cached = platform_spawn.RootSpawn(extents, cfg)
        for n in (0, 2, 6):
            outside = torch.arange(len(columns)) < n
            state = torch.get_rng_state()
            expected = platform_spawn.sample_platform_offsets(
                torch.zeros(len(columns), 1, 2), extents[columns], cfg.spawn_platform_margin
            )
            expected[outside] = platform_spawn.sample_off_platform_offsets(
                extents[columns[outside]].clamp_min(cfg.off_platform_half_width),
                cfg.off_platform_spawn_half_width,
                cfg.spawn_platform_margin,
            )
            end_state = torch.get_rng_state()
            torch.set_rng_state(state)
            actual = cached.central(columns)
            cached.exterior(actual, columns, outside)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(torch.get_rng_state(), end_state))

    def test_wait_for_every_bucket_before_releasing_gradients(self):
        events = []

        def reduce(tensor, *, async_op):
            self.assertTrue(async_op)
            events.append("launch")

            def wait():
                events.append("wait")
                tensor.mul_(2)

            return SimpleNamespace(wait=wait)

        state = (2, [])
        with patch.object(distributed.dist, "all_reduce", reduce):
            for _ in range(2):
                results = []
                for last in (False, False, True):
                    gradients = torch.randn(12)
                    expected = gradients.bfloat16().float()
                    bucket = SimpleNamespace(buffer=lambda: gradients, is_last=lambda: last)
                    result = distributed.overlap_wm_bf16(state, bucket)
                    results.append((result, expected))
                    self.assertEqual(result.done(), last)
                self.assertEqual(events, ["launch"] * 3 + ["wait"] * 3)
                events.clear()
                self.assertFalse(state[1])
                for result, expected in results:
                    self.assertTrue(torch.equal(result.wait(), expected))

    def test_multifile_tail_lookup_and_chunked_distribution(self):
        lengths = torch.tensor([12, 61, 62, 181])
        args = (lengths, ["a", "b", "a"], 3, 2, 1.0)
        reference = terrain_sampling.TerrainReturnSampler(*args)
        reference.count[2:].random_(1, 200)
        reference.value.uniform_()
        reference.effort.uniform_()
        frames = torch.arange(reference.frames_per_row * reference.rows)
        with patch.object(terrain_sampling, "CDF_CHUNK_BINS", 9):
            chunked = terrain_sampling.TerrainReturnSampler(*args)
            self.assertIsNone(chunked.frame_bin)
            self.assertTrue(torch.equal(reference._bins(frames), chunked._bins(frames)))
            chunked.load_state_dict(reference.state_dict())
            reference._build_cdf(update=True)
            chunked._build_cdf(update=True)
            self.assertTrue(torch.equal(reference.effort, chunked.effort))
            self.assertTrue(torch.equal(reference.cdf, chunked.cdf))
            columns, levels = torch.randint(3, (2, 256))
            start = torch.get_rng_state()
            expected = reference.sample(columns, levels)
            torch.set_rng_state(start)
            actual = chunked.sample(columns, levels)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_chunk_order_validation_and_reindexing(self):
        with TemporaryDirectory() as tmp:
            files, lengths = [], [2, 1, 6, 1]
            for i, size in enumerate(lengths):
                p = Path(tmp) / f"{i}.npz"
                files.append(p)
                data = np.full((size, 2), [i, -i])
                np.savez(p, fps=30, body_names=["l", "r"], contact=data, valid=data > 0, bottom=data.astype("f"))
            with self.assertRaisesRegex(ValueError, "50 Hz"):
                named_frames(files[0], [], [])

            def read(path):
                return contact_frames(path, ["r", "l"])

            chunks = list(frame_chunks(files, lengths, 4, read))
            self.assertEqual([rows for rows, _ in chunks], [slice(0, 3), slice(3, 9), slice(9, 10)])
            actual = torch.cat([values["contact"] for _, values in chunks])
            expected = torch.arange(4).repeat_interleave(torch.tensor(lengths))
            self.assertTrue(torch.equal(actual, torch.stack((-expected, expected), -1)))
            with self.assertRaisesRegex(ValueError, "Frame count"):
                list(frame_chunks(files, [1] * len(files), 4, read))
            with self.assertRaisesRegex(ValueError, "one length"):
                list(frame_chunks(files, [], 4, read))
            with self.assertRaisesRegex(ValueError, "positive"):
                list(frame_chunks(files, lengths, 0, read))
