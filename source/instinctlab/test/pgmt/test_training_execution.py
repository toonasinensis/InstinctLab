"""Execution optimizations must keep sampled sequences, gradients and reset behavior."""

import torch
import unittest
from tensordict import TensorDict
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

from instinctlab.motion_reference.motion_reference_manager import MotionReferenceManagerBase
from instinctlab.motion_reference.newton import NewtonMotionReferenceManager
from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_wm_learner import PGMTWorldModelLearner
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_replay_buffer import PGMTReplayBuffer
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_runner import _tune_mesh_queries
from instinctlab.tasks.shadowing.pgmt.supermimic.utils.pgmt_mdp import PGMTMDP, CollectionGraph


class TrainingExecutionTests(unittest.TestCase):
    def test_recent_rewards_match_detailed_replay_after_wrap(self):
        from collections import deque

        from instinctlab.tasks.shadowing.pgmt.supermimic.utils.pgmt_logger import PGMTLogger

        replay = PGMTReplayBuffer(5, 2)
        recent = deque(maxlen=3)
        xyz = torch.zeros(4, 3)
        logger = SimpleNamespace(
            device="cpu",
            native=SimpleNamespace(scene=SimpleNamespace(env_origins=xyz), extras={}),
            command=SimpleNamespace(
                robot_anchor_pos_w=xyz,
                cfg=SimpleNamespace(off_platform_half_width=1.0),
                terrain=SimpleNamespace(level=xyz[:, 0], column_names=[]),
            ),
            episode_rewards=SimpleNamespace(take=dict),
            foot_rewards=SimpleNamespace(scale=1.0),
            reward_metrics=lambda label, values: {label: values.tolist()},
            analytic_foot=True,
        )
        for step in range(11):
            terms = torch.arange(100).reshape(4, 25).float() * (step + 0.1)
            recent.append(terms)
            replay.insert(
                dict(
                    state=xyz,
                    done=torch.zeros(4, dtype=torch.bool),
                    native_reward=terms[:, :19],
                    native_foot_reward=terms[:, 19:23],
                    native_analytic_reward=terms[:, 23:],
                )
            )
            if step >= 2:
                steps = 2 + step % 2
                logger.recent_rewards = None
                expected = PGMTLogger.metrics(logger, replay, steps, terms[0])
                logger.recent_rewards = recent
                self.assertEqual(PGMTLogger.metrics(logger, replay, steps, terms[0]), expected)

    def test_deduplication_preserves_sequences_across_resets_and_wrap(self):
        ids = torch.arange(4)
        dense, compact = PGMTReplayBuffer(5, 3), PGMTReplayBuffer(5, 3)
        dense.store_diagnostics = compact.store_diagnostics = False
        compact.deduplicate = True
        for step in range(12):
            history = torch.arange(72).reshape(4, 3, 6).float() + step
            record = dict(
                state=history[:, -1],
                next_state=history[:, -1] + 1,
                episode_step=(ids + step) % 4,
                done=(ids + step) % 4 == 3,
                history=history,
                previous_action=history[:, -1, -2:].clone(),
                native_reward=torch.zeros(4, 19),
            )
            for replay in (dense, compact):
                replay.insert(record)
            expected = dense.sequences(ids, len(dense), None, ages=torch.zeros_like(ids))
            actual = compact.sequences(ids, len(compact), None, ages=torch.zeros_like(ids))
            expected.pop("native_reward")
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertNotIn("previous_action", compact._storage.keys())
        self.assertIn("next_state", compact._storage.keys())
        record["previous_action"].add_(1)
        with self.assertRaisesRegex(RuntimeError, "exact last_action"):
            compact.insert(record)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph requires a GPU")
    def test_visual_graph_never_lends_its_private_pool(self):
        from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_learner_utils import CapturedUpdate

        weight = torch.ones(64, device="cuda")
        inputs = TensorDict({"x": weight}, batch_size=[])
        visual, wm, actor = (
            CapturedUpdate(lambda data: {"out": data["x"] + weight}, lambda: [weight], warmup=0) for _ in range(3)
        )
        visual.private_pool = True
        visual.synchronize_on_replay = False
        for step in (visual, wm, actor):
            step(inputs)
        self.assertNotEqual(visual._graph.pool(), wm._graph.pool())
        self.assertEqual(wm._graph.pool(), actor._graph.pool())
        for _ in range(3):
            weight.add_(1)
            visual(inputs)
        torch.testing.assert_close(wm(inputs)["out"].clone(), 2 * weight)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph requires a GPU")
    def test_captured_updates_share_only_live_pools(self):
        from instinctlab.tasks.shadowing.pgmt.supermimic.learners.pgmt_learner_utils import CapturedUpdate

        weight = torch.ones(64, device="cuda")
        inputs = TensorDict({"x": weight}, batch_size=[])

        def make():
            return CapturedUpdate(lambda data: {"z": data["x"] + weight}, lambda: [weight], warmup=0)

        first, second = make(), make()
        first(inputs)
        held = second(inputs)["z"]
        old_pool = second._graph.pool()
        self.assertEqual(first._graph.pool(), old_pool)
        second.reset()
        first.reset()
        # Keep a reference to the old pool's output across the reset.
        weight.fill_(3)
        actual = first(inputs)["z"]
        self.assertNotEqual(first._graph.pool(), old_pool)
        torch.testing.assert_close(held, torch.full_like(weight, 2))
        torch.testing.assert_close(actual, torch.full_like(weight, 6))

    def test_kinematics_preserves_joint_order_fixed_links_and_gradients(self):
        import tempfile
        from pathlib import Path

        from instinctlab.tasks.shadowing.pgmt.supermimic.utils.pgmt_rewards import RobotKinematics

        # The state order differs from the tree order. The tip omits one entire branch.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "arm.urdf"
            path.write_text("""<robot name="arm">
              <link name="pelvis"/><link name="arm"/><link name="wrist"/><link name="tip"/><link name="side"/>
              <joint name="shoulder" type="revolute"><parent link="pelvis"/><child link="arm"/>
                <axis xyz="0 0 1"/></joint>
              <joint name="other" type="revolute"><parent link="pelvis"/><child link="side"/>
                <axis xyz="1 0 0"/></joint>
              <joint name="elbow" type="revolute"><parent link="arm"/><child link="wrist"/>
                <origin xyz="1 0 0"/><axis xyz="0 0 1"/></joint>
              <joint name="weld" type="fixed"><parent link="wrist"/><child link="tip"/>
                <origin xyz="1 0 0"/></joint>
            </robot>""")
            order = ["elbow", "other", "shoulder"]
            full = RobotKinematics(path, order, ["tip", "side"], "cpu")
            arm = RobotKinematics(path, order, ["tip"], "cpu")

        state = torch.zeros(3, 19)
        state[:, 6] = 1
        state[1:, 13:] = torch.tensor([[0.2, 0.7, -0.5, 1, 2, 3], [-0.8, 1, 0.2, -0.4, 3, 0.6]])
        state.requires_grad_()
        a, b = state[:, 15], state[:, 15] + state[:, 13]
        da, db = state[:, 18], state[:, 18] + state[:, 16]
        zero = torch.zeros_like(a)
        position = torch.stack((a.cos() + b.cos(), a.sin() + b.sin(), zero), 1)
        velocity = torch.stack((-da * a.sin() - db * b.sin(), da * a.cos() + db * b.cos(), zero), 1)
        for model in (full, arm):
            com = torch.zeros(3, len(model.tracked), 3)
            pos, rot, vel, spin = model.forward(state, torch.zeros(3, 3), com)
            torch.testing.assert_close(pos[:, 0], position)
            torch.testing.assert_close(vel[:, 0], velocity)
            torch.testing.assert_close(spin[:, 0, 2], db)
            torch.testing.assert_close(rot[:, 0, 0, 0], b.cos())
            feet = model.forward(state, None, None, velocities=False)[0]
            torch.testing.assert_close(feet[:, 0], position)
            grad = torch.autograd.grad((pos[:, 0] + vel[:, 0]).sum(), state)[0]
            ref = torch.autograd.grad((position + velocity).sum(), state, retain_graph=True)[0]
            torch.testing.assert_close(grad[:, 13:], ref[:, 13:])

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires an NVIDIA GPU")
    def test_tiled_sole_search_handles_ties_boundaries_and_partial_tiles(self):
        from instinctlab.tasks.shadowing.pgmt.foot_search import sole_search
        from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField

        # One full tile plus three states. Use a view from a larger body tensor.
        batch = 8195
        rotation = torch.eye(3, device="cuda").expand(batch, 2, 3, 3)
        positions = torch.zeros(batch, 4, 1, 3, device="cuda")
        position = positions[:, 1:3]
        position[1, 0, 0, 0] = 0.95
        position[2, 0, 0, 0] = 0.5
        position[-1, 1, 0, 0] = -0.25
        vertices = torch.tensor([[-0.125, 0, 0], [0.125, 0, 0], [0, 0, 0.25]], device="cuda")
        vertices = vertices.expand(2, 3, 3)
        raster = torch.zeros(17, 17, device="cuda")
        raster[:, 7] = 0.125
        field = HeightField(raster, (-1.0, -1.0), 0.125)
        offset, index, valid = sole_search(rotation, position, vertices, field.heights, field.origin, field.extent)
        dense = torch.einsum("bfij,fvj->bfvi", rotation, vertices)
        points = position + dense
        height, inside = field.query(points[..., :2])
        winner = (points[..., 2] - height).min(-1).indices
        selected = dense.gather(2, winner[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
        self.assertTrue(torch.equal(index, winner))
        self.assertTrue(torch.equal(offset, selected))
        self.assertTrue(torch.equal(valid, inside.all(-1)))
        self.assertFalse(valid[1, 0].item())
        self.assertEqual(index[2, 0].item(), 0)
        self.assertEqual(index[-1, 1].item(), 1)

    def test_lafan_reset_matches_floor_and_last_frame_clamping(self):
        from instinctlab.motion_reference.motion_files.amass_motion import AmassMotion
        from instinctlab.tasks.shadowing.pgmt.mdp.motion import LafanNamedMotion
        from instinctlab.utils.torch import ConcatBatchTensor

        widths = dict(joint_pos=5, joint_vel=5, base_pos_w=3, base_quat_w=4, base_lin_vel_w=3, base_ang_vel_w=3)
        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            lengths = [5, 8]
            bank = SimpleNamespace(framerate=torch.full((2,), 50.0, device=device))
            bank.buffer_length = torch.tensor(lengths, device=device)
            for key, width in widths.items():
                parts = [torch.randn(n, width, device=device) for n in lengths]
                setattr(bank, key, ConcatBatchTensor(parts, device=device))
            motion = SimpleNamespace(
                cfg=SimpleNamespace(ensure_link_below_zero_ground=False, motion_start_height_offset=0.07),
                buffer_device=device,
                output_device=device,
                env_ids_is_assigned=lambda ids: ids >= 0,
                env_ids_to_assigned_ids=lambda ids: ids,
                _assigned_env_motion_selection=torch.tensor([1, 0, 0, 1, 0], device=device),
                _motion_buffer_start_time_s=torch.tensor([0.039, 0.02, 0.21, -0.01, 0.04], device=device),
                _all_motion_sequences=bank,
                _get_motion_based_origin=lambda offsets, ids: offsets[ids],
            )
            origins = torch.randn(5, 3, device=device)
            for ids in (torch.tensor([3, 2, 0, 1], device=device, dtype=torch.int32), torch.arange(0, device=device)):
                states = [
                    SimpleNamespace(**{k: torch.zeros(5, n, device=device) for k, n in widths.items()})
                    for _ in range(2)
                ]
                AmassMotion.fill_init_reference_state(motion, ids, origins, states[0])
                LafanNamedMotion.fill_init_reference_state(motion, ids, origins, states[1])
                for key in widths:
                    self.assertTrue(torch.equal(getattr(states[0], key), getattr(states[1], key)), key)

    def test_reference_cache_expires_on_update_and_same_time_reset(self):
        sensor = NewtonMotionReferenceManager.__new__(NewtonMotionReferenceManager)
        sensor._clear_callbacks = Mock()
        sensor._reference_frame = Mock()
        sensor._data = Mock()
        sensor._reference_frame_timestamp = torch.zeros(3)
        sensor._update_outdated_buffers = Mock()
        with (
            patch.object(MotionReferenceManagerBase, "reference_frame", new_callable=PropertyMock) as frame,
            patch.object(MotionReferenceManagerBase, "update") as update,
        ):
            frame.return_value = sensor._reference_frame
            for step in range(3):
                if step == 1:
                    sensor.update(0.02, force_recompute=True)
                    update.assert_called_once_with(0.02, True)
                if step == 2:
                    sensor._reset_data(torch.tensor([1]))
                    self.assertEqual(sensor._reference_frame_timestamp.tolist(), [0, -torch.inf, 0])
                for _ in range(7):
                    self.assertIs(sensor.reference_frame, sensor._reference_frame)
                    self.assertIs(sensor.data, sensor._data)
                self.assertEqual(frame.call_count, step + 1)
                self.assertEqual(sensor._update_outdated_buffers.call_count, step + 1)

    def test_newton_prefetch_waits_for_a_whole_unread_period(self):
        sensor = NewtonMotionReferenceManager.__new__(NewtonMotionReferenceManager)
        sensor._clear_callbacks = Mock()
        sensor.cfg = SimpleNamespace(update_period=0.02)
        sensor._symmetric_joint_mapping = None
        sensor._ALL_INDICES = torch.arange(3)
        sensor._env_origins = torch.zeros(3, 3)
        sensor._timestamp_torch = torch.tensor([0.02, 0.16, 0.64])
        sensor._reference_frame_timestamp = torch.zeros(3)
        sensor._timestamp_last_update_torch = torch.zeros(3)
        sensor._is_outdated_torch = torch.ones(3, dtype=torch.bool)
        sensor._motion_buffers = {"main": Mock()}
        sensor._motion_buffer_assignment = {"main": slice(0, 3)}
        sensor._reference_frame, sensor._data = Mock(), Mock()
        sensor._fill_selected_frames = Mock()
        sensor._update_outdated_buffers = Mock()
        with patch.object(MotionReferenceManagerBase, "update"):
            for _ in range(3):
                sensor.update(0.005)
            sensor.prefetch_control_step()
            sensor._fill_selected_frames.assert_not_called()
            sensor._reset_data(torch.tensor([1]))
            sensor.update(0.005)
            sensor.prefetch_control_step()
            sensor._fill_selected_frames.assert_not_called()
            for _ in range(3):
                sensor.update(0.005)
            sensor.prefetch_control_step()
            self.assertIs(sensor.data, sensor._data)
            self.assertIs(sensor.reference_frame, sensor._reference_frame)
            sensor._update_outdated_buffers.assert_not_called()
            sensor._fill_selected_frames.assert_called_once_with(sensor._ALL_INDICES)
            sensor._motion_buffers["main"].fill_motion_data.assert_called_once()
            self.assertFalse(sensor._is_outdated_torch.any())
            torch.testing.assert_close(sensor._reference_frame_timestamp, sensor._timestamp_torch)
            torch.testing.assert_close(sensor._timestamp_last_update_torch, sensor._timestamp_torch)
            sensor.update(0.02, force_recompute=True)
            sensor.prefetch_control_step()
            sensor.update(0.02)
            sensor._motion_buffers["other"] = Mock()
            sensor.prefetch_control_step()
            sensor._fill_selected_frames.assert_called_once()

    def test_reference_masks_keep_row_alignment_with_multiple_motion_buffers(self):
        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            for assignments in ({"only": slice(0, 6)}, {"first": slice(0, 3), "last": slice(3, 6)}):
                buffers = {name: Mock() for name in assignments}
                ids = torch.arange(6, device=device)
                selected = torch.tensor([0, 2, 5], device=device)
                stamp = ids.float() * 0.1
                outdated = torch.zeros_like(ids, dtype=torch.bool)
                outdated[selected] = True
                data = SimpleNamespace(
                    validity=torch.ones(6, 3, device=device, dtype=torch.bool),
                    time_to_target_frame=torch.zeros(6, 3, device=device),
                )
                data.validity[5, -1] = False
                sensor = SimpleNamespace(
                    _ALL_INDICES=ids,
                    device=device,
                    _timestamp_torch=stamp,
                    _timestamp_last_update_torch=stamp.clone().fill_(-1),
                    _is_outdated_torch=outdated.clone(),
                    _reference_frame_timestamp=stamp.masked_fill(outdated, -torch.inf),
                    _motion_buffers=buffers,
                    _motion_buffer_assignment=assignments,
                    _symmetric_augmentation_conditions_met=False,
                    _reference_frame=Mock(),
                    _data=data,
                    env_origins=torch.zeros(6, 3, device=device),
                    cfg=SimpleNamespace(num_frames=3, data_start_from="one_frame_interval"),
                    frame_interval_s=(1 + ids.float()) * 0.02,
                )
                sensor._fill_selected_frames = lambda rows: MotionReferenceManagerBase._fill_selected_frames(
                    sensor, rows
                )
                for _ in range(2):
                    MotionReferenceManagerBase._update_outdated_buffers(sensor)
                    MotionReferenceManagerBase.reference_frame.fget(sensor)
                self.assertFalse(sensor._is_outdated_torch.any())
                self.assertTrue(torch.equal(sensor._reference_frame_timestamp, stamp))
                torch.testing.assert_close(sensor._timestamp_last_update_torch, stamp.masked_fill(~outdated, -1))
                self.assertEqual(data.time_to_target_frame[5, -1].item(), -1)
                for key, buf in buffers.items():
                    subset = ids[assignments[key]]
                    subset = subset[outdated[subset]]
                    self.assertEqual(buf.fill_motion_data.call_count, 2)
                    future, current = buf.fill_motion_data.call_args_list
                    for call in (future, current):
                        self.assertTrue(torch.equal(call.args[0], subset))
                    delays = sensor.frame_interval_s[subset, None] * torch.arange(1, 4, device=device)
                    torch.testing.assert_close(future.args[1], stamp[subset, None] + delays)
                    torch.testing.assert_close(current.args[1], stamp[subset, None])

    def test_mesh_heights_normals_and_misses_follow_isaac_raycast(self):
        import warp as wp

        from isaaclab.utils.warp import raycast_mesh

        from instinctlab.tasks.shadowing.pgmt.mdp.terrain_context import TerrainContext

        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            wp.init()
            verts = torch.tensor([[0, 0, 0], [1, 0, 0.1], [0, 1, 0], [1, 1, 0.3]], device=device)
            faces = torch.tensor([0, 1, 2, 2, 3, 1], dtype=torch.int32, device=device)
            terrain = TerrainContext.__new__(TerrainContext)
            terrain.env = SimpleNamespace(
                scene=SimpleNamespace(terrain=SimpleNamespace(cfg=SimpleNamespace(terrain_type="generator")))
            )
            terrain._mesh = wp.Mesh(points=wp.from_torch(verts, dtype=wp.vec3), indices=wp.from_torch(faces))
            raw = torch.rand((2048, 3, 3), generator=torch.Generator().manual_seed(35))
            origins = (raw * 2 - 0.5).to(device)
            origins[..., 2] = 100
            rays = torch.zeros_like(origins)
            rays[..., 2] = -1
            pos, _, normals, _ = raycast_mesh(origins, rays, terrain.mesh, return_normal=True)
            normals = normals * torch.where(normals[..., 2:] < 0, -1, 1)
            valid = torch.isfinite(pos).all(-1) & torch.isfinite(normals).all(-1)
            result = terrain.query(origins[..., :2])
            torch.testing.assert_close(result, (pos[..., 2], normals, valid), rtol=0, atol=0)

    def test_deferred_terrain_check_preserves_failure_and_never_defers_reset(self):
        from instinctlab.tasks.shadowing.pgmt.mdp.terrain_context import TerrainContext

        plane = SimpleNamespace(cfg=SimpleNamespace(terrain_type="plane"))
        env = SimpleNamespace(scene=SimpleNamespace(terrain=plane), num_envs=2, step_dt=0.02)
        cmd = SimpleNamespace(
            env=env,
            cfg=SimpleNamespace(support_filter_seconds=0.1),
            device="cpu",
            robot_anchor_pos_w=torch.zeros(2, 3),
            anchor_pos_w=torch.zeros(2, 3),
            robot_body_pos_w=torch.zeros(2, 2, 3),
            body_pos_w=torch.zeros(2, 2, 3),
            foot_indices=[0, 1],
            reference_contacts=torch.ones(2, 2, dtype=torch.bool),
            reference_contact_valid=torch.ones(2, 2, dtype=torch.bool),
        )
        terrain = TerrainContext(cmd)
        heights, normals, valid = terrain.query(torch.zeros(2, 3, 2))
        valid[1, 1] = False
        heights[1, 1] = torch.inf
        terrain.query = Mock(return_value=(heights, normals, valid))
        terrain._ray_error = Mock(return_value=FloatingPointError("invalid foot ray"))
        packet = terrain.update(defer_check=True)
        self.assertTrue(torch.isfinite(terrain.support_z).all())
        with self.assertRaisesRegex(FloatingPointError, "invalid foot ray"):
            terrain.validate_rays(*packet)
        for args in ({}, {"reset_ids": torch.tensor([1]), "defer_check": True}):
            with self.assertRaisesRegex(FloatingPointError, "invalid foot ray"):
                terrain.update(**args)

    def test_mesh_query_tuning_preserves_capacity_and_skips_other_backends(self):
        phase = SimpleNamespace(
            has_meshes=True,
            has_heightfields=False,
            tile_size_mesh_convex=256,
            num_tile_blocks=512,
            max_triangle_pairs=2500000,
        )
        backend = SimpleNamespace(_graph=None, _collision_pipeline=SimpleNamespace(narrow_phase=phase))
        native = SimpleNamespace(num_envs=4096, sim=SimpleNamespace())
        _tune_mesh_queries(native)
        native.sim.backend_manager = backend
        phase.has_heightfields = True
        _tune_mesh_queries(native)
        phase.has_heightfields = False
        backend._graph = object()
        _tune_mesh_queries(native)
        self.assertEqual((phase.tile_size_mesh_convex, phase.num_tile_blocks), (256, 512))
        backend._graph = None
        _tune_mesh_queries(native)
        self.assertEqual((phase.tile_size_mesh_convex, phase.num_tile_blocks), (32, 65536))
        self.assertEqual(phase.max_triangle_pairs, 2500000)

    def test_contact_thread_budget_is_optional_and_bounded(self):
        phase = SimpleNamespace(
            has_meshes=True,
            has_heightfields=False,
            num_tile_blocks=512,
            reduce_contacts=True,
            block_dim=128,
            mesh_triangle_block_dim=32,
        )
        backend = SimpleNamespace(_graph=None, _collision_pipeline=SimpleNamespace(narrow_phase=phase))
        native = SimpleNamespace(num_envs=4096, sim=SimpleNamespace(backend_manager=backend))

        def tune(enabled=True, threads=65536):
            phase.total_num_threads = threads
            phase.tile_size_mesh_convex = 256
            _tune_mesh_queries(native, tune_contacts=enabled)
            return phase.total_num_threads

        self.assertEqual(tune(False), 65536)
        self.assertEqual(tune(), 524288)
        self.assertEqual(tune(threads=1048576), 1048576)
        native.num_envs = 8192
        self.assertEqual(tune(), 524288)
        native.num_envs = 256
        self.assertEqual(tune(), 65536)
        native.num_envs = 4096
        backend._graph = object()
        self.assertEqual(tune(), 65536)
        backend._graph = None
        phase.reduce_contacts = False
        self.assertEqual(tune(), 65536)
        phase.reduce_contacts = True
        del phase.mesh_triangle_block_dim
        self.assertEqual(tune(), 65536)

    def test_rollout_noise_matches_original_draws(self):
        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            obs, prop = {"q": 29, "pos": 3}, {"gyro": 3, "previous": 29}
            mdp = SimpleNamespace(
                default_q=torch.zeros(29, device=device),
                observation_terms={k: SimpleNamespace(noise=None if k == "previous" else 1) for k in (*obs, *prop)},
                observation_widths=obs,
                proprio_widths=prop,
            )
            a = torch.Generator(device=device).manual_seed(81)
            b = torch.Generator(device=device).manual_seed(81)
            history, reference = PGMTMDP.draw_rollout_noise(mdp, 127, 8, a)
            self.assertEqual(set(history), {"gyro"})
            self.assertEqual(set(reference), set(obs))
            for step in range(9):
                if step:
                    expected = torch.rand((127, 3), device=device, generator=b)
                    self.assertTrue(torch.equal(history["gyro"][step - 1], expected))
                for name, width in obs.items():
                    expected = torch.rand((127, width), device=device, generator=b)
                    self.assertTrue(torch.equal(reference[name][step], expected))
            self.assertTrue(torch.equal(a.get_state(), b.get_state()))

    def test_lafan_batched_frames_match_amass_for_resets_and_padded_windows(self):
        from instinctlab.motion_reference.motion_files.amass_motion import AmassMotion
        from instinctlab.motion_reference.motion_reference_data import MotionReferenceData, MotionSequence
        from instinctlab.tasks.shadowing.pgmt.mdp.motion import LafanNamedMotion

        for device in ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]:
            motion = LafanNamedMotion.__new__(LafanNamedMotion)
            motion.assigned_env_slice = slice(1, 6)
            motion.buffer_device = motion.output_device = torch.device(device)
            motion._assigned_env_motion_selection = torch.tensor([0, 1, 1, 0, 1], device=device)
            motion._motion_buffer_start_time_s = torch.tensor([0, 0.04, 0.06, 0.08, 0.2], device=device)
            bank = MotionSequence.make_emtpy_concat_batch([7, 17], 3, 2, device=device)
            motion._all_motion_sequences = bank
            bank.framerate.fill_(50)
            bank.buffer_length.copy_(torch.tensor([7, 17], device=device))
            for key in bank.attrs_with_frame_dim:
                getattr(bank, key)._concatenated_tensor.normal_()
            origins = torch.randn(7, 3, device=device)
            for width in (1, 11):
                original, current = (MotionReferenceData.make_empty(7, width, 3, 2, device=device) for _ in range(2))
                masks = [name for name in vars(original) if name.endswith("_mask")]
                for data in (original, current):
                    for name in masks:
                        getattr(data, name).torch.fill_(False)
                for selection in ([4, 2, 1, 5], [3, 1], []):
                    ids = torch.tensor(selection, dtype=torch.long, device=device)
                    time = (torch.arange(width, device=device) / 50).expand(len(ids), -1)
                    AmassMotion.fill_motion_data(motion, ids, time, origins, original)
                    motion.fill_motion_data(ids, time, origins, current)
                    for name in (*bank.attrs_with_frame_dim, *masks, "validity"):
                        a, b = (getattr(data, name).torch for data in (original, current))
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_reference_reset_only_writes_requested_rows(self):
        from dataclasses import fields

        from instinctlab.motion_reference.motion_reference_data import MotionReferenceData

        for device in ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]:
            data = MotionReferenceData.make_empty(7, 11, 3, 2, device=device)
            for ids in (
                torch.tensor([2, 0, 6], device=device),
                torch.tensor([1, 4, 5], dtype=torch.int32, device=device),
                torch.empty(0, device=device, dtype=torch.long),
                torch.arange(7, device=device) % 3 == 0,
                slice(None),
            ):
                expected = {}
                for field in fields(data):
                    array = getattr(data, field.name)
                    if not hasattr(array, "torch"):
                        continue
                    x = array.torch
                    x.fill_(False if field.name.endswith("_mask") else 3)
                    before = x.clone()
                    before[ids] = -1 if field.name == "time_to_target_frame" else int(field.name.endswith("_mask"))
                    if "quat" in field.name:
                        before[ids, ..., 3] = 1
                    expected[field.name] = before
                data.reset(ids)
                for name, tensor in expected.items():
                    self.assertTrue(torch.equal(getattr(data, name).torch, tensor), name)

    @unittest.skipUnless(torch.cuda.is_available(), "cuDNN comparison requires a GPU")
    def test_static_heightfield_keeps_bilinear_values_and_xy_derivatives(self):
        from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField

        raster = torch.randn(61, 81, device="cuda") * 0.2
        raster[:20, :30] = 0.2
        field = HeightField(raster, (0.0, 0.0), 0.05)
        xy = torch.rand(97, 187, 2, device="cuda") * 4 - 0.02
        xy[0, :4] = xy.new_tensor([[0, 0], [4, 3], [1.5, 0.99], [-0.01, 0.12]])
        xy.requires_grad_()
        grid = 2 * (xy - field.origin) / field.extent - 1
        original = torch.nn.functional.grid_sample(
            field.heights, grid.reshape(1, 1, -1, 2), padding_mode="zeros", align_corners=True
        ).reshape(xy.shape[:-1])
        current, mask = field.query(xy)
        self.assertTrue(torch.equal(mask, (grid.abs() <= 1).all(-1)))
        self.assertTrue(torch.equal(current, original))
        weights = torch.rand_like(current)
        a, b = (torch.autograd.grad(value, xy, weights)[0] for value in (current, original))
        torch.testing.assert_close(a, b, rtol=3e-5, atol=6e-6)
        self.assertGreater(float(a.abs().amax()), 0)

        # Exercise fake dispatch, AOT forward and registered coordinate-only backward.
        compiled = torch.compile(field.query, backend="aot_eager", fullgraph=True)
        values, valid = compiled(xy)
        self.assertTrue(torch.equal(valid, mask))
        self.assertTrue(torch.equal(values, current))
        grad = torch.autograd.grad(values, xy, weights)[0]
        torch.testing.assert_close(grad, a, rtol=0, atol=0)

    def test_compact_binary_contacts_keep_float_targets_and_sampling_masks(self):
        replay = PGMTReplayBuffer(5, 2)
        replay.store_diagnostics = False
        ids = torch.arange(4)
        for step in range(7):
            label = ((ids[:, None] + torch.arange(3) + step) % 2).float()
            replay.insert(dict(state=label, done=ids == step, contact=label.bool(), next_contact=~label.bool()))
        self.assertEqual(replay.data["next_contact"].dtype, torch.bool)
        selected = replay.sequences(ids, 3, None, history=False, ages=torch.zeros_like(ids))
        self.assertEqual(selected["next_contact"].dtype, torch.float32)
        torch.testing.assert_close(selected["contact"], selected["state"], rtol=0, atol=0)
        torch.testing.assert_close(selected["next_contact"], 1 - selected["state"], rtol=0, atol=0)

    def test_compact_replay_preserves_fractional_labels(self):
        replay = PGMTReplayBuffer(5, 2)
        replay.store_diagnostics = False
        label = torch.tensor([[0.0, 0.125, 0.75, 1.0]])
        replay.insert(dict(state=label, done=torch.tensor([False]), contact=label, next_contact=label))
        ids = torch.zeros(1, dtype=torch.long)
        sample = replay.sequences(ids, 1, None, history=False, ages=ids)
        torch.testing.assert_close(sample["next_contact"][:, 0], label, rtol=0, atol=0)

    def test_new_precision_switches_preserve_default_checkpoint_schema(self):
        from instinctlab.tasks.shadowing.pgmt.supermimic.config import ExecutionCfg, SuperMimicCfg
        from instinctlab.tasks.shadowing.pgmt.supermimic.runners.pgmt_checkpoint import contract

        runner = SimpleNamespace(
            train_cfg=dict(
                policy={}, foot_contact={}, analytic_foot={}, flat_warmup_updates=2000, termination_softness={}
            ),
            checkpoint_extra_contract=lambda: {},
            env=SimpleNamespace(num_envs=4096, unwrapped=SimpleNamespace(cfg=SimpleNamespace())),
            command=SimpleNamespace(sampling_contract={}),
            rewards=SimpleNamespace(contract={}),
        )
        flags = ("wm_bf16", "wm_reduce_bf16", "actor_bf16", "critic_bf16")
        for enabled in (None, *flags):
            execution = ExecutionCfg(**({enabled: True} if enabled else {}))
            runner.options = SuperMimicCfg(execution=execution)
            saved = contract(runner)
            for key in flags:
                self.assertNotIn(key, saved["options"]["execution"])
                self.assertEqual(saved.get(key, False), key == enabled)
            self.assertFalse(saved["options"]["execution"]["bf16"])

    @unittest.skipUnless(torch.cuda.is_available(), "Autocast check needs CUDA")
    def test_height187_mixed_precision_is_independent_and_keeps_float_targets(self):
        from instinctlab.tasks.shadowing.pgmt.models.restored_cnn import CnnActor
        from instinctlab.tasks.shadowing.pgmt.supermimic.config import ExecutionCfg
        from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import PGMTPolicy, Value

        for actor_amp, critic_amp in ((False, False), (True, False), (False, True), (True, True)):
            options = ExecutionCfg(actor_bf16=actor_amp, critic_bf16=critic_amp, actor_recompute=False)
            policy = PGMTPolicy(CnnActor().cuda(), torch.nn.Identity(), options)
            value = Value(29, (64, 32), bf16=critic_amp).cuda()
            seen = {}

            def record(name):
                def save(module, args, output):
                    seen[name] = output.dtype

                return save

            policy.network.decoder[0].register_forward_hook(record("actor"))
            policy.network.decoder[-1].register_forward_hook(record("action"))
            value.network[0].register_forward_hook(record("critic"))
            value.network[-1].register_forward_hook(record("head"))
            actions = policy(torch.randn(32, 1865, device="cuda"))
            self.assertEqual(actions.dtype, torch.float32)
            prediction = value(actions)
            self.assertEqual(prediction.dtype, torch.float32)
            self.assertEqual(seen["actor"], torch.bfloat16 if actor_amp else torch.float32)
            self.assertEqual(seen["critic"], torch.bfloat16 if critic_amp else torch.float32)
            self.assertEqual(seen["head"], torch.float32)
            self.assertEqual(seen["action"], torch.float32)
            (actions.square().sum() + prediction.sum()).backward()
            for p in (*policy.parameters(), *value.parameters()):
                self.assertEqual(p.dtype, torch.float32)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_batched_wm_sampling_preserves_rng_holdout_masks_and_wrap(self):
        from itertools import product

        from instinctlab.tasks.shadowing.pgmt.supermimic.config import WorldModelLearnerCfg

        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device, holdout in product(devices, (True, False)):
            cfg = WorldModelLearnerCfg(horizon=4, holdout_stride=3, batch_size=19, num_batches=5, wm_holdout=holdout)
            learner = PGMTWorldModelLearner.__new__(PGMTWorldModelLearner)
            learner.cfg = cfg
            replay = PGMTReplayBuffer(7, 2)
            ids = torch.arange(11, device=device)
            for step in range(14):
                record = {key: (step * 100 + ids[:, None]).float() for key in learner.training_fields}
                record["done"] = (step + ids) % 4 == 0
                with torch.inference_mode():
                    replay.insert(record)
                if step not in (3, 6, 11, 13):
                    continue
                a = torch.Generator(device=device).manual_seed(47)
                b = torch.Generator(device=device).manual_seed(47)
                original = torch.stack(
                    [
                        TensorDict(learner.sample(replay, ids, a, fields=learner.training_fields), batch_size=[])
                        for _ in range(cfg.num_batches)
                    ]
                )
                new = learner.training_batches(replay, ids, b)
                self.assertEqual(new.batch_size, original.batch_size)
                self.assertEqual(set(new.keys()), set(original.keys()))
                for k in new.keys():
                    torch.testing.assert_close(new[k], original[k], rtol=0, atol=0)
                self.assertTrue(torch.equal(a.get_state(), b.get_state()))
                self.assertEqual((new["env_id"] % cfg.holdout_stride == 0).any().item(), not holdout)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph requires a GPU")
    def test_collection_graph_reads_current_state_and_ids(self):
        class Rewards:
            offsets = torch.arange(16, device="cuda", dtype=torch.float32)

            def bodies(self, state, ids):
                return state.square(), state + self.offsets[ids, None]

        rewards = Rewards()
        captured = CollectionGraph(rewards.bodies, 2)
        with torch.inference_mode():
            for step in range(6):
                ids = torch.arange(16, device="cuda").roll(step)
                state = torch.arange(64, device="cuda").reshape(16, 4).float() + step
                torch.testing.assert_close(captured(state, ids), rewards.bodies(state, ids), rtol=0, atol=0)
        self.assertIsNotNone(captured.graph)
