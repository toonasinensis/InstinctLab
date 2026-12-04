import torch
from types import SimpleNamespace

from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField
from instinctlab.tasks.shadowing.pgmt.selection import TERRAIN_FAMILIES
from instinctlab.tasks.shadowing.pgmt.supermimic.actor_elevation_map import ActorElevationMap
from instinctlab.tasks.shadowing.pgmt.supermimic.actor_height_scan import ActorHeightScan
from instinctlab.tasks.shadowing.pgmt.supermimic.envs.pgmt_world_model_env import PGMTWorldModelEnv


def test_actor_scan_zeroing_is_flat_only_and_stays_fixed_until_reset():
    sampler = ActorHeightScan(10, 0.02, slice(1, 3), flat_zero_probability=0.5)
    family = torch.tensor([0] * 128 + [1, 2, 3, 4] * 32)
    reset = torch.zeros_like(family)
    generator = torch.Generator().manual_seed(42)
    selected = sampler.flat_zero_mask(None, family, reset, generator)
    assert 40 < selected.sum() < 88
    assert not selected[128:].any()
    held = sampler.flat_zero_mask(selected, family, reset + 1, generator)
    torch.testing.assert_close(held, selected)
    resampled = sampler.flat_zero_mask(held, family, reset, generator)
    assert not torch.equal(resampled, selected)
    refresh = torch.ones(len(family), 3)
    observation = sampler.observation(refresh, refresh[:, 1:], selected)
    torch.testing.assert_close(observation[:, 0], refresh[:, 0])
    assert not observation[selected, 1:].any()
    torch.testing.assert_close(observation[~selected, 1:], refresh[~selected, 1:])


def test_actor_height_scan_offsets_hold_noisy_samples_until_the_next_refresh():
    scan = ActorHeightScan(10, 0.02, slice(1, 3), noise_std_m=0.02, random_phase=True)
    phase = torch.tensor([1, 3])
    generator = torch.Generator().manual_seed(42)
    previous = torch.zeros(2, 2)
    for step in range(7):
        current = scan.add_noise(torch.full_like(previous, step / 2), scan.draw_noise(previous.shape, "cpu", generator))
        held = scan.hold(previous, current, torch.full_like(phase, step), phase)
        for row, offset in enumerate(phase.tolist()):
            torch.testing.assert_close(held[row], current[row] if step in (0, offset, offset + 5) else previous[row])
        assert not torch.equal(current, torch.full_like(current, step / 2))
        previous = held


def test_actor_height_scan_holds_across_steps_and_refreshes_on_reset():
    sampler = ActorHeightScan(10, 0.02, slice(1, 2))
    held = torch.zeros(2, 1)
    for first_step in range(6):
        episode_step = torch.tensor([first_step, (first_step + 2) % 4])
        fresh = torch.full_like(held, first_step + 10)
        held = sampler.hold(held, fresh, episode_step)
        expected = ([10, 0], [10, 0], [10, 12], [10, 12], [10, 12], [15, 12])[first_step]
        torch.testing.assert_close(held[:, 0], torch.tensor(expected, dtype=held.dtype))


def test_elevation_map_reconstructs_seeded_yaw_tilt_noise_and_repeat():
    axis = torch.linspace(-3, 3, 61)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    field = HeightField(x + 0.5 * y, (-3, -3), 0.1, dict(size=(2.0, 1.0), spacing=0.5, offset=(0.3, 0.0)))
    mdp = SimpleNamespace(heightfield=field, process_observation=lambda height, name: height)
    cfg = dict(
        vertical_offset_m=0.03,
        vertical_noise_m=0.03,
        roll_pitch_tilt_m=0.03,
        yaw_rotation_rad=0.2,
        repeat_probability=0.2,
    )
    randomization = ActorElevationMap(mdp, cfg, False)
    count = 256
    seed = randomization.draw_seed((count,), "cpu", torch.Generator().manual_seed(42))
    pose = torch.zeros(count, 5)
    pose[:, 4] = seed
    pose.requires_grad_()
    offset = torch.linspace(-0.03, 0.03, count)
    height, valid = randomization.sample(pose, offset)
    assert valid.all()
    values = 2 * randomization.uniform(seed[:, None], randomization.channels) - 1
    dx, dy = field.local_xy.unbind(-1)
    yaw = values[:, 0:1] * 0.2
    clean = yaw.cos() * dx - yaw.sin() * dy + 0.5 * (yaw.sin() * dx + yaw.cos() * dy)
    tilt = 0.03 * (values[:, 1:2] * ((dx - 0.3) / 1.0) + values[:, 2:3] * (dy / 0.5))
    torch.testing.assert_close(height, clean + offset[:, None] + tilt + 0.03 * values[:, 3:])
    height[:, 0].sum().backward()
    torch.testing.assert_close(pose.grad[:, :3], torch.tensor([1.0, 0.5, -1.0]).expand(count, -1))
    accept = randomization.accept(seed)
    assert 0.72 < accept.float().mean() < 0.88
    sampler = ActorHeightScan(10, 0.02, slice(1, 2))
    previous = torch.zeros_like(height)
    step = torch.full_like(seed, 5)
    torch.testing.assert_close(sampler.hold(previous, height, step, accept=accept)[~accept], previous[~accept])
    torch.testing.assert_close(sampler.hold(previous, height, step * 0, accept=accept), height)


def test_standing_map_noise_clips_only_outside_the_protected_foot_regions():
    field = HeightField(torch.zeros(61, 61), (-3, -3), 0.1, dict(size=(2.0, 2.0), spacing=0.1, offset=(0.0, 0.0)))
    mdp = SimpleNamespace(heightfield=field, process_observation=lambda height, name: height)
    cfg = dict(
        vertical_offset_m=0.0,
        vertical_noise_m=0.03,
        roll_pitch_tilt_m=0.0,
        yaw_rotation_rad=0.0,
        repeat_probability=0.0,
        standing_noise_m=6.5,
        standing_foot_radius_m=0.26,
    )
    elevation = ActorElevationMap(mdp, cfg, False)
    pose = torch.tensor([[0, 0, 0.8, torch.pi / 2, 42, 0, -0.2, 0, 0.2, 0]]).repeat(2, 1)
    pose[1, 5] = 1
    height, valid = elevation.sample(pose, torch.zeros(2))
    x, y = field.local_xy.unbind(-1)
    protected = ((-y.abs() + 0.2).square() + x.square()) <= 0.26**2
    assert valid.all()
    assert protected.any() and (~protected).any()
    torch.testing.assert_close(height[0, protected], height[1, protected], rtol=0, atol=0)
    assert (height[0].abs() < 1).all()
    assert (height[1, ~protected] == -5).any()
    assert (height[1, ~protected] == 5).any()
    assert (height[1].abs() <= 5).all()
    replay, _ = elevation.sample(pose[1:].clone(), torch.zeros(1))
    torch.testing.assert_close(replay[0], height[1], rtol=0, atol=0)


def test_lateral_map_noise_preserves_center_and_survives_flat_zeroing():
    field = HeightField(torch.zeros(61, 61), (-3, -3), 0.1, dict(size=(1.6, 1.0), spacing=0.1, offset=(0.4, 0.0)))
    mdp = SimpleNamespace(heightfield=field, process_observation=lambda height, name: height)
    cfg = dict(
        vertical_offset_m=0.0,
        vertical_noise_m=0.0,
        roll_pitch_tilt_m=0.0,
        yaw_rotation_rad=0.0,
        repeat_probability=0.0,
        side_noise_m=6.5,
        center_half_width_m=0.20,
    )
    elevation = ActorElevationMap(mdp, cfg, False)
    pose = torch.tensor([[0.0, 0.0, 0.8, 0.0, 42], [0.0, 0.0, 0.8, 1.0, 84]])
    height, valid = elevation.sample(pose, torch.zeros(2))
    sides = elevation.side_mask.reshape(17, 11)
    assert sides[0].tolist() == [True] * 3 + [False] * 5 + [True] * 3
    assert torch.equal(sides, sides[:1].expand_as(sides))
    sides = sides.flatten()
    assert valid.all()
    torch.testing.assert_close(height[:, ~sides], torch.full_like(height[:, ~sides], -0.8))
    assert (height[:, sides] == -5).any() and (height[:, sides] == 5).any()
    sampler = ActorHeightScan(10, 0.02, slice(0, 187))
    masked = sampler.observation(height, height, torch.tensor([True, False]), sides)
    assert not masked[0, ~sides].any()
    torch.testing.assert_close(masked[0, sides], height[0, sides])
    torch.testing.assert_close(masked[1], height[1])


def test_flat_map_noise_reaches_every_scan_point_on_flat_terrain():
    field = HeightField(torch.zeros(61, 61), (-3, -3), 0.1, dict(size=(1.6, 1.0), spacing=0.1, offset=(0.4, 0.0)))
    mdp = SimpleNamespace(
        heightfield=field,
        process_observation=lambda height, name: height,
        state_layout={"position": slice(0, 3), "rotation": slice(3, 7)},
    )
    cfg = dict(
        vertical_offset_m=0.0,
        vertical_noise_m=0.0,
        roll_pitch_tilt_m=0.0,
        yaw_rotation_rad=0.0,
        repeat_probability=0.0,
        flat_noise_m=6.5,
    )
    elevation = ActorElevationMap(mdp, cfg, False)
    state = torch.tensor([[0, 0, 0.8, 0, 0, 0, 1]]).repeat(2, 1)
    family = torch.tensor([TERRAIN_FAMILIES["flat"], TERRAIN_FAMILIES["stairs_up"]])
    pose = elevation.capture_pose(state, torch.tensor([42, 42]), torch.tensor([0, 1]), family)
    height, valid = elevation.sample(pose, torch.zeros(2))
    assert valid.all()
    assert (height[0] != height[1]).all()
    assert (height[0] == -5).any() and (height[0] == 5).any()
    torch.testing.assert_close(height[1], torch.full_like(height[1], -0.8))
    sampler = ActorHeightScan(10, 0.02, slice(0, 187))
    torch.testing.assert_close(
        sampler.observation(height, height, torch.tensor([True, False]), elevation.keep_cells), height
    )


def test_actor_scan_delivers_each_frame_after_its_delay_and_flushes_on_reset():
    sampler = ActorHeightScan(10, 0.02, slice(1, 2), delay_range_ms=(80, 120))
    draws = sampler.draw_delay((100,), "cpu", torch.Generator().manual_seed(42))
    assert set(draws.tolist()) == {4, 5, 6}
    state = None
    first = torch.tensor([[1.0], [21.0]], requires_grad=True)
    for step in range(17):
        episode_step = torch.tensor([step, step if step < 12 else step - 12])
        frame = first if step == 0 else first.detach() + step
        delay = torch.tensor([6 if step == 0 else 4 if step == 5 else 5, 6], dtype=torch.int32)
        state = sampler.advance_delay(state, frame, episode_step, delay)
        expected_first = 0 if step < 6 else 1 if step < 9 else 6 if step < 15 else 11
        expected_second = 21 if 6 <= step < 11 else 26 if step == 11 else 0
        torch.testing.assert_close(state[0][:, 0, 0], torch.tensor([expected_first, expected_second]).float())
        if step == 6:
            state[0][:, 0].sum().backward()
            torch.testing.assert_close(first.grad, torch.ones_like(first))


def test_imagined_actor_uses_replay_phase_and_critic_keeps_the_fresh_scan():
    env = PGMTWorldModelEnv.__new__(PGMTWorldModelEnv)
    env.actor_height_scan = ActorHeightScan(10, 0.02, slice(1, 2))
    env.mdp = SimpleNamespace(
        heightfield=SimpleNamespace(local=lambda position, yaw: (position[:, :1], torch.ones(2, dtype=torch.bool))),
        process_observation=lambda scan, name: scan,
    )
    current = torch.tensor([[101.0, 5.0], [201.0, 10.0]])
    env.features_forward = lambda *args: (current, current, torch.ones(2, dtype=torch.bool))
    from tensordict import TensorDict

    rows = dict(
        state=torch.zeros(2, 1, 3),
        history=torch.zeros(2, 1, 3),
        support=torch.zeros(2, 1),
        previous_action=torch.zeros(2, 1, 1),
        episode_step=torch.tensor([[4], [0]]),
        actor_scan_pose=torch.tensor([[[2.0, 0.0, 0.0, 0.0]], [[7.0, 0.0, 0.0, 0.0]]]),
        env_id=torch.arange(2),
    )
    noise = torch.zeros(1, 2, 1)
    inputs = TensorDict(
        dict(
            data=TensorDict(rows, batch_size=[]),
            **{
                name: TensorDict(dict(k=noise), batch_size=[1, 2])
                for name in ("contexts", "proprio_noise", "observation_noise")
            }
        ),
        batch_size=[],
    )
    env._on_reset(inputs)
    observed = env.get_observations()
    torch.testing.assert_close(observed["actor"], torch.tensor([[101.0, 2.0], [201.0, 10.0]]))
    torch.testing.assert_close(observed["critic"], current)
    env.observation = fresh = torch.tensor([[102.0, 6.0], [202.0, 11.0]], requires_grad=True)
    env.feature_rows.append(fresh)
    env._compute_commands()
    observed = env.get_observations()
    torch.testing.assert_close(observed["actor"], torch.tensor([[102.0, 6.0], [202.0, 10.0]]))
    torch.testing.assert_close(observed["critic"], fresh)
    torch.testing.assert_close(env.observation, fresh)
    observed["actor"][:, 1].sum().backward()
    torch.testing.assert_close(fresh.grad, torch.tensor([[0.0, 1.0], [0.0, 0.0]]))

    env.actor_height_scan = ActorHeightScan(10, 0.02, slice(1, 2), flat_zero_probability=0.5)
    inputs["data", "actor_scan_zero_mask"] = torch.tensor([[True], [False]])
    env._on_reset(inputs)
    observed = env.get_observations()
    torch.testing.assert_close(observed["actor"], torch.tensor([[101.0, 0.0], [201.0, 10.0]]))
    torch.testing.assert_close(observed["critic"], current)

    env.actor_height_scan = ActorHeightScan(10, 0.02, slice(1, 2), delay_range_ms=(80, 120))
    env.mdp.heightfield.local = lambda position, yaw: (position[:, :1], torch.ones(len(position), dtype=torch.bool))
    poses = torch.zeros(2, 1, 3, 4)
    poses[:, 0, :, 0] = torch.tensor([[0.0, 3.0, 2.0], [0.0, 7.0, 0.0]])
    inputs["data", "episode_step"] = torch.tensor([[5], [0]])
    inputs["data", "actor_scan_delay_poses"] = poses
    inputs["data", "actor_scan_arrivals"] = torch.tensor([[[-1, 9, 6]], [[-1, 6, -1]]], dtype=torch.int32)
    inputs["actor_scan_rollout_delay"] = torch.tensor([[6, 4]], dtype=torch.int32)
    env._on_reset(inputs)
    torch.testing.assert_close(env.get_observations()["actor"], torch.tensor([[101.0, 0.0], [201.0, 0.0]]))
    env.observation = fresh
    env.feature_rows.append(fresh)
    env._compute_commands()
    observed = env.get_observations()
    torch.testing.assert_close(observed["actor"], torch.tensor([[102.0, 2.0], [202.0, 0.0]]))
    torch.testing.assert_close(observed["critic"], fresh)
