import torch
from types import SimpleNamespace

from instinctlab.tasks.shadowing.pgmt.mdp.terrain_context import TerrainContext
from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_replay_buffer import PGMTReplayBuffer


def test_terrain_ray_miss_is_per_env_and_keeps_finite_support(capsys):
    env = SimpleNamespace(
        num_envs=3,
        common_step_counter=16,
        step_dt=0.02,
        scene=SimpleNamespace(terrain=SimpleNamespace(cfg=SimpleNamespace(terrain_type="plane"))),
    )
    anchors = torch.tensor([[0.0, 0.0, 1.0], [2.0, 3.0, 1.0], [4.0, 5.0, 1.0]])
    feet = anchors[:, None, :].repeat(1, 2, 1)
    feet[:, 0, 1] += 0.5
    command = SimpleNamespace(
        env=env,
        device="cpu",
        cfg=SimpleNamespace(support_filter_seconds=0.1, foot_body_names=("left_foot", "right_foot")),
        robot_anchor_pos_w=anchors,
        robot_body_pos_w=feet,
        anchor_pos_w=anchors,
        body_pos_w=feet,
        foot_ids=[0, 1],
        reference_contacts=torch.ones(3, 2, dtype=torch.bool),
        reference_contact_valid=torch.ones(3, 2, dtype=torch.bool),
    )
    terrain = TerrainContext(command)
    terrain.support_z[:] = 3.0
    failed_rays = torch.tensor([[False, False, False], [True, True, False], [False, False, False]])

    def query(xy):
        height = xy.new_full(xy.shape[:-1], 2.0).masked_fill(failed_rays, torch.inf)
        normal = xy.new_full((*xy.shape[:-1], 3), 1.0).masked_fill(failed_rays[..., None], torch.inf)
        return height, normal, ~failed_rays

    terrain.query = query
    terrain.update()
    assert terrain.ray_miss_ids.tolist() == [1]
    assert terrain.ray_missed.tolist() == [False, True, False]
    torch.testing.assert_close(terrain.support_z, torch.tensor([2.0, 3.0, 2.0]))
    assert torch.isfinite(terrain.foot_normal).all() and torch.isfinite(terrain.foot_height).all()
    log = capsys.readouterr().out
    assert "env_id=1 ray=root world_xy=[2.0, 3.0]" in log
    assert "env_id=1 ray=left_foot world_xy=[2.0, 3.5]" in log
    assert log.count("terrain ray miss") == 2

    failed_rays.zero_()
    terrain.update(reset_ids=torch.tensor([1]))
    assert terrain.ray_miss_ids is None
    assert not terrain.ray_missed.any()
    torch.testing.assert_close(terrain.support_z, torch.full((3,), 2.0))


def test_replay_skips_only_the_bad_terminal_transition():
    replay = PGMTReplayBuffer(capacity=4, history_length=2)
    for step in range(3):
        replay.insert(
            dict(
                state=torch.zeros(2, 1),
                done=torch.tensor([step == 1, step == 1]),
                terrain_ray_missed=torch.tensor([step == 1, False]),
            )
        )
    data = replay.sequences(torch.arange(2), 3, None, history=False, ages=torch.zeros(2, dtype=torch.long))
    torch.testing.assert_close(data["mask"], torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]))
