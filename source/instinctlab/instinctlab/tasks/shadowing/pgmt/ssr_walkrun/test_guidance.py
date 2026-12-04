"""Pure tensor contracts; execute in the pinned compute-server environment."""

import torch
from types import SimpleNamespace

from instinctlab.tasks.shadowing.pgmt.heightfield import HeightField

from .config import WALK_RUN, G1PGMTHeightLafanBoxEnvCfg, WalkRunEnvCfg
from .guidance import OnlineFootholdGuidance
from .labels import first_contact_labels
from .model import ContactPredictor, PredictorCfg


def guidance():
    device = torch.device("cuda:0")
    height = torch.zeros(41, 41, device=device)
    height[:, 21:] = -0.2
    field = HeightField(height, (0.0, 0.0), 0.025)
    rewards = SimpleNamespace(command=SimpleNamespace(foot_ids=[0, 1]), heightfield=field, dt=0.02)
    grid = torch.tensor([[[-0.05, 0.0, 0.0], [0.0, 0.0, 0.0], [0.05, 0.0, 0.0]]], device=device).expand(2, -1, -1)
    cfg = dict(
        weight=0.25,
        gaussian_radius_cells=3,
        height_tolerance=0.02,
        reward_variance=0.0625,
        learning_rate=0.005,
        updates_per_refresh=4,
        batch_size=256,
        min_updates=4,
        max_validation_error=0.12,
    )
    g = OnlineFootholdGuidance(rewards, grid, cfg, 42)
    g.initialize(5, device)
    return g


def test_only_walk_run_references():
    assert len(WALK_RUN) == 16
    assert sum(n.startswith("walk") for n in WALK_RUN) == 12
    assert sum(n.startswith("run") for n in WALK_RUN) == 4
    cfg = WalkRunEnvCfg()
    assert tuple(cfg.scene.motion_reference.motion_buffers["LAFAN"].motion_names) == WALK_RUN
    assert G1PGMTHeightLafanBoxEnvCfg().scene.motion_reference.motion_buffers["LAFAN"].motion_names is None


def test_flat_to_terrain_reset_clears_only_the_extra_episode_accumulator():
    from unittest.mock import patch

    from .runner import PGMTSuperMimicRunner, SSRRunner

    runner = object.__new__(SSRRunner)
    runner.command = SimpleNamespace(flat_warmup_active=True)
    runner.logger = SimpleNamespace(ssr_episode=SimpleNamespace(running=torch.ones(2, 1)))
    with patch.object(
        PGMTSuperMimicRunner,
        "_finish_flat_warmup",
        side_effect=lambda: setattr(runner.command, "flat_warmup_active", False),
    ):
        runner._finish_flat_warmup()
    assert not runner.logger.ssr_episode.running.any()


def test_contact_labels_never_cross_reset_or_terminal_failure():
    p = torch.zeros(6, 2, 3)
    rotation = torch.eye(2).expand(6, 2, 2, 2)
    foot = torch.ones(6, 2, 2, 3)
    c0 = torch.zeros(6, 2, 2, dtype=torch.bool)
    c1 = c0.clone()
    c1[5] = True
    done = torch.zeros(6, 2, dtype=torch.bool)
    done[3, 0] = True
    done[5, 1] = True
    target, valid = first_contact_labels(p, rotation, foot, c0, c1, done, 10)
    assert not valid[:4, 0].any()
    assert not valid[:, 1].any()
    assert valid[4:, 0].all()
    assert (target[valid] == 1).all()


def test_gaussian_mean_and_uncertainty_receive_support_gradients():
    g = guidance()
    mean = torch.tensor([[[0.48, 0.4], [0.48, 0.6]]], device="cuda:0", requires_grad=True)
    std = torch.full((1, 2), 0.03, device="cuda:0", requires_grad=True)
    heading = torch.eye(3, device="cuda:0")[None]
    rho = g.expected_deficiency(mean, std, heading)
    rho.sum().backward()
    assert mean.grad.abs().sum() > 0 and torch.isfinite(mean.grad).all()
    assert std.grad.abs().sum() > 0 and torch.isfinite(std.grad).all()


def test_foot_selection_captures_cuda_graph_with_input_gradients():
    g = guidance()
    positions = torch.randn(4, 2, 3, device="cuda:0", requires_grad=True)
    rotations = torch.eye(3, device="cuda:0").expand(4, 2, 3, 3)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            g.centers((positions, rotations)).square().sum().backward()
            positions.grad.zero_()
    torch.cuda.current_stream().wait_stream(stream)
    positions.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        centers = g.centers((positions, rotations))
        centers.square().sum().backward()
    graph.replay()
    torch.cuda.synchronize()
    assert g.feet.device == positions.device
    assert positions.grad.abs().sum() > 0 and torch.isfinite(positions.grad).all()


def test_predictor_refreshes_on_real_data_then_freezes_for_actor():
    g = guidance()
    generator = torch.Generator(device="cuda:0").manual_seed(8)
    x = torch.randn(32, 16, 5, generator=generator, device="cuda:0")
    target = (x[..., :2] * 0.1)[..., None, :].expand(-1, -1, 2, -1)
    valid = torch.ones(32, 16, 2, device="cuda:0", dtype=torch.bool)
    holdout = torch.arange(16, device="cuda:0") % 8 == 0
    initial = [p.detach().clone() for p in g.model.parameters()]
    for _ in range(20):
        g.fit(x, target, valid, holdout, generator)
    assert g.updates == 80
    assert any(not torch.equal(a, b) for a, b in zip(initial, g.model.parameters()))
    assert all(not p.requires_grad and p.grad is None for p in g.model.parameters())
    probe = torch.randn(4, 5, device="cuda:0", requires_grad=True)
    before = [p.detach().clone() for p in g.model.parameters()]
    g.model(probe)[0].square().mean().backward()
    assert probe.grad.norm() > 0
    assert all(torch.equal(a, b) for a, b in zip(before, g.model.parameters()))
    assert all(p.grad is None for p in g.model.parameters())


def test_first_contact_gaussian_serialization(tmp_path):
    model = ContactPredictor(PredictorCfg(5))
    payload = model.payload({"data": "walk/run"})
    torch.save(payload, tmp_path / "model.pt")
    saved = torch.load(tmp_path / "model.pt", weights_only=True)
    clone = ContactPredictor(PredictorCfg(**saved["cfg"]))
    clone.load_state_dict(saved["model"], strict=True)
    x = torch.randn(3, 5)
    torch.testing.assert_close(clone(x)[0], model(x)[0])


def test_zero_weight_skips_ssr_graph_and_preserves_base_gradient():
    from .runner import SSRWorldModelEnv

    env = object.__new__(SSRWorldModelEnv)
    env.guidance = SimpleNamespace(cfg={"weight": 0.0})
    state = torch.randn(2, 4, 7, requires_grad=True)
    reward = state[:, :-1, 0].square()
    result = dict(rewards=reward, reward_means=torch.ones(3))
    # No ids, actions, contexts or FK are available: a zero-weight branch must not read them.
    actual = env.augment_trajectory(result, state, None)
    assert actual["rewards"] is reward
    torch.testing.assert_close(actual["reward_means"], torch.tensor([1.0, 1.0, 1.0, 0.0]))
    gradient = torch.autograd.grad(actual["rewards"].sum(), state)[0]
    torch.testing.assert_close(gradient[:, :-1, 0], 2 * state[:, :-1, 0])
