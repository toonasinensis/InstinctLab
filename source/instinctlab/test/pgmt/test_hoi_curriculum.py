"""Scratch HOI training contracts. No simulator, updates or submission."""

import shlex
import subprocess
import sys
import torch
from pathlib import Path
from types import SimpleNamespace

import pytest

from instinctlab.tasks.shadowing.pgmt.supermimic.perception import hoi_curriculum as hc
from instinctlab.tasks.shadowing.pgmt.supermimic.perception.hoi_depth import HOIDepth
from instinctlab.tasks.shadowing.pgmt.supermimic.runners.temporal_runner import TemporalRunner


def test_clock():
    for tick, rate, cap in [
        (0, 0, 15),
        (5000, 0, 15),
        (10000, 100, 22),
        (14999, 199, 29),
        (15000, 200, 30),
        (25000, 400, 45),
        (27500, 400, 45),
        (30000, 400, 45),
        (50000, 400, 45),
    ]:
        assert hc.schedule("r1-cl", tick) == hc.pack(min(tick, 5000), rate, cap)
    assert hc.schedule("r1", 0) == hc.pack(0, 400, 45)
    assert hc.schedule("r1-lite", 5000) == hc.pack(5000, 200, 45)


def test_scratch_mask_distribution():
    ids = torch.arange(65536, dtype=torch.int32)
    ep = torch.stack((ids % 4096, ids // 4096 * 50, ids * 0), 1)
    frame = ids % 50
    aug = HOIDepth("r1-cl", 42, 0, "cpu")
    ep[:, 2] = hc.schedule("r0-n", 5000)
    clean, keys = aug.parameters(ep, frame)
    for arm, tick, target, cap in [
        ("r0-n", 5000, 0, 0),
        ("r1-lite", 5000, 0.2, 45),
        ("r1", 0, 0.4, 45),
        ("r1-cl", 12000, 0.14, 25),
        ("r1-cl", 20000, 0.30, 37),
        ("r1-cl", 27000, 0.4, 45),
        ("r1-cl", 50000, 0.4, 45),
    ]:
        ep[:, 2] = hc.schedule(arm, tick)
        params, seeds = aug.parameters(ep, frame)
        assert torch.equal(keys, seeds)
        control = params[:, 12].bool()
        mask = params[:, 15] > 0
        assert abs(mask.float().mean() - target) < 0.009
        assert not control.any()
        assert not mask[control].any()
        assert params[:, 15].max() <= 1536 * cap // 100
        if tick:
            assert torch.equal(params[:, :13], clean[:, :13])
            assert abs((mask & (params[:, 11] == 0)).float().mean() - target * 0.2) < 0.006
        else:
            assert not params[:, :12].any()
        if target:
            assert params[mask, 15].min() >= 77
            assert abs((params[mask, 17] == 3).float().mean() - 0.4) < 0.025
            assert abs((params[mask, 17] == 1).float().mean() - 0.2) < 0.025


def test_full_strength_matches_legacy_without_control():
    ids = torch.arange(32768, dtype=torch.int32)
    ep = torch.stack((ids % 4096, ids // 4096 * 50, ids * 0), 1)
    for mode in ("r0-n", "r1-lite", "r1", "r1-cl"):
        aug = HOIDepth(mode, 42, 0, "cpu")
        ep[:, 2] = 2000
        legacy = aug.parameters(ep, ids % 50)[0]
        ep[:, 2] = hc.schedule(mode, 25000)
        assert torch.equal(legacy, aug.parameters(ep, ids % 50)[0])
    ctrl = HOIDepth("r1-ada", 42, 0, "cpu").parameters(ep, ids % 50)[0]
    assert abs(ctrl[:, 12].mean() - 0.2) < 0.01
    assert not ctrl[ctrl[:, 12].bool(), 15].any()


def test_compressed_cl():
    for i, tick in [(0, 0), (6, 5000), (18, 15000), (30, 25000), (60, 50000), (89, 50000)]:
        assert hc.clock("r1-cl", i, True) == tick
        assert hc.clock("r1-cl", i, False) == i
    assert hc.clock("r1", 0, True) == 50000


def adaptive():
    return hc.AdaptiveMask(torch.empty(2, 10, 2), 6, "cpu")


def test_ada_placement_and_terminal():
    ada = adaptive()
    record = dict(family=torch.tensor([0, 1, 1, 1, 1, 1]), level=torch.arange(6) * 0, motion=torch.arange(6) % 2)
    reset = torch.ones(6, dtype=torch.bool)
    assert ada.begin(reset, record, 4999) == hc.schedule("r0-n", 4999)
    assert not ada.valid.any()
    assert (ada.begin(reset, record, 5000) == hc.pack(5000, 100, 15)).all()
    ada.assign(torch.arange(6), reset, torch.tensor([True, False, False, False, True, True]))
    owner = ada.owner.clone()
    record["level"].fill_(9)
    ada.begin(~reset, record, 5250)
    assert torch.equal(ada.owner, owner)
    terms = {"time_out": torch.tensor([1, 0, 0, 1, 1, 0]), "motion_end": torch.tensor([0, 1, 0, 0, 0, 0])}
    manager = SimpleNamespace(get_term=terms.get, terminated=torch.tensor([0, 0, 1, 0, 0, 0]))
    terrain = SimpleNamespace(
        family=record["family"],
        outside=torch.tensor([0, 0, 0, 0, 1, 0]),
        off_platform_steps=torch.tensor([0, 9, 9, 0, 9, 9]),
    )
    ada.terminal(manager, SimpleNamespace(terrain=terrain, cfg=SimpleNamespace(curriculum_off_platform_steps=2)))
    # Final row has neither a normal timeout, clip end nor failure (e.g. stagger).
    assert ada.pending.sum(0).tolist() == [[2, 1], [3, 1]]


def test_ada_match_and_hysteresis():
    a = adaptive()
    # Unmatched raw averages have a large gap, but both arms have identical rates within each cell.
    a.pending[0] = torch.tensor([[640, 640], [64, 64]])
    a.pending[3] = torch.tensor([[64, 32], [640, 320]])
    # Different levels in a shared band must not match each other.
    a.pending[8, 0] = torch.tensor([500, 500])
    a.pending[10, 1] = torch.tensor([500, 0])
    a.pending[14] = torch.tensor([[200, 180], [400, 280]])
    a.pending[20] = torch.tensor([[150, 60], [150, 60]])
    a.pending[28] = torch.tensor([[150, 135], [150, 126]])
    a.owner[:] = torch.tensor([0, 6, 16, 28, 40, 56])
    a.valid.fill_(True)
    result = a.adjust()
    assert a.level.tolist() == [2, 1, 0, 1, 1, 1]
    assert result["HOI/ada_supported"] == 4
    assert a.valid.tolist() == [False, False, True, False, True, True]
    a.adjust()
    assert a.level[2] == 1 and not a.history[0].any()
    a.level[0] = 10
    a.pending[0].fill_(150)
    a.adjust()
    assert a.level[0] == 10


def test_ada_local_increment_resume(monkeypatch):
    a = adaptive()
    a.history[0].fill_(20)
    a.pending[0].fill_(10)
    b = adaptive()
    b.load_state_dict(a.state_dict())
    assert not b.valid.any()
    monkeypatch.setattr(hc.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(hc.dist, "all_reduce", lambda value: value.mul_(4))
    b.adjust()
    assert (b.history[0] == 55).all() and not b.pending.any()
    b.adjust()
    assert (b.history[0] == 41.25).all()
    with pytest.raises(ValueError):
        b.load_state_dict(a.state_dict() | dict(level=torch.tensor([3])))


def test_sources():
    runner = SimpleNamespace(hoi_scratch=True, train_cfg={})
    contract = {"hoi_protocol": {"source": "scratch"}}
    assert TemporalRunner.check_hoi_source(runner, {"contract": contract}, None, contract) == contract
    with pytest.raises(ValueError):
        TemporalRunner.check_hoi_source(runner, {"contract": {}}, None, contract)
    runner.hoi_scratch = False
    with pytest.raises(ValueError):
        TemporalRunner.check_hoi_source(runner, {"contract": contract}, None, contract)


def test_cli(tmp_path):
    script = Path(__file__).resolve().parents[4] / "scripts/pgmt/d0_matrix.py"
    cmd = [sys.executable, str(script), "T6-ONLINE", "--seed", "42", "--logroot", str(tmp_path), "--hoi"]
    for arm in ("r0-n", "r1-lite", "r1"):
        chosen = cmd + [arm, "--hoi-scratch"]
        long = shlex.split(subprocess.check_output(chosen + ["--stage", "long"], text=True))
        assert shlex.split(subprocess.check_output(cmd + [arm, "--stage", "long"], text=True)) == long
        assert "--resume" not in long and long[long.index("--max_iterations") + 1] == "50000"
        assert "agent.hoi_scratch=true" in long and "agent.depth.hoi=" + arm in long
        assert "agent.hoi_preflight=true" not in long
        first, second = (shlex.split(line) for line in subprocess.check_output(chosen, text=True).splitlines())
        assert first[first.index("--max_iterations") + 1] == "60" and "--resume" not in first
        assert second[second.index("--max_iterations") + 1] == "90"
        assert second[second.index("--checkpoint") + 1] == "model_60.pt"
        assert "agent.hoi_preflight=true" in first and "agent.hoi_preflight=true" in second
    plain = cmd[:-1]
    for stage in ("preflight", "long"):
        opts = ["--stage", stage]
        expected = subprocess.check_output(cmd + ["r1-lite", "--hoi-scratch"] + opts)
        for flags in ([], ["--hoi-scratch"]):
            assert subprocess.check_output(plain + flags + opts) == expected
        legacy = subprocess.check_output(plain + ["--no-hoi"] + opts)
        assert b"agent.depth.hoi=" not in legacy and b"agent.hoi_scratch" not in legacy
    for flags in (["--no-hoi", "--hoi-scratch"], ["--no-hoi", "--hoi", "r1"]):
        assert subprocess.run(plain + flags, capture_output=True).returncode != 0
    for bad in (["r1-cl", "--hoi-scratch"], ["r0", "--hoi-scratch"], ["r1-ada", "--hoi-scratch"]):
        assert subprocess.run(cmd + bad, capture_output=True).returncode != 0
    assert not list(tmp_path.iterdir())


def test_scratch_preflight_verifier(tmp_path, monkeypatch):
    import runpy

    script = Path(__file__).resolve().parents[4] / "scripts/pgmt/d0_matrix.py"
    verify = runpy.run_path(str(script))["verify_hoi_resume"]

    def snap(tick):
        contract = dict(depth=dict(hoi="r1-lite"), hoi_protocol=dict(version=3, source="scratch", preflight=True))
        ranks = [{} for _ in range(4)]
        state = dict(
            iteration=tick,
            contract=contract,
            rank_states=ranks,
            collection_steps=tick * 3,
            learner_round=tick,
            policy=dict(actor={}, value={}),
            world_model=dict(model={}),
            normalizers={},
        )
        return dict(supermimic=state, depth=dict(version=tick, online={}))

    for start, stop in ((0, 60), (60, 90)):
        data = {tmp_path / "train" / "initial.pt": snap(start), tmp_path / "train" / f"model_{stop}.pt": snap(stop)}
        cmd = ["agent.hoi_scratch=true"]
        if start:
            cmd += ["--resume", "--load_run", str(tmp_path), "--checkpoint", "model_60.pt"]
            data[tmp_path / "model_60.pt"] = snap(start)
        monkeypatch.setattr(torch, "load", lambda key, **kwargs: data[key])
        metrics = {
            "HOI/nominal": 0.8,
            "HOI/imagined_nominal": 0.8,
            "HOI/mask": 0.2,
            "HOI/imagined_mask": 0.2,
            "HOI/mask_only": 0.04,
            "HOI/imagined_area": 0.04,
            "HOI/effective_area": 0.04,
        }
        rows = [dict(actor_updates=i, metrics=metrics) for i in range(start, stop + 1)]
        verify(cmd, tmp_path, stop, rows)
        metrics["HOI/imagined_mask"] = 0.0
        with pytest.raises(RuntimeError, match="Unexpected imagined_mask"):
            verify(cmd, tmp_path, stop, rows)
        if start:
            data[tmp_path / "model_60.pt"]["supermimic"]["collection_steps"] += 1
            with pytest.raises(RuntimeError, match="Restore mismatch"):
                verify(cmd, tmp_path, stop, rows)


def test_v2_digest_allowlist():
    from hashlib import sha256

    from instinctlab.tasks.shadowing.pgmt.supermimic.perception import hoi_depth

    old = "840e5eeadc4ed0ee272d823a7edd8ab8f5a28130d515cce6676196013969a9ec"
    new = sha256(Path(hoi_depth.__file__).read_bytes()).hexdigest()
    original = {"source": "v2", "augmentation_sha256": old}
    payload = {"contract": {"hoi_protocol": original}, "iteration": 60000}
    runner = SimpleNamespace(hoi_scratch=False, train_cfg={})
    for digest in (new, "unknown"):
        expected = {"hoi_protocol": dict(source=None, augmentation_sha256=digest)}
        saved = TemporalRunner.check_hoi_source(runner, payload, None, expected)
        assert (saved == expected) == (digest == new)


@pytest.mark.parametrize("ema", [False, True])
def test_refill_moments(ema):
    from instinctlab.tasks.shadowing.pgmt.supermimic.pgmt_models import RunningMoments

    a, b = RunningMoments(81), RunningMoments(81)
    generator = torch.Generator().manual_seed(42)
    initial = torch.randn(192, 81, generator=generator)
    for norm in (a, b):
        norm.update(initial, ema=ema)
    chunks = [torch.randn((i * 17) % 141, 81, generator=generator) for i in range(125)]
    expected = a.update(torch.cat(chunks), ema=ema)
    got = b.merge_stats(torch.stack([b.batch_stats(x) for x in chunks]).sum(0), ema=ema)
    assert got == expected and a.count == b.count
    torch.testing.assert_close(b.mean, a.mean, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(b.variance, a.variance, atol=1e-6, rtol=1e-6)
