import json
import numpy as np
import torch
from dataclasses import asdict

import pytest

from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation import compare_contacts
from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.contact import ContactEvaluationCfg, analyze_contacts


def write_evaluation(path, active_steps, seed=42):
    path.mkdir()
    episodes = [dict(case_id=0, terrain="flat", level=9)]
    trace = np.zeros((6, 1, 16), dtype=np.float32)
    trace[:active_steps, :, 14] = 1
    trace[:, :, :2] = 10
    metadata = dict(
        config=asdict(ContactEvaluationCfg()),
        sample_dt=0.02,
        body_weight_n=[300],
        foot_names=["left", "right"],
        off_platform_half_width_m=0.5,
    )
    np.savez(path / "contact_trace.npz", samples=trace, metadata=json.dumps(metadata))
    contact = analyze_contacts(trace, episodes, np.array([300]), 0.02)
    (path / "contact_report.json").write_text(json.dumps(contact))
    torch.save(dict(root=torch.zeros(1, 3), cases=episodes), path / "initial_state.pt")
    tracking = dict(
        complete=True,
        iteration=33000,
        weights="raw",
        seed=seed,
        envs=1,
        episode_length_s=9999,
        fixed_level=9,
        checkpoint="synthetic-test-only.pt",
        episodes=episodes,
        score=dict(macro=dict(fail_percent=0, duration_s=active_steps * 0.02, error_upper_cm=1, error_lower_cm=2)),
    )
    (path / "report.json").write_text(json.dumps(tracking))
    return path


def test_three_groups_use_shared_minimum_and_include_all_table_columns(tmp_path, monkeypatch):
    paths = {label: write_evaluation(tmp_path / label, steps) for label, steps in (("A", 6), ("B", 5), ("C", 4))}
    plotted = []
    monkeypatch.setattr(compare_contacts, "plot_comparison", lambda groups, output: plotted.extend(groups))
    out = tmp_path / "comparison"
    summary = compare_contacts.compare_groups(paths, out)
    assert all(summary["pairing"].values())
    assert len(summary["pairing_by_group"]) == 2
    assert summary["common_prefix"]["mean_steps"] == 4
    assert list(summary["groups"]) == plotted == ["A", "B", "C"]
    assert len((out / "comparison.csv").read_text().splitlines()) == 4
    assert "| Metric | A | B | C |" in (out / "comparison.md").read_text()


def test_protocol_of_third_group_is_checked(tmp_path):
    paths = {label: write_evaluation(tmp_path / label, 6, seed) for label, seed in (("A", 42), ("B", 42), ("C", 43))}
    with pytest.raises(ValueError, match="protocols differ: seed"):
        compare_contacts.compare_groups(paths, tmp_path / "comparison")
