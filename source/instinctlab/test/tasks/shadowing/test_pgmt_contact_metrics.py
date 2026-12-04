import numpy as np

from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.contact import analyze_contacts


def test_edge_rate_uses_loaded_finite_foot_frames_and_keeps_fraction_separate():
    trace = np.zeros((6, 1, 15), dtype=np.float32)
    trace[:, :, 14] = 1
    trace[2:, :, 0] = 10
    trace[:, :, 4:6] = np.nan
    trace[2:, 0, 4] = [0, 1 / 15, np.nan, 0.5]
    result = analyze_contacts(trace, [dict(case_id=0, terrain="stairs_up", level=9)], np.array([300]), 0.02)
    row = result["episodes"][0]
    assert row["valid_support_foot_frames"] == 3
    assert row["edge_support_foot_frames"] == 2
    assert abs(row["edge_support_frame_percent"] - 200 / 3) < 1e-6
    assert abs(row["overhang_percent"] - (1 / 15 + 0.5) * 100 / 3) < 1e-5
    assert row["edge_landing_percent"] == 0
    assert result["landing_events"][0]["edge_contact"] is False
    assert abs(result["sensitivity"]["5.0"]["pooled_edge_support_frame_percent"] - 200 / 3) < 1e-6


def test_no_contact_has_no_defined_edge_rate():
    trace = np.zeros((3, 1, 15), dtype=np.float32)
    trace[:, :, 14] = 1
    trace[:, :, 4:6] = 1
    result = analyze_contacts(trace, [dict(case_id=0, terrain="flat", level=9)], np.array([300]), 0.02)
    row = result["episodes"][0]
    assert row["valid_support_foot_frames"] == 0
    assert row["edge_support_frame_percent"] is None
    assert row["edge_landing_percent"] is None


def test_off_platform_rate_excludes_center_platform_frames():
    trace = np.zeros((6, 1, 16), dtype=np.float32)
    trace[:, :, 14] = 1
    trace[2:, :, 0] = 10
    trace[:, :, 4:6] = np.nan
    trace[2:, 0, 4] = [0, 1 / 15, np.nan, 0.5]
    trace[3:5, 0, 15] = 1
    result = analyze_contacts(trace, [dict(case_id=0, terrain="stairs_up", level=9)], np.array([300]), 0.02)
    row = result["episodes"][0]
    assert row["off_platform_edge_support_frame_percent"] == 100
    assert abs(row["off_platform_overhang_percent"] - 100 / 15) < 1e-5
    assert abs(row["off_platform_support_foot_seconds"] - 0.04) < 1e-8
