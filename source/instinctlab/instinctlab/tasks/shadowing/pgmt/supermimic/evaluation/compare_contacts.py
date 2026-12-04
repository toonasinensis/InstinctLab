"""Compare paired first-episode contact evaluations, including a common-survival-prefix audit."""

import argparse
import csv
import json
import numpy as np
import torch
from pathlib import Path

from instinctlab.tasks.shadowing.pgmt.supermimic.evaluation.contact import ContactEvaluationCfg, analyze_contacts

METRICS = (
    ("edge_support_frame_percent", "Contact edge foot-frames (%)"),
    ("off_platform_edge_support_frame_percent", "Off-platform edge foot-frames (%)"),
    ("overhang_percent", "Unsupported sole samples (%)"),
    ("off_platform_overhang_percent", "Off-platform unsupported samples (%)"),
    ("edge_landing_percent", "Edge landings (%)"),
    ("slip_mean_cm_s", "Stance slip (cm/s)"),
    ("off_platform_time_percent", "Time off platform (%)"),
)


def read_json(path):
    return json.loads(Path(path).read_text())


def verify_pairing(a, b):
    initial_a = torch.load(a / "initial_state.pt", map_location="cpu", weights_only=True)
    initial_b = torch.load(b / "initial_state.pt", map_location="cpu", weights_only=True)
    paired = {
        key: torch.equal(value, initial_b[key]) if isinstance(value, torch.Tensor) else value == initial_b[key]
        for key, value in initial_a.items()
    }
    if not all(paired.values()):
        raise ValueError(f"Evaluation initial states are not paired: {paired}")
    return paired


def plot_comparison(groups, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#65758B", "#169DAB", "#E19B32"]
    if len(groups) > len(colors):
        colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(groups)))
    selected = (METRICS[0], METRICS[1], METRICS[2], METRICS[5])
    fig, axes = plt.subplots(1, len(selected), figsize=(15, 3.8), constrained_layout=True)
    for ax, (key, title) in zip(axes, selected):
        values = [g["contact"]["macro"][key] for g in groups.values()]
        values = [np.nan if value is None else value for value in values]
        ax.bar(list(groups), values, color=colors[: len(groups)])
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        for i, value in enumerate(values):
            if np.isfinite(value):
                ax.annotate(f"{value:.2f}", (i, value), xytext=(0, 4), textcoords="offset points", ha="center")
    protocol = next(iter(groups.values()))["tracking"]
    fig.suptitle(
        f"{protocol['weights']} checkpoint {protocol['iteration']} | paired first episodes | level"
        f" {protocol['fixed_level']} | terrain-macro means"
    )
    for suffix in ("png", "svg"):
        fig.savefig(output / f"contact_comparison.{suffix}", dpi=180)
    plt.close(fig)

    tracking_metrics = (
        ("fail_percent", "Failure (%)"),
        ("duration_s", "Episode duration (s)"),
        ("error_upper_cm", "Upper body error (cm)"),
        ("error_lower_cm", "Lower body error (cm)"),
    )
    fig, axes = plt.subplots(1, len(tracking_metrics), figsize=(15, 3.8), constrained_layout=True)
    for ax, (key, title) in zip(axes, tracking_metrics):
        values = [g["tracking"]["score"]["macro"][key] for g in groups.values()]
        ax.bar(list(groups), values, color=colors[: len(groups)])
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        for i, value in enumerate(values):
            ax.annotate(f"{value:.2f}", (i, value), xytext=(0, 4), textcoords="offset points", ha="center")
    fig.suptitle("Tracking and survival | same paired cohort | terrain-macro means")
    for suffix in ("png", "svg"):
        fig.savefig(output / f"tracking_comparison.{suffix}", dpi=180)
    plt.close(fig)

    names = list(next(iter(groups.values()))["contact"]["terrains"])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    width = 0.8 / len(groups)
    for i, (label, group) in enumerate(groups.items()):
        values = [group["contact"]["terrains"][name]["edge_support_frame_percent"] for name in names]
        ax.bar(
            x + (i - (len(groups) - 1) / 2) * width,
            [np.nan if v is None else v for v in values],
            width,
            label=label,
            color=colors[i],
        )
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylabel("Contact edge foot-frames (%)")
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"edge_by_terrain.{suffix}", dpi=180)
    plt.close(fig)


def compare(a, b, output):
    return compare_groups({"A / No SSR": a, "B / SSR": b}, output)


def compare_groups(paths, output):
    """Compare named models at one checkpoint/protocol and their shared survival prefix."""
    paths = {label: Path(path) for label, path in paths.items()}
    if len(paths) < 2:
        raise ValueError("Contact comparison requires at least two named evaluations")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    first = next(iter(paths.values()))
    pairings = {label: verify_pairing(first, path) for label, path in list(paths.items())[1:]}
    paired = {key: all(pair[key] for pair in pairings.values()) for key in next(iter(pairings.values()))}
    groups = {}
    traces = []
    for label, path in paths.items():
        tracking = read_json(path / "report.json")
        if not tracking["complete"]:
            raise ValueError(f"Incomplete evaluation: {path}")
        contact = read_json(path / "contact_report.json")
        with np.load(path / "contact_trace.npz", allow_pickle=False) as archive:
            trace = archive["samples"]
            metadata = json.loads(str(archive["metadata"]))
        traces.append((trace, metadata))
        groups[label] = dict(tracking=tracking, contact=contact)
    reports = [g["tracking"] for g in groups.values()]
    for key in ("iteration", "weights", "seed", "envs", "episode_length_s", "fixed_level"):
        if any(reports[0][key] != report[key] for report in reports[1:]):
            raise ValueError(f"Evaluation protocols differ: {key}")
    for key in ("config", "sample_dt", "foot_names", "body_weight_n", "off_platform_half_width_m"):
        if any(traces[0][1].get(key) != metadata.get(key) for _, metadata in traces[1:]):
            raise ValueError(f"Contact protocols differ: {key}")
    lengths = np.minimum.reduce([trace[..., 14].sum(0).astype(int) for trace, _ in traces])
    common = {}
    for (label, group), (trace, metadata) in zip(groups.items(), traces):
        # Only modify the in-memory active mask; original traces on disk stay intact.
        prefix = trace[: int(lengths.max())]
        prefix[..., 14] = np.arange(len(prefix))[:, None] < lengths[None]
        score = analyze_contacts(
            prefix,
            group["tracking"]["episodes"],
            np.asarray(metadata["body_weight_n"]),
            metadata["sample_dt"],
            ContactEvaluationCfg(**metadata["config"]),
        )
        common[label] = {key: score[key] for key in ("macro", "terrains", "sensitivity")}
    summary = dict(
        pairing=paired,
        pairing_by_group=pairings,
        scope={
            key: reports[0][key] for key in ("iteration", "weights", "seed", "envs", "episode_length_s", "fixed_level")
        },
        common_prefix=dict(
            min_steps=int(lengths.min()), max_steps=int(lengths.max()), mean_steps=float(lengths.mean())
        ),
        groups={
            label: dict(
                tracking=group["tracking"]["score"],
                contact_macro=group["contact"]["macro"],
                contact_by_terrain=group["contact"]["terrains"],
                landing=group["contact"]["landing"],
                sensitivity=group["contact"]["sensitivity"],
                support_foot_frames=sum(row["valid_support_foot_frames"] for row in group["contact"]["episodes"]),
                edge_foot_frames=sum(row["edge_support_foot_frames"] for row in group["contact"]["episodes"]),
                checkpoint=group["tracking"]["checkpoint"],
            )
            for label, group in groups.items()
        },
        common_prefix_contacts=common,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    rows = []
    for label, group in groups.items():
        row = dict(group=label, **{key: group["contact"]["macro"][key] for key, _ in METRICS})
        row.update(
            {
                key: group["tracking"]["score"]["macro"][key]
                for key in ("fail_percent", "duration_s", "error_upper_cm", "error_lower_cm")
            }
        )
        rows.append(row)
    with (output / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    header = "| Metric | " + " | ".join(groups) + " |"
    separator = "|---|" + "---:|" * len(groups)
    lines = ["# SSR contact evaluation", "", header, separator]
    for key, title in METRICS:
        values = [g["contact"]["macro"][key] for g in groups.values()]
        lines.append(f"| {title} | " + " | ".join(map(fmt, values)) + " |")
    for key, title in (
        ("fail_percent", "Failure (%)"),
        ("duration_s", "Episode duration (s)"),
        ("error_upper_cm", "Upper body error (cm)"),
        ("error_lower_cm", "Lower body error (cm)"),
    ):
        values = [g["tracking"]["score"]["macro"][key] for g in groups.values()]
        lines.append(f"| {title} | " + " | ".join(map(fmt, values)) + " |")
    lines += ["", "## Common survival prefix", "", header, separator]
    for key, title in METRICS[:4]:
        values = [group["macro"][key] for group in common.values()]
        lines.append(f"| {title} | " + " | ".join(map(fmt, values)) + " |")
    cfg = traces[0][1]["config"]
    lines += [
        "",
        (
            f"Definition: ground-only force hysteresis {cfg['force_on_n']:g}N/{cfg['force_off_n']:g}N;"
            f" {cfg['grid_x']}x{cfg['grid_y']} sole grid; ray drop >{100*cfg['overhang_drop_m']:g}cm after subtracting"
            f" {1000*cfg['terrain_margin_m']:g}mm terrain margin. One overhanging sample marks an edge foot-frame."
            " Off-platform uses the original training root-XY threshold. Rates are episode means then equal terrain"
            " means; raw counts are also saved. This comparison describes one trained seed."
        ),
    ]
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    plot_comparison(groups, output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path)
    parser.add_argument("--b", type=Path)
    parser.add_argument("--group", nargs=2, action="append", metavar=("LABEL", "EVAL_DIRECTORY"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.group:
        if args.a or args.b or len(dict(args.group)) != len(args.group):
            parser.error("Use unique --group labels without --a/--b")
        compare_groups(dict(args.group), args.output)
    elif args.a and args.b:
        compare(args.a, args.b, args.output)
    else:
        parser.error("Provide --a and --b, or at least two --group entries")
