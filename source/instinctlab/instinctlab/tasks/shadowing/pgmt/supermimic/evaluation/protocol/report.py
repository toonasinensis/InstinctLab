"""Summaries, paired comparisons, TensorBoard scalars for protocol outputs."""

import json
from pathlib import Path

import numpy as np

from . import scoring, spec, starts


def load_run(directory, table_meta, clips=None):
    directory = Path(directory)
    meta = json.loads((directory / "protocol.json").read_text())
    if meta["version"] != spec.VERSION or meta["spec_sha256"] != spec.spec_hash():
        raise ValueError(f"{directory}: produced by another protocol version ({meta['version']})")
    with np.load(directory / "episodes.npz") as data:
        raw = {k: data[k] for k in data.files}
    if meta.get("clips") != (sorted(clips) if clips else None):
        raise ValueError(f"{directory}: evaluated clip subset {meta.get('clips')} differs from the requested one")
    meta["table_sha256"] = table_meta["table_sha256"]
    return meta, raw


def summary(layout, raw):
    o = scoring.outcomes(raw)
    out = dict(audit=dict(
        tile_exit_pct=float(o["tile_exit"].mean()),
        motion_end_pct=float(o["motion_end"].mean()),
    ))
    for suite in ("S1", "S2", "HS"):
        out[suite] = {
            metric: {scheme: scoring.summarize(layout, o[metric], suite, scheme) for scheme in scoring.SCHEMES}
            for metric in ("nr", "success", "ar")
        }
        out[suite]["category"] = {
            metric: scoring.category_scores(layout, layout.cell_means(o[metric], suite)[0], suite)
            for metric in ("nr", "success")
        }
    succ = o["success"] > 0
    # Replicates: each scored alone, and how often the two realisations of a start agree on success.
    rep = np.array([r["replicate"] for r in layout.rows])
    out["replicates"] = {}
    for k in sorted(set(rep.tolist())):
        keep = rep == k
        out["replicates"][str(k)] = {
            suite: dict(
                nr=_masked(layout, o["nr"], suite, keep),
                success=_masked(layout, o["success"], suite, keep),
            )
            for suite in ("S1", "S2", "HS")
        }
    key = {}
    for i, r in enumerate(layout.rows):
        key.setdefault((r["clip"], r["frame"], r["terrain"], r["level"]), {})[r["replicate"]] = succ[i]
    pairs = [v for v in key.values() if len(v) > 1]
    out["replicates"]["success_agreement_pct"] = float(100 * np.mean([len(set(v.values())) == 1 for v in pairs])) if pairs else None
    fails = [v for v in pairs if not all(v.values())]
    out["replicates"]["failure_overlap_pct"] = (
        float(100 * np.mean([not any(v.values()) for v in fails])) if fails else None
    )
    for key in ("err_upper_cm", "err_lower_cm", "err_all_cm"):
        means, counts = layout.cell_means(raw[key], "S3", succ)
        out.setdefault("S3", {})[key + "_completed_pooled"] = float(np.nansum(means * counts) / counts.sum())
    by = {}
    for i in layout.members("S1"):
        r = layout.rows[i]
        k = f"{r['terrain']}@L{r['level']}"
        by.setdefault(k, []).append(i)
    out["cells"] = {
        k: dict(nr=float(o["nr"][v].mean()), success=float(o["success"][v].mean()), n=len(v)) for k, v in by.items()
    }
    return out


def _masked(layout, values, suite, keep):
    means, counts = layout.cell_means(values, suite, keep)
    return scoring.aggregate(layout, means, counts, suite, "sqrt")


def mean_runs(raws, key):
    return np.mean([r[key] for r in raws], 0)


def compare(layout, baseline, candidate, decision=spec.DECISION, gates=None):
    """baseline/candidate: list over matched seeds of lists over checkpoints of raw records."""
    if len(baseline) != len(candidate):
        raise ValueError("Baseline and candidate need the same number of matched seeds")

    def per_seed(arm, metric):
        return [np.mean([scoring.outcomes(r)[metric] for r in ckpts], 0) for ckpts in arm]

    endpoints, table = {}, {}
    for suite in ("S1", "S2", "HS"):
        for metric, name in (("nr", "NR"), ("success", "SR")):
            for scheme in scoring.SCHEMES:
                r = scoring.paired(
                    layout, per_seed(candidate, metric), per_seed(baseline, metric), suite, scheme,
                    decision.bootstrap, decision.bootstrap_seed,
                )
                table[f"{suite}.{name}.{scheme}"] = r
                if scheme == "sqrt":
                    endpoints[f"{suite}.{name}"] = r
    verdict = scoring.decide(endpoints, decision, gates)
    review = []
    cat = {}
    for s, (cs, bs) in enumerate(zip(per_seed(candidate, "success"), per_seed(baseline, "success"))):
        mc, _ = layout.cell_means(cs, "S1")
        mb, _ = layout.cell_means(bs, "S1")
        a, b = scoring.category_scores(layout, mc, "S1"), scoring.category_scores(layout, mb, "S1")
        for k in a:
            cat.setdefault(k, []).append(a[k] - b[k])
    for k, v in cat.items():
        if all(d < decision.review_category_sr_pp for d in v):
            review.append(f"category {k} S1 success {np.mean(v):+.2f} pp in every seed")
    tracking = {}
    for key in ("err_upper_cm", "err_lower_cm", "err_all_cm"):
        vals = []
        for cs, bs in zip(candidate, baseline):
            for rc, rb in zip(cs, bs):
                d, _ = scoring.both_success_tracking(
                    layout, rc, rb, scoring.outcomes(rc)["success"], scoring.outcomes(rb)["success"], key
                )
                vals.append(d)
        tracking[key] = float(np.mean(vals))
    if tracking["err_all_cm"] > decision.review_tracking_cm:
        review.append(f"both-success tracking error {tracking['err_all_cm']:+.2f} cm")
    verdict["review"] = review
    verdict["category_success_diff"] = {k: float(np.mean(v)) for k, v in cat.items()}
    verdict["tracking_diff_cm"] = tracking
    return verdict, table


def write_tensorboard(layout, runs, logdir, tag="eval_v1"):
    """runs: list of (iteration, summary). One scalar series per suite/metric/scheme and per category."""
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(logdir))
    for iteration, s in sorted(runs, key=lambda x: x[0]):
        for suite in ("S1", "S2", "HS"):
            for metric in ("nr", "success", "ar"):
                for scheme, value in s[suite][metric].items():
                    writer.add_scalar(f"{tag}/{suite}/{metric}_{scheme}", value, iteration)
            for metric, cats in s[suite]["category"].items():
                for cat, value in cats.items():
                    writer.add_scalar(f"{tag}_category/{suite}/{metric}/{cat.replace(' ', '_')}", value, iteration)
        for key, value in s["S3"].items():
            writer.add_scalar(f"{tag}/S3/{key}", value, iteration)
        for key, value in s["audit"].items():
            writer.add_scalar(f"{tag}/audit/{key}", value, iteration)
    writer.close()
