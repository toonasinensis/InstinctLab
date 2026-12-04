"""Build the PGMT named dataset + offline contact labels for the walk_run_plain subset.

Source seed NPZs share the LAFAN named layout but lack joint/body names; names are taken
from a reference LAFAN ``.named.npz`` after an exact array-equality check on a file that
exists in both. Source files are never modified. Outputs (new directory only):
  named/<stem>.named.npz, manifest.json, contacts/<name>.contacts.npz, contacts/manifest.json
"""

import argparse
import hashlib
import json
import numpy as np
from multiprocessing import Pool
from pathlib import Path

KEYS = ("fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
_STATE = {}


def _init(names, out, vertices):
    _STATE.update(names=names, out=out, vertices=vertices)


def _convert(rel):
    from instinctlab.tasks.shadowing.pgmt.mdp.contact_labels import make_labels

    src = Path(rel[1]) / rel[0]
    stem = Path(rel[0]).name.removesuffix(".npz")
    dst = _STATE["out"] / "named" / f"{stem}.named.npz"
    with np.load(src, allow_pickle=False) as data:
        arrays = {k: data[k] for k in KEYS}
    joint_names, body_names = _STATE["names"]
    if arrays["joint_pos"].shape[1] != len(joint_names) or arrays["body_pos_w"].shape[1] != len(body_names):
        raise ValueError(f"Unexpected joint/body count: {src}")
    if float(arrays["fps"].reshape(-1)[0]) != 50.0:
        raise ValueError(f"Expected 50 Hz: {src}")
    finite = all(np.isfinite(v).all() for k, v in arrays.items() if k != "fps")
    if not finite:
        return dict(name=dst.name, source=rel[0], skipped="nonfinite")
    np.savez(dst, **arrays, joint_names=joint_names, body_names=body_names)
    labels = make_labels(dst, _STATE["vertices"])
    np.savez_compressed(_STATE["out"] / "contacts" / (dst.name + ".contacts.npz"), **labels)
    frames = len(arrays["joint_pos"])
    return dict(
        name=dst.name,
        source=rel[0],
        frames=frames,
        fps=50.0,
        seconds=frames / 50.0,
        valid_fraction=float(labels["valid"].mean()),
        contact_fraction=float(labels["contact"].mean()),
    )


def main():
    from instinctlab.tasks.shadowing.pgmt.mdp.contact_labels import collision_vertices, make_labels

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Root containing the relative paths")
    parser.add_argument("--files", type=Path, required=True, help="files.txt with relative paths")
    parser.add_argument("--reference-named", type=Path, required=True, help="A LAFAN .named.npz")
    parser.add_argument("--reference-source", type=str, required=True, help="Its relative path in --source")
    parser.add_argument("--reference-contacts", type=Path, required=True, help="Existing LAFAN contacts file")
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Output must be a new or empty directory")
    (args.out / "named").mkdir(parents=True, exist_ok=True)
    (args.out / "contacts").mkdir(parents=True, exist_ok=True)

    with np.load(args.reference_named) as ref, np.load(args.source / args.reference_source) as raw:
        for key in KEYS:
            if not np.array_equal(ref[key], raw[key]):
                raise ValueError(f"Reference and seed copy differ in {key}; name mapping is not proven")
        names = (ref["joint_names"].copy(), ref["body_names"].copy())
    vertices = collision_vertices(args.urdf)
    # Same labelling code + current URDF must reproduce the existing LAFAN contacts.
    new = make_labels(args.reference_named, vertices)
    with np.load(args.reference_contacts) as old:
        order = [new["body_names"].tolist().index(n) for n in old["body_names"].tolist()]
        parity = dict(
            contact_agreement=float((new["contact"][:, order] == old["contact"]).mean()),
            valid_agreement=float((new["valid"][:, order] == old["valid"]).mean()),
            bottom_max_abs_diff_m=float(np.nanmax(np.abs(new["bottom"][:, order] - old["bottom"]))),
        )
    print("CONTACT_PARITY", json.dumps(parity), flush=True)
    if parity["contact_agreement"] < 0.999:
        raise ValueError(f"Current URDF does not reproduce existing LAFAN contacts: {parity}")

    rels = [(line.strip(), str(args.source)) for line in args.files.read_text().splitlines() if line.strip()]
    with Pool(args.workers, initializer=_init, initargs=(names, args.out, vertices)) as pool:
        entries = []
        for i, entry in enumerate(pool.imap(_convert, rels, chunksize=16)):
            entries.append(entry)
            if i % 1000 == 0:
                print("PREPARED", i, len(rels), flush=True)
    kept = [e for e in entries if "skipped" not in e]
    skipped = [e for e in entries if "skipped" in e]
    manifest = dict(
        selection="walk_run_plain: plain walk/jog/run by filename labels (no stylised motions)",
        count=len(kept),
        total_seconds=sum(e["seconds"] for e in kept),
        skipped=skipped,
        files_sha256=hashlib.sha256(args.files.read_bytes()).hexdigest(),
        files=[dict(name=e["name"], frames=e["frames"], fps=50.0, seconds=e["seconds"], source=e["source"]) for e in kept],
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    contacts = dict(
        schema=1,
        algorithm="collision-plane-v1",
        urdf=str(args.urdf),
        urdf_sha256=hashlib.sha256(args.urdf.read_bytes()).hexdigest(),
        lafan_parity=parity,
        contact_height_m=0.04,
        contact_speed_m_s=0.4,
        files=[
            dict(name=e["name"], frames=e["frames"], valid_fraction=e["valid_fraction"], contact_fraction=e["contact_fraction"])
            for e in kept
        ],
    )
    (args.out / "contacts" / "manifest.json").write_text(json.dumps(contacts, indent=1))
    print("PREPARE_DONE", json.dumps(dict(kept=len(kept), skipped=len(skipped), hours=manifest["total_seconds"] / 3600)))


if __name__ == "__main__":
    main()
