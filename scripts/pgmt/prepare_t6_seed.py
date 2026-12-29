"""Combine prepared G1 LAFAN and BONES-SEED motions and contacts without copying the arrays."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

# SHA-256 of the ordered PartyMimic div10k relative paths, converted to .npz with LF endings.
DIV10K_SHA256 = "6edd25a1fcaaf73c6d6dccfd82343e8421f8ecb2f371dfbfcaedcd2186c19b10"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lafan", type=Path, required=True, help="Prepared LAFAN40 directory")
    parser.add_argument("--seed", type=Path, required=True, help="Prepared BONES-SEED div10k directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the combined manifest and links")
    args = parser.parse_args()
    out = args.output.absolute()
    if out.exists() or out.is_symlink():
        parser.error(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "dataset"
        for folder in ("named", "contacts"):
            (staging / folder).mkdir(parents=True)
        for dataset, root, count in (("LAFAN", args.lafan, 40), ("SEED", args.seed, 10000)):
            rows = json.loads((root / "manifest.json").read_text())["files"]
            if len(rows) != count:
                raise ValueError(f"Expected {count} {dataset} motions, got {len(rows)}")
            if dataset == "SEED":
                sources = "".join(row["source"] + "\n" for row in rows)
                if hashlib.sha256(sources.encode()).hexdigest() != DIV10K_SHA256:
                    raise ValueError("Use the original PartyMimic BONES-SEED div10k order")
            for row in rows:
                name = row["name"]
                if Path(name).name != name or not name.endswith(".named.npz"):
                    raise ValueError(f"Invalid motion filename: {name}")
                if row["fps"] != 50 or row["frames"] <= 11:
                    raise ValueError(f"Expected a 50 Hz clip with at least 12 frames: {name}")
                for folder, filename in (("named", name), ("contacts", name + ".contacts.npz")):
                    source = root / folder / filename
                    if not source.is_file():
                        raise FileNotFoundError(source)
                    (staging / folder / filename).symlink_to(source.absolute())
                entries.append(dict(row, dataset=dataset))
        manifest = dict(selection="LAFAN40 + G1 SEED PartyMimic div10k", count=len(entries), files=entries)
        (staging / "manifest.json").write_text(json.dumps(manifest))
        staging.rename(out)
    print(f"Prepared {len(entries)} motions and contacts in {out}")


if __name__ == "__main__":
    main()
