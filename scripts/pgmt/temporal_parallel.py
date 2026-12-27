"""Launch isolated one-device workers in one TARS allocation."""

import os
import subprocess
import sys
from pathlib import Path


def main():
    stage, root, *extra = sys.argv[1:]
    root = Path(root)
    root.mkdir(exist_ok=False, parents=True)
    modes = (
        ["capture"] * 4
        if stage == "expanded"
        else (["capture", "capture", "ema", "online"] if stage == "collect" else stage.split(","))
    )
    devices = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
    if devices == [""]:
        devices = list(map(str, range(len(modes))))
    if len(devices) < len(modes):
        raise ValueError("Not enough devices")
    jobs = []
    for idx, mode in enumerate(modes):
        label = str(idx) if mode == "capture" else mode
        entry = "temporal_capture.py" if stage in ("collect", "expanded") else "temporal_offline.py"
        cmd = [sys.executable, "-u", str(Path(__file__).with_name(entry)), mode, *extra, "--output", str(root / label)]
        print("Start", label, mode, flush=True)
        with (root / (label + ".log")).open("x") as f:
            jobs.append(
                subprocess.Popen(
                    cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[idx]), stdout=f, stderr=subprocess.STDOUT
                )
            )
    codes = [p.wait() for p in jobs]
    print("Worker exit codes", codes)
    sys.exit(int(any(codes)))


if __name__ == "__main__":
    main()
