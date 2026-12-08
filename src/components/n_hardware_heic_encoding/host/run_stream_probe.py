"""Run the stream probe of README section 3.2 on the board and fetch its results.

Usage (from the repository root, PowerShell or a POSIX shell):

    uv run python src/components/n_hardware_heic_encoding/host/run_stream_probe.py

The script copies `board/` to REMOTE_DIR on the board, runs `board/stream_probe.sh` there, and copies
the summary, configuration list, environment record and encoder logs back to `results/stream_probe/`.
The encoded streams stay on the board under REMOTE_DIR/stream_probe/streams. It uses the `ssh` and
`scp` found on PATH and only the Python standard library. Any failed step stops the script with a
non-zero exit status.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

COMPONENT = Path(__file__).resolve().parent.parent
BOARD_FILES = ("stream_probe.sh", "scan_hevc.py")
FETCHED = ("summary.md", "summary.json", "configs.tsv", "env.txt", "logs")


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        sys.exit(f"error: command failed with exit status {result.returncode}: {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", default="ubuntu@q6490", help="ssh destination of the board")
    parser.add_argument("--remote-dir", default="component-n", help="working directory on the board, relative to home")
    parser.add_argument("--out", type=Path, default=COMPONENT / "results" / "stream_probe", help="local results directory")
    args = parser.parse_args()

    for tool in ("ssh", "scp"):
        if shutil.which(tool) is None:
            sys.exit(f"error: {tool} not found on PATH")

    remote = args.remote_dir
    remote_out = f"{remote}/stream_probe"
    run(["ssh", "-o", "BatchMode=yes", args.target, f"mkdir -p {remote}/board"])
    run(["scp", "-q", *[str(COMPONENT / "board" / f) for f in BOARD_FILES], f"{args.target}:{remote}/board/"])
    run(["ssh", "-o", "BatchMode=yes", args.target, f"bash {remote}/board/stream_probe.sh {remote_out}"])

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    run(["scp", "-q", "-r", *[f"{args.target}:{remote_out}/{name}" for name in FETCHED], str(args.out)])
    print(f"results in {args.out}")


if __name__ == "__main__":
    main()
