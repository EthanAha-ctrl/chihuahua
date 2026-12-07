"""Time one AR-N prefill graph on the HTP with qnn-net-run (run as root inside npu-run.sh).

Executes the context binary WARMUP + RUNS times on one real input sample with basic
profiling, then reads the per-inference averages and minima from qnn-profile-viewer.
Prefill rate = N / accelerator execute time (the HTP's own time for the graph); the
qnn-net-run time additionally contains host-side input quantization and copies.

Usage: time_prefill.py CONTEXT_BIN INPUT_LIST OUT.json [--ar 128] [--runs 20] [--perf burst]
"""

import argparse
import json
import os
import pathlib
import re
import subprocess
import tempfile

QAIRT = pathlib.Path("/home/ubuntu/component-o/qairt-2.49/usr")


def section(text: str, title: str) -> dict:
    block = text.split(title, 1)[1].split("Execute Stats (", 1)[0]
    vals = {}
    for key, pat in {"netrun_us": r"NetRun: (\d+) us", "accel_us": r"Backend \(Accelerator \(execute\) time\): (\d+) us",
                     "rpc_us": r"Backend \(RPC \(execute\) time\): (\d+) us", "hvx_threads": r"Number of HVX threads used\): (\d+)"}.items():
        m = re.search(pat, block)
        if not m:
            raise SystemExit(f"FATAL '{key}' missing from the {title} profile block")
        vals[key] = int(m.group(1))
    return vals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("context_bin")
    ap.add_argument("input_list")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--ar", type=int, default=128)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--perf", default="burst")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [str(QAIRT / "bin" / "qnn-net-run"), "--backend", str(QAIRT / "lib" / "libQnnHtp.so"),
               "--retrieve_context", args.context_bin, "--input_list", args.input_list, "--output_dir", tmp,
               "--num_inferences", str(args.runs), "--keep_num_outputs", "1", "--profiling_level", "basic",
               "--perf_profile", args.perf]
        r = subprocess.run(cmd, capture_output=True, text=True, env=os.environ)
        if r.returncode:
            raise SystemExit(f"FATAL qnn-net-run exited {r.returncode}: {r.stdout[-800:]} {r.stderr[-800:]}")
        logs = sorted(pathlib.Path(tmp).glob("qnn-profiling-data_*.log"))
        view = subprocess.run([str(QAIRT / "bin" / "qnn-profile-viewer"), "--input_log", str(logs[0])],
                              capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=str(QAIRT / "lib")))
        if view.returncode:
            raise SystemExit(f"FATAL qnn-profile-viewer exited {view.returncode}: {view.stderr[-800:]}")
        avg, mn = section(view.stdout, "Execute Stats (Average)"), section(view.stdout, "Execute Stats (Min)")
        init = re.search(r"Backend \(QNN \(load binary\) time\): (\d+) us", view.stdout)
    rec = {"context_bin": args.context_bin, "ar": args.ar, "runs": args.runs, "perf_profile": args.perf,
           "avg": avg, "min": mn, "load_binary_us": int(init.group(1)) if init else None,
           "prefill_tok_s_accel_avg": args.ar / (avg["accel_us"] / 1e6),
           "prefill_tok_s_netrun_avg": args.ar / (avg["netrun_us"] / 1e6)}
    args.out.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
