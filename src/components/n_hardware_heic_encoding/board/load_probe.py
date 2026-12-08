"""CPU load of two concurrent all-intra hardware HEVC encoding sessions of 1536x1536 at 60 fps (msm_vidc).

Usage: python3 load_probe.py OUT_DIR

The two sessions stand for the two eyes; a single 3072x1536 session at 60 fps is rejected by the
firmware of the QCS6490 (README section 3.5). One NV12 frame is prepared and repeated by GStreamer
`imagefreeze`, which hands the same buffer downstream with 60 fps timestamps and costs no CPU per frame. Every picture is an IDR
picture (Video GOP Size = 0), so a repeated frame costs the encoder as much as a new one. A paced case
runs in real time (`sync=true` on the sink); an unpaced case runs as fast as the encoder accepts
frames. Each case records the wall time, the CPU time of the GStreamer processes and of their threads,
the CPU time of every other process and kernel thread that changed, and the counters of /proc/stat.
A case without the encoder measures the cost of the frame source alone.

Writes OUT_DIR/summary.json, OUT_DIR/summary.md and OUT_DIR/env.txt. A case whose pipeline fails stops
there and is recorded as failed, with the pipeline error and the msm_vidc lines of the kernel log of
that interval. A failed encoder session stays in the driver's instance table until the iris_vpu
module is reloaded (README section 3.5). Needs GStreamer, python3 with PIL, and `sudo -n dmesg`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SECONDS = 10
SOURCE_IMAGE = Path("/usr/share/backgrounds/Monument_valley_by_orbitelambda.jpg")
WORK = Path("/dev/shm/n_load_probe")
HZ = os.sysconf("SC_CLK_TCK")
STAT_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")
H265_CAPS = "video/x-h265,stream-format=byte-stream,alignment=au"

# width, height, declared fps, Constant Quality (None: no encoder), paced, concurrent sessions
CASES = [
    {"name": "source_2x1536x1536_60", "size": (1536, 1536), "fps": 60, "quality": None, "paced": True, "sessions": 2},
    {"name": "enc_2x1536x1536_60_cq1", "size": (1536, 1536), "fps": 60, "quality": 1, "paced": True, "sessions": 2},
]


def pipeline(case: dict, session: int) -> list[str]:
    width, height = case["size"]
    frames = SECONDS * case["fps"]
    sync = "sync=true" if case["paced"] else "sync=false"
    source = [
        "filesrc", f"location={WORK}/frame_{width}x{height}.png", "!", "pngdec", "!", "videoconvert", "!",
        f"video/x-raw,format=NV12,width={width},height={height}", "!",
        # drop-allocation keeps the encoder's V4L2 buffer pool from being proposed to videoconvert
        "identity", "drop-allocation=true", "!",
        "imagefreeze", f"num-buffers={frames}", "!", f"video/x-raw,framerate={case['fps']}/1",
    ]
    if case["quality"] is None:
        return [*source, "!", "fakesink", sync]
    controls = (
        "controls,prepend_sps_and_pps_to_idr=1,video_gop_size=0,"
        f"video_bitrate_mode=2,constant_quality={case['quality']}"
    )
    return [*source, "!", "v4l2h265enc", f"extra-controls={controls}", "!", H265_CAPS, "!",
            "filesink", f"location={WORK}/out_{session}.265", sync]


def read_system() -> dict[str, int]:
    with open("/proc/stat") as f:
        values = f.readline().split()[1:]
    return {name: int(value) for name, value in zip(STAT_FIELDS, values)}


def read_task(path: str) -> tuple[str, int, int] | None:
    try:
        with open(path) as f:
            text = f.read()
    except OSError:
        return None
    comm = text[text.index("(") + 1:text.rindex(")")]
    rest = text[text.rindex(")") + 2:].split()
    return comm, int(rest[11]), int(rest[12])  # utime, stime in clock ticks


def read_processes() -> dict[int, tuple[str, int]]:
    out = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            task = read_task(f"/proc/{entry}/stat")
            if task:
                out[int(entry)] = (task[0], task[1] + task[2])
    return out


def read_threads(pid: int) -> dict[int, tuple[str, int, int]]:
    out = {}
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return out
    for tid in tids:
        task = read_task(f"/proc/{pid}/task/{tid}/stat")
        if task:
            out[int(tid)] = task
    return out


def kernel_log(since: str) -> list[str]:
    result = subprocess.run(["sudo", "-n", "dmesg", "--since", since], capture_output=True, text=True)
    if result.returncode != 0:
        return [f"kernel log not readable: {result.stderr.strip()}"]
    return [line for line in result.stdout.splitlines() if "msm_vidc" in line and ("err" in line or "not supported" in line)]


def measure(pipelines: list[list[str]], idle_seconds: float = 0.0) -> dict:
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    system0, processes0 = read_system(), read_processes()
    t0 = time.monotonic()
    threads: dict[int, tuple[str, int, int]] = {}
    returncode, stderr, pids = 0, "", []
    if not pipelines:
        time.sleep(idle_seconds)
    else:
        processes = [
            subprocess.Popen(["gst-launch-1.0", "-q", *p], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            for p in pipelines
        ]
        pids = [process.pid for process in processes]
        while any(process.poll() is None for process in processes):
            for pid in pids:
                threads.update(read_threads(pid))
            time.sleep(0.05)
        stderr = "".join(process.stderr.read() for process in processes)
        returncode = max(abs(process.returncode) for process in processes)
    wall = time.monotonic() - t0
    system1, processes1 = read_system(), read_processes()

    system = {name: (system1[name] - system0[name]) / HZ for name in STAT_FIELDS}
    busy = sum(value for name, value in system.items() if name not in ("idle", "iowait"))
    others = []
    for other_pid, (comm, ticks) in processes1.items():
        if other_pid in pids or other_pid == os.getpid():
            continue
        delta = ticks - processes0.get(other_pid, (comm, 0))[1]
        if delta > 0:
            others.append({"pid": other_pid, "comm": comm, "cpu_s": delta / HZ})
    others.sort(key=lambda item: -item["cpu_s"])
    result = {
        "wall_s": wall,
        "system_cpu_s": system,
        "system_busy_cores": busy / wall,
        "other_processes": others[:12],
    }
    if pipelines:
        thread_list = [{"tid": tid, "comm": comm, "user_s": u / HZ, "system_s": s / HZ} for tid, (comm, u, s) in threads.items()]
        thread_list.sort(key=lambda item: -(item["user_s"] + item["system_s"]))
        result.update(
            {
                "returncode": returncode,
                "gst_user_s": sum(t["user_s"] for t in thread_list),
                "gst_system_s": sum(t["system_s"] for t in thread_list),
                "gst_threads": thread_list,
            }
        )
        if returncode != 0:
            result["error"] = stderr.strip().splitlines()[:6]
            result["kernel_log"] = kernel_log(since)[-8:]
    return result


def prepare_frames() -> None:
    from PIL import Image

    if not SOURCE_IMAGE.exists():
        sys.exit(f"error: source image {SOURCE_IMAGE} not found")
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    image = Image.open(SOURCE_IMAGE).convert("RGB")
    for width, height in sorted({case["size"] for case in CASES}):
        crop_h = min(image.height, image.width * height // width)
        crop_w = crop_h * width // height
        left, top = (image.width - crop_w) // 2, (image.height - crop_h) // 2
        image.crop((left, top, left + crop_w, top + crop_h)).resize((width, height), Image.LANCZOS).save(
            WORK / f"frame_{width}x{height}.png"
        )


def describe(case: dict) -> str:
    width, height = case["size"]
    what = "帧源，无编码器" if case["quality"] is None else f"编码，CQ {case['quality']}"
    count = f"{case['sessions']} 路 " if case["sessions"] > 1 else ""
    pace = "定速" if case["paced"] else "不定速"
    return f"{count}{width}×{height}，声明 {case['fps']} fps，{pace}，{what}"


def failure_reason(result: dict) -> str:
    for line in result.get("kernel_log", []):
        if "not supported" in line:
            return line.split("):", 1)[-1].strip()
    for line in result.get("kernel_log", []):
        if "failed" in line:
            return line.split("hevcE:", 1)[-1].strip()
    return "; ".join(result.get("error", [])[:1])


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    prepare_frames()

    env = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kernel": os.uname().release,
        "model": Path("/proc/device-tree/model").read_text().rstrip("\0"),
        "cpus": os.cpu_count(),
        "seconds_per_case": SECONDS,
    }
    (out / "env.txt").write_text("".join(f"{key}: {value}\n" for key, value in env.items()))

    results = [{"name": "idle", "note": f"空闲基线，{SECONDS} s", **measure([], idle_seconds=SECONDS)}]
    for case in CASES:
        time.sleep(2)  # let a failed session release its resources
        for stream in WORK.glob("out_*.265"):
            stream.unlink()
        pipelines = [pipeline(case, session) for session in range(case["sessions"])]
        result = {**case, "note": describe(case), "pipeline": " ".join(pipelines[0]), **measure(pipelines)}
        frames = SECONDS * case["fps"]
        result["fps"] = frames / result["wall_s"]
        streams = list(WORK.glob("out_*.265"))
        if result["returncode"] == 0 and streams:
            result["bytes_per_frame"] = sum(s.stat().st_size for s in streams) / len(streams) / frames
        if result["returncode"] != 0:
            result["failure"] = failure_reason(result)
        results.append(result)
        status = "ok" if result["returncode"] == 0 else f"FAILED: {result['failure']}"
        print(f"{case['name']}: {status}, {result['wall_s']:.2f} s", flush=True)
    (out / "summary.json").write_text(json.dumps({"env": env, "cases": results}, ensure_ascii=False, indent=1) + "\n")

    lines = [
        "| 情形 | 结果 | 墙钟时间（s） | 每路帧率（fps） | GStreamer 进程 CPU（核） | 用户态 / 内核态（核） | 全系统忙碌（核） | 每帧码流（B） |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        if "returncode" not in r:
            lines.append(f"| {r['note']} | — | {r['wall_s']:.2f} | — | — | — | {r['system_busy_cores']:.2f} | — |")
        elif r["returncode"] != 0:
            lines.append(f"| {r['note']} | 失败：{r['failure']} | — | — | — | — | — | — |")
        else:
            gst = (r["gst_user_s"] + r["gst_system_s"]) / r["wall_s"]
            split = f"{r['gst_user_s'] / r['wall_s']:.2f} / {r['gst_system_s'] / r['wall_s']:.2f}"
            size = f"{r['bytes_per_frame']:.0f}" if "bytes_per_frame" in r else "—"
            lines.append(
                f"| {r['note']} | 完成 | {r['wall_s']:.2f} | {r['fps']:.1f} | {gst:.2f} | {split} | "
                f"{r['system_busy_cores']:.2f} | {size} |"
            )
    for r in results:
        if r.get("returncode") != 0 or r.get("quality") is None:
            continue
        lines += ["", f"{r['note']}：CPU 时间最多的线程与其他进程（{r['wall_s']:.2f} s 内）", "",
                  "| 归属 | 名称 | 用户态（s） | 内核态（s） | 折合（核） |", "| --- | --- | --- | --- | --- |"]
        merged: dict[str, list[float]] = {}
        for thread in r["gst_threads"]:
            entry = merged.setdefault(thread["comm"], [0.0, 0.0])
            entry[0] += thread["user_s"]
            entry[1] += thread["system_s"]
        for comm, (user, system) in sorted(merged.items(), key=lambda kv: -sum(kv[1]))[:8]:
            lines.append(f"| GStreamer 线程 | `{comm}` | {user:.2f} | {system:.2f} | {(user + system) / r['wall_s']:.3f} |")
        for other in r["other_processes"][:8]:
            lines.append(f"| 其他进程或内核线程 | `{other['comm']}` | — | — | {other['cpu_s'] / r['wall_s']:.3f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print((out / "summary.md").read_text(), end="")
    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
