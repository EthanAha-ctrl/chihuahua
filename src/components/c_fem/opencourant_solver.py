#!/usr/bin/env python3
"""Locate the locked OpenCourant install and run Starter, Engine and TH-to-CSV.

The solver is installed by `bash ci/bootstrap.sh` into `.tools/opencourant`
(version and SHA256 are locked in `ci/external-tools.toml`). Set
`OPENCOURANT_PATH` to use another install. `RAD_CFG_PATH` and `RAD_H3D_PATH`
are names read by the solver binaries themselves and are set here per process.
"""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OPENCOURANT_PATH = ROOT / ".tools/opencourant"
INSTALL_HINT = "install the locked solver with `bash ci/bootstrap.sh`, or set OPENCOURANT_PATH"
STARTER = "exec/starter_linux64_gf"
ENGINE = "exec/engine_linux64_gf"
TH_TO_CSV = "exec/th_to_csv_linux64_gf"
CONFIG_DIR = "hm_cfg_files"
LIBRARY_DIRS = ("extlib/hm_reader/linux64", "extlib/h3d/lib/linux64")


@dataclass(frozen=True)
class SolveResult:
    run_dir: Path
    starter_log: Path
    engine_log: Path
    th_to_csv_log: Path
    result_csv: Path
    engine_cycles: int


def opencourant_path(explicit: Path | None = None) -> Path:
    """Return the validated OpenCourant root: explicit, then OPENCOURANT_PATH, then .tools."""
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise RuntimeError(
            f"OpenCourant is locked for Linux x86_64 only; this is {platform.system()} {platform.machine()}"
        )
    if explicit is not None:
        path, source = Path(explicit), "--opencourant-path"
    elif os.environ.get("OPENCOURANT_PATH"):
        path, source = Path(os.environ["OPENCOURANT_PATH"]), "OPENCOURANT_PATH"
    else:
        path, source = DEFAULT_OPENCOURANT_PATH, "default install location"
    required = [path / STARTER, path / ENGINE, path / TH_TO_CSV]
    missing = [str(item) for item in required if not item.is_file()]
    missing += [str(path / item) for item in (CONFIG_DIR, *LIBRARY_DIRS) if not (path / item).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"OpenCourant not usable at {path} ({source}); missing: {', '.join(missing)}; {INSTALL_HINT}"
        )
    return path.resolve()


def solver_env(path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["OPENCOURANT_PATH"] = str(path)
    env["RAD_CFG_PATH"] = str(path / CONFIG_DIR)
    env["RAD_H3D_PATH"] = str(path / LIBRARY_DIRS[1])
    env.setdefault("OMP_STACKSIZE", "400m")
    env.setdefault("OMP_NUM_THREADS", "2")
    libraries = [str(path / item) for item in LIBRARY_DIRS]
    if env.get("LD_LIBRARY_PATH"):
        libraries.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(libraries)
    return env


def run_command(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(command, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(command)}; see {log_path}")


def normal_termination(path: Path) -> bool:
    return "NORMAL TERMINATION" in path.read_text(encoding="utf-8", errors="ignore")


def engine_cycles(path: Path) -> int:
    marker = "TOTAL NUMBER OF CYCLES"
    for line in reversed(path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        if marker in line:
            return int(line.rsplit(":", 1)[1].strip())
    raise RuntimeError(f"{marker} not found in {path}")


def solve(run_dir: Path, run_name: str, path: Path | None = None) -> SolveResult:
    """Run Starter, Engine and TH-to-CSV for `<run_name>_0000.rad` / `_0001.rad` in run_dir."""
    root = opencourant_path(path)
    run_dir = Path(run_dir).resolve()
    starter_deck = run_dir / f"{run_name}_0000.rad"
    engine_deck = run_dir / f"{run_name}_0001.rad"
    for deck in (starter_deck, engine_deck):
        if not deck.is_file():
            raise FileNotFoundError(f"solver deck not found: {deck}")
    env = solver_env(root)
    result = SolveResult(
        run_dir=run_dir,
        starter_log=run_dir / "starter.log",
        engine_log=run_dir / "engine.log",
        th_to_csv_log=run_dir / "th_to_csv.log",
        result_csv=run_dir / f"{run_name}T01.csv",
        engine_cycles=0,
    )
    # A stale history from an earlier run must never be read as this run's result.
    for stale in (run_dir / f"{run_name}T01", result.result_csv):
        stale.unlink(missing_ok=True)
    run_command([str(root / STARTER), "-i", starter_deck.name], run_dir, env, result.starter_log)
    run_command([str(root / ENGINE), "-i", engine_deck.name], run_dir, env, result.engine_log)
    if not normal_termination(result.engine_log):
        raise RuntimeError(f"Engine did not report NORMAL TERMINATION; see {result.engine_log}")
    run_command([str(root / TH_TO_CSV), f"{run_name}T01"], run_dir, env, result.th_to_csv_log)
    if not result.result_csv.is_file():
        raise RuntimeError(f"TH-to-CSV produced no {result.result_csv}; see {result.th_to_csv_log}")
    return SolveResult(**{**result.__dict__, "engine_cycles": engine_cycles(result.engine_log)})


def add_solver_arguments(parser) -> None:
    parser.add_argument(
        "--solve",
        action="store_true",
        help="Run OpenCourant Starter, Engine and TH-to-CSV on the written deck.",
    )
    parser.add_argument(
        "--opencourant-path",
        type=Path,
        default=None,
        help="OpenCourant root; default: $OPENCOURANT_PATH, then .tools/opencourant from ci/bootstrap.sh.",
    )
