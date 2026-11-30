#!/usr/bin/env python3
"""Mesh convergence of the snapshot FEM: one snapshot solved at several element lengths."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.components.z_common.dog_description import DEFAULT_DESCRIPTION_PATH
from src.components.z_common import mass_model as basic_motion
from src.components.c_fem import opencourant_snapshot as snapshot_fem
from src.components.c_fem import opencourant_solver as solver

DEFAULT_OUT_ROOT = Path("artifacts/fem/mesh_convergence")


@dataclass(frozen=True)
class ConvergenceResult:
    element_length_mm: float
    run_dir: Path
    solver_nodes: int
    beam_elements: int
    engine_cycles: int
    settled: bool
    max_displacement_mm: float
    max_abs_strain: float
    max_abs_stress_mpa: float
    hottest_element: str


def run_one(
    args: argparse.Namespace,
    description: object,
    catalog: basic_motion.PhysicalCatalog,
    snapshot_path: Path,
    opencourant_path: Path,
    element_length_mm: float,
) -> ConvergenceResult:
    label = f"{element_length_mm:g}mm".replace(".", "p")
    run_dir = args.out_root / snapshot_path.stem / f"element_{label}"
    case = snapshot_fem.build_snapshot_case(
        description,
        catalog,
        snapshot_path,
        run_dir,
        target_element_length_mm=element_length_mm,
        uniform_radius_mm=args.uniform_radius_mm,
        ramp_ms=args.ramp_ms,
        duration_ms=args.duration_ms,
    )
    snapshot_fem.write_case(case)
    results = snapshot_fem.solve_case(case, opencourant_path)
    if not results["settled"]:
        raise RuntimeError(f"{run_dir}: the static solution has not settled; rerun with a larger --duration-ms")
    return ConvergenceResult(
        element_length_mm=element_length_mm,
        run_dir=run_dir,
        solver_nodes=len(case.deck.node_ids),
        beam_elements=len(case.deck.members),
        engine_cycles=results["engine_cycles"],
        settled=results["settled"],
        max_displacement_mm=results["max_displacement_mm"],
        max_abs_strain=results["max_abs_outer_fiber_strain"],
        max_abs_stress_mpa=results["max_abs_outer_fiber_stress_mpa"],
        hottest_element=results["hottest_element"],
    )


def result_rows(results: list[ConvergenceResult]) -> list[dict]:
    fields = list(ConvergenceResult.__dataclass_fields__)
    return [{field: (str(item.run_dir) if field == "run_dir" else getattr(item, field)) for field in fields}
            for item in results]


def write_summary_csv(results: list[ConvergenceResult], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ConvergenceResult.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(result_rows(results))


def write_summary_yaml(results: list[ConvergenceResult], path: Path) -> None:
    path.write_text(yaml.safe_dump({"mesh_convergence": result_rows(results)}, sort_keys=False), encoding="utf-8")


def write_convergence_plot(results: list[ConvergenceResult], path: Path) -> None:
    ordered = sorted(results, key=lambda item: item.element_length_mm)
    x = np.array([item.element_length_mm for item in ordered], dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2), dpi=130)
    fig.patch.set_facecolor("#fbfbf8")
    series = (
        ([item.max_abs_stress_mpa for item in ordered], "max outer-fiber stress [MPa]", "stress", "#b91c1c"),
        ([item.max_displacement_mm for item in ordered], "max displacement [mm]", "displacement", "#dc2626"),
        ([item.beam_elements for item in ordered], "beam elements", "mesh size", "#1f2937"),
    )
    for ax, (values, ylabel, title, color) in zip(axes, series):
        ax.grid(color="#d9d9d9", linewidth=0.55, alpha=0.55)
        ax.set_xlabel("target element length [mm]")
        ax.invert_xaxis()
        ax.plot(x, np.array(values, dtype=float), marker="o", color=color, linewidth=2.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    fig.suptitle("Snapshot FEM mesh convergence", fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=None,
                        help="Snapshot file written by b. Default: simulate the jump and use --criterion.")
    parser.add_argument("--criterion", choices=snapshot_fem.CRITERIA, default=snapshot_fem.CRITERIA[0],
                        help="Without --snapshot: which of the jump's snapshots to use.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--opencourant-path",
        type=Path,
        default=None,
        help="OpenCourant root; default: $OPENCOURANT_PATH, then .tools/opencourant from ci/bootstrap.sh.",
    )
    parser.add_argument("--element-lengths-mm", type=float, nargs="+", default=[16.0, 8.0, 4.0])
    parser.add_argument("--description", type=Path, default=DEFAULT_DESCRIPTION_PATH)
    parser.add_argument("--materials", type=Path, default=basic_motion.DEFAULT_MATERIALS_PATH)
    parser.add_argument("--actuators", type=Path, default=basic_motion.DEFAULT_ACTUATORS_PATH)
    parser.add_argument("--batteries", type=Path, default=basic_motion.DEFAULT_BATTERIES_PATH)
    parser.add_argument("--uniform-radius-mm", type=float, default=None)
    parser.add_argument("--ramp-ms", type=float, default=snapshot_fem.DEFAULT_RAMP_MS)
    parser.add_argument("--duration-ms", type=float, default=snapshot_fem.DEFAULT_DURATION_MS)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    opencourant_path = solver.opencourant_path(args.opencourant_path)
    description, catalog = snapshot_fem.load_inputs(args)
    snapshot_path = args.snapshot or snapshot_fem.jump_snapshot_paths(args.criterion)[0]
    out_dir = args.out_root / snapshot_path.stem
    results = [run_one(args, description, catalog, snapshot_path, opencourant_path, element_length_mm)
               for element_length_mm in args.element_lengths_mm]
    write_summary_csv(results, out_dir / "mesh_convergence_summary.csv")
    write_summary_yaml(results, out_dir / "mesh_convergence_summary.yaml")
    write_convergence_plot(results, out_dir / "mesh_convergence_summary.png")

    for item in results:
        print(
            f"{item.element_length_mm:g} mm | elements={item.beam_elements} | "
            f"stress={item.max_abs_stress_mpa:.6g} MPa | displacement={item.max_displacement_mm:.6g} mm | "
            f"hot={item.hottest_element}"
        )
    print(f"summary: {out_dir / 'mesh_convergence_summary.csv'}")
    print(f"plot: {out_dir / 'mesh_convergence_summary.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
