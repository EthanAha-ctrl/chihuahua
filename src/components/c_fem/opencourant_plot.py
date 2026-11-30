#!/usr/bin/env python3
"""Render a solved OpenCourant beam-deck time history as stress maps (GIF and poster).

Each beam element is drawn with its section radius and coloured by the magnitude of its
outer-fibre strain. The poster is the last frame, which is the settled state of a static run.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Circle, Polygon
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np
from PIL import Image

from src.components.c_fem import opencourant_deck as beam_deck
from src.components.c_fem.opencourant_results import (
    STRAIN_SOURCE,
    beam_element_key,
    current_coords_mm,
    element_radius_mm,
    initial_coords_mm,
    load_beam_resultant_strains,
    parse_displacement_history,
    result_metrics,
)


def absolute_seismic_cmap() -> LinearSegmentedColormap:
    colors = plt.get_cmap("seismic")(np.linspace(0.5, 1.0, 256))
    return LinearSegmentedColormap.from_list("absolute_seismic_tension", colors)


def set_equal_3d(ax: Any, coords: np.ndarray) -> None:
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = max(float((maxs - mins).max()), 1.0)
    radius = 0.58 * span
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(max(0.0, center[2] - radius * 0.72), center[2] + radius * 0.84)
    try:
        ax.set_box_aspect((1, 1, 0.60), zoom=1.20)
    except TypeError:
        ax.set_box_aspect((1, 1, 0.60))


def project_point(xyz: np.ndarray, view: str) -> tuple[float, float]:
    if view == "side":
        return float(xyz[0]), float(xyz[2])
    if view == "top":
        return float(xyz[0]), float(xyz[1])
    raise ValueError(f"unknown projection view: {view}")


def set_equal_2d(ax: Any, points: np.ndarray, view: str) -> None:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = max(float((maxs - mins).max()), 1.0)
    radius = 0.56 * span
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("z [mm]" if view == "side" else "y [mm]")
    ax.grid(color="#d9d9d9", linewidth=0.5, alpha=0.55)


def projected_cylinder_patches(
    start: tuple[float, float],
    end: tuple[float, float],
    radius_mm: float,
) -> tuple[list[Any], list[np.ndarray]]:
    p0 = np.array(start, dtype=float)
    p1 = np.array(end, dtype=float)
    segment = p1 - p0
    length = float(np.linalg.norm(segment))
    radius = max(float(radius_mm), 0.25)
    if length <= 1.0e-9:
        return [Circle(p0, radius)], []

    normal = np.array([-segment[1], segment[0]], dtype=float) / length
    corners = np.vstack([p0 + normal * radius, p1 + normal * radius, p1 - normal * radius, p0 - normal * radius])
    patches = [
        Polygon(corners, closed=True, joinstyle="miter"),
        Circle(p0, radius),
        Circle(p1, radius),
    ]
    seams = [
        np.vstack([p0 - normal * radius, p0 + normal * radius]),
        np.vstack([p1 - normal * radius, p1 + normal * radius]),
    ]
    return patches, seams


def add_projected_cylinder_collection(
    ax: Any,
    cylinders: list[tuple[tuple[float, float], tuple[float, float], float]],
    facecolors: list[Any],
    edgecolor: str,
    linewidth: float,
    alpha: float,
    zorder: int,
    mesh_lines: bool,
) -> None:
    patches: list[Any] = []
    patch_colors: list[Any] = []
    seam_segments: list[np.ndarray] = []
    for (start, end, radius_mm), facecolor in zip(cylinders, facecolors):
        cylinder_patches, seams = projected_cylinder_patches(start, end, radius_mm)
        patches.extend(cylinder_patches)
        patch_colors.extend([facecolor] * len(cylinder_patches))
        if mesh_lines:
            seam_segments.extend(seams)
    if patches:
        ax.add_collection(
            PatchCollection(
                patches,
                match_original=False,
                facecolors=patch_colors,
                edgecolors=edgecolor,
                linewidths=linewidth,
                alpha=alpha,
                zorder=zorder,
            )
        )
    if mesh_lines and seam_segments:
        ax.add_collection(
            LineCollection(
                seam_segments,
                colors=edgecolor,
                linewidths=max(0.28, linewidth * 0.85),
                alpha=min(1.0, alpha + 0.08),
                zorder=zorder + 0.04,
            )
        )


def cylinder_frame_3d(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length <= 1.0e-9:
        return None
    axis = axis / length
    reference = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(axis, reference))) > 0.90:
        reference = np.array([0.0, 1.0, 0.0], dtype=float)
    normal_a = np.cross(axis, reference)
    normal_a_norm = float(np.linalg.norm(normal_a))
    if normal_a_norm <= 1.0e-9:
        return None
    normal_a = normal_a / normal_a_norm
    normal_b = np.cross(axis, normal_a)
    return axis, normal_a, normal_b


def cylinder_mesh_3d(
    start: np.ndarray,
    end: np.ndarray,
    radius_mm: float,
    sides: int = 10,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    frame = cylinder_frame_3d(start, end)
    radius = max(float(radius_mm), 0.25)
    if frame is None:
        return [], []
    _axis, normal_a, normal_b = frame
    angles = np.linspace(0.0, 2.0 * math.pi, max(6, sides), endpoint=False)
    ring_start = np.array([start + radius * (math.cos(angle) * normal_a + math.sin(angle) * normal_b) for angle in angles])
    ring_end = np.array([end + radius * (math.cos(angle) * normal_a + math.sin(angle) * normal_b) for angle in angles])

    faces: list[np.ndarray] = []
    seams: list[np.ndarray] = []
    side_count = len(angles)
    for idx in range(side_count):
        nxt = (idx + 1) % side_count
        faces.append(np.vstack([ring_start[idx], ring_start[nxt], ring_end[nxt], ring_end[idx]]))
        seams.append(np.vstack([ring_start[idx], ring_start[nxt]]))
        seams.append(np.vstack([ring_end[idx], ring_end[nxt]]))
    faces.append(ring_start[::-1])
    faces.append(ring_end)
    return faces, seams


def add_cylinder_mesh_3d_collection(
    ax: Any,
    cylinders: list[tuple[np.ndarray, np.ndarray, float]],
    facecolors: list[Any],
    edgecolor: str,
    linewidth: float,
    alpha: float,
    zorder: int,
    sides: int = 10,
) -> None:
    faces: list[np.ndarray] = []
    colors: list[Any] = []
    seams: list[np.ndarray] = []
    for (start, end, radius_mm), color in zip(cylinders, facecolors):
        item_faces, item_seams = cylinder_mesh_3d(start, end, radius_mm, sides=sides)
        faces.extend(item_faces)
        colors.extend([color] * len(item_faces))
        seams.extend(item_seams)
    if faces:
        poly = Poly3DCollection(
            faces,
            facecolors=colors,
            edgecolors=edgecolor,
            linewidths=linewidth,
            alpha=alpha,
            zorder=zorder,
        )
        poly.set_zsort("average")
        ax.add_collection3d(poly)
    if seams:
        ax.add_collection3d(
            Line3DCollection(
                seams,
                colors=edgecolor,
                linewidths=max(0.18, linewidth * 0.72),
                alpha=min(1.0, alpha + 0.08),
                zorder=zorder + 1,
            )
        )


def frame_element_strains(
    deck: beam_deck.BeamDeck,
    coords_mm: dict[str, np.ndarray],
    frame_idx: int,
    element_strains: dict[str, np.ndarray],
) -> dict[str, float]:
    _ = deck, coords_mm
    return {name: float(values[frame_idx]) for name, values in element_strains.items()}


def draw_tension_3d(
    ax: Any,
    deck: beam_deck.BeamDeck,
    displacements: dict[str, np.ndarray],
    frame_idx: int,
    strain_norm: float,
    element_strains: dict[str, np.ndarray] | None = None,
) -> tuple[str, float]:
    initial = initial_coords_mm(deck)
    coords = current_coords_mm(deck, displacements, frame_idx)
    strains = frame_element_strains(deck, coords, frame_idx, element_strains)
    hottest_name = max(strains, key=lambda name: abs(strains[name]))
    hottest_strain = strains[hottest_name]
    cmap = absolute_seismic_cmap()
    norm = Normalize(vmin=0.0, vmax=strain_norm)

    cylinders: list[tuple[np.ndarray, np.ndarray, float]] = []
    colors: list[Any] = []
    for item in deck.members:
        cylinders.append((coords[item.node_a_name], coords[item.node_b_name], element_radius_mm(item)))
        colors.append(cmap(norm(abs(strains[beam_element_key(item)]))))
    add_cylinder_mesh_3d_collection(
        ax,
        cylinders,
        colors,
        edgecolor="#172033",
        linewidth=0.18,
        alpha=0.96,
        zorder=4,
        sides=10,
    )

    solver_points = np.array([coords[name] for name in deck.node_ids], dtype=float)
    ax.scatter(
        solver_points[:, 0],
        solver_points[:, 1],
        solver_points[:, 2],
        s=4.0,
        c="#111827",
        alpha=0.42,
        depthshade=False,
        zorder=6,
    )
    joint_points = np.array([coords[node.name] for node in deck.rod_model.nodes], dtype=float)
    ax.scatter(
        joint_points[:, 0],
        joint_points[:, 1],
        joint_points[:, 2],
        s=24,
        c="#f8fafc",
        edgecolors="#111827",
        linewidths=0.65,
        alpha=0.96,
        depthshade=False,
        zorder=7,
    )
    contact_points = np.array([coords[node.name] for node in deck.rod_model.nodes if node.contact_candidate], dtype=float)
    if len(contact_points):
        ax.scatter(
            contact_points[:, 0],
            contact_points[:, 1],
            contact_points[:, 2],
            s=64,
            marker="v",
            c="none",
            edgecolors="#f97316",
            linewidths=1.25,
            depthshade=False,
            zorder=8,
        )

    all_coords = np.vstack([np.array(list(initial.values()), dtype=float), solver_points])
    set_equal_3d(ax, all_coords)
    ax.view_init(elev=28.0, azim=-42.0)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_zlabel("z [mm]")
    ax.grid(color="#d9d9d9", linewidth=0.45, alpha=0.35)
    try:
        ax.xaxis.pane.set_facecolor((0.98, 0.98, 0.96, 0.22))
        ax.yaxis.pane.set_facecolor((0.98, 0.98, 0.96, 0.22))
        ax.zaxis.pane.set_facecolor((0.98, 0.98, 0.96, 0.22))
    except AttributeError:
        pass
    return hottest_name, hottest_strain


def draw_tension_projection(
    ax: Any,
    deck: beam_deck.BeamDeck,
    displacements: dict[str, np.ndarray],
    frame_idx: int,
    view: str,
    strain_norm: float,
    element_strains: dict[str, np.ndarray] | None = None,
) -> tuple[str, float]:
    initial = initial_coords_mm(deck)
    coords = current_coords_mm(deck, displacements, frame_idx)
    strains = frame_element_strains(deck, coords, frame_idx, element_strains)
    hottest_name = max(strains, key=lambda name: abs(strains[name]))
    hottest_strain = strains[hottest_name]
    cmap = absolute_seismic_cmap()
    norm = Normalize(vmin=0.0, vmax=strain_norm)

    initial_cylinders = [
        (
            project_point(initial[item.node_a_name], view),
            project_point(initial[item.node_b_name], view),
            element_radius_mm(item),
        )
        for item in deck.members
    ]
    add_projected_cylinder_collection(
        ax,
        initial_cylinders,
        ["#d7dce3"] * len(initial_cylinders),
        edgecolor="#aeb7c2",
        linewidth=0.36,
        alpha=0.20,
        zorder=1,
        mesh_lines=False,
    )

    deformed_cylinders: list[tuple[tuple[float, float], tuple[float, float], float]] = []
    deformed_colors: list[Any] = []
    for item in deck.members:
        a = project_point(coords[item.node_a_name], view)
        b = project_point(coords[item.node_b_name], view)
        strain = strains[beam_element_key(item)]
        deformed_cylinders.append((a, b, element_radius_mm(item)))
        deformed_colors.append(cmap(norm(abs(strain))))
    add_projected_cylinder_collection(
        ax,
        deformed_cylinders,
        deformed_colors,
        edgecolor="#1f2937",
        linewidth=0.52,
        alpha=0.96,
        zorder=4,
        mesh_lines=True,
    )

    node_points = np.array([project_point(coords[name], view) for name in deck.node_ids], dtype=float)
    ax.scatter(node_points[:, 0], node_points[:, 1], s=5.2, c="#111827", alpha=0.55, zorder=5)
    joint_points = np.array(
        [project_point(coords[node.name], view) for node in deck.rod_model.nodes],
        dtype=float,
    )
    ax.scatter(
        joint_points[:, 0],
        joint_points[:, 1],
        s=18,
        c="#f8fafc",
        edgecolors="#111827",
        linewidths=0.55,
        alpha=0.95,
        zorder=6,
    )
    contact_points = np.array(
        [project_point(coords[node.name], view) for node in deck.rod_model.nodes if node.contact_candidate],
        dtype=float,
    )
    if len(contact_points):
        ax.scatter(
            contact_points[:, 0],
            contact_points[:, 1],
            s=58,
            marker="v",
            c="none",
            edgecolors="#f97316",
            linewidths=1.2,
            zorder=7,
        )

    all_points = np.vstack(
        [
            np.array([project_point(xyz, view) for xyz in initial.values()], dtype=float),
            node_points,
        ]
    )
    set_equal_2d(ax, all_points, view)
    ax.set_title("side tension/bend map x-z" if view == "side" else "top tension/bend map x-y", fontsize=11)
    return hottest_name, hottest_strain


def add_seismic_strain_colorbar(fig: Any, strain_norm: float, rect: tuple[float, float, float, float]) -> None:
    cmap = absolute_seismic_cmap()
    norm = Normalize(vmin=0.0, vmax=strain_norm)
    cax = fig.add_axes(rect)
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    colorbar.set_label("absolute outer-fiber strain | white=0, red=tension/load hot", fontsize=8.5)
    colorbar.set_ticks([0.0, strain_norm])
    colorbar.ax.set_xticklabels(["0", f"{strain_norm:.1e}"])
    colorbar.ax.tick_params(labelsize=7.5, pad=1)


def render_result_frame(
    deck: beam_deck.BeamDeck,
    global_history: dict[str, np.ndarray],
    displacements: dict[str, np.ndarray],
    reactions: dict[str, np.ndarray],
    metrics: dict[str, np.ndarray],
    frame_idx: int,
    strain_norm: float,
    element_strains: dict[str, np.ndarray] | None = None,
    strain_source: str = STRAIN_SOURCE,
) -> Image.Image:
    time = global_history["time"]
    max_disp = metrics["max_disp"]

    fig = plt.figure(figsize=(12.8, 7.2), dpi=110)
    fig.patch.set_facecolor("#fbfbf8")
    gs = fig.add_gridspec(1, 2, wspace=0.18, left=0.06, right=0.98, top=0.87, bottom=0.10)
    ax_side = fig.add_subplot(gs[0, 0])
    ax_top = fig.add_subplot(gs[0, 1])

    hot_side, hot_side_strain = draw_tension_projection(
        ax_side, deck, displacements, frame_idx, "side", strain_norm, element_strains
    )
    hot_top, hot_top_strain = draw_tension_projection(
        ax_top, deck, displacements, frame_idx, "top", strain_norm, element_strains
    )
    _hot_name, hot_strain = (
        (hot_side, hot_side_strain) if abs(hot_side_strain) >= abs(hot_top_strain) else (hot_top, hot_top_strain)
    )

    fig.suptitle(
        "OpenCourant snapshot static load case | "
        f"t={time[frame_idx]:.3f} ms | max disp={max_disp[frame_idx]:.2f} mm | "
        f"max |fiber strain|={abs(hot_strain):.3e} | {strain_source}",
        fontsize=12.5,
        y=0.965,
    )
    add_seismic_strain_colorbar(fig, strain_norm, (0.34, 0.035, 0.32, 0.018))
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def make_result_gif(
    deck: beam_deck.BeamDeck, t01_csv: Path, gif_path: Path, poster_path: Path, frames: int, duration_ms: int
) -> None:
    global_history, displacements, reactions = parse_displacement_history(t01_csv, deck.node_ids)
    _beam_stresses_mpa, element_strains = load_beam_resultant_strains(t01_csv, deck)
    metrics = result_metrics(displacements, reactions, element_strains)
    strain_norm = max(float(np.nanmax(metrics["max_abs_strain"])), 1.0e-6)
    sample_idx = np.linspace(0, len(global_history["time"]) - 1, max(1, frames)).round().astype(int)
    images = [
        render_result_frame(
            deck,
            global_history,
            displacements,
            reactions,
            metrics,
            int(idx),
            strain_norm,
            element_strains,
            STRAIN_SOURCE,
        )
        for idx in sample_idx
    ]
    poster_idx = len(global_history["time"]) - 1  # the settled state
    poster = render_result_frame(
        deck,
        global_history,
        displacements,
        reactions,
        metrics,
        poster_idx,
        strain_norm,
        element_strains,
        STRAIN_SOURCE,
    )
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    poster.save(poster_path)
    images[0].save(gif_path, save_all=True, append_images=images[1:], duration=max(20, duration_ms), loop=0)


def render_result_3d_frame(
    deck: beam_deck.BeamDeck,
    global_history: dict[str, np.ndarray],
    displacements: dict[str, np.ndarray],
    reactions: dict[str, np.ndarray],
    metrics: dict[str, np.ndarray],
    frame_idx: int,
    strain_norm: float,
    element_strains: dict[str, np.ndarray] | None = None,
    strain_source: str = STRAIN_SOURCE,
) -> Image.Image:
    _ = reactions
    time = global_history["time"]
    max_disp = metrics["max_disp"]

    fig = plt.figure(figsize=(12.8, 7.2), dpi=110)
    fig.patch.set_facecolor("#fbfbf8")
    ax = fig.add_subplot(111, projection="3d")
    _hot_name, hot_strain = draw_tension_3d(ax, deck, displacements, frame_idx, strain_norm, element_strains)
    fig.suptitle(
        "OpenCourant snapshot static load case, 3D | "
        f"t={time[frame_idx]:.3f} ms | max disp={max_disp[frame_idx]:.2f} mm | "
        f"max |fiber strain|={abs(hot_strain):.3e} | {strain_source}",
        fontsize=12.5,
        y=0.965,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.14)
    add_seismic_strain_colorbar(fig, strain_norm, (0.34, 0.045, 0.32, 0.018))
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def make_result_3d_gif(
    deck: beam_deck.BeamDeck, t01_csv: Path, gif_path: Path, poster_path: Path, frames: int, duration_ms: int
) -> None:
    global_history, displacements, reactions = parse_displacement_history(t01_csv, deck.node_ids)
    _beam_stresses_mpa, element_strains = load_beam_resultant_strains(t01_csv, deck)
    metrics = result_metrics(displacements, reactions, element_strains)
    strain_norm = max(float(np.nanmax(metrics["max_abs_strain"])), 1.0e-6)
    sample_idx = np.linspace(0, len(global_history["time"]) - 1, max(1, frames)).round().astype(int)
    images = [
        render_result_3d_frame(
            deck,
            global_history,
            displacements,
            reactions,
            metrics,
            int(idx),
            strain_norm,
            element_strains,
            STRAIN_SOURCE,
        )
        for idx in sample_idx
    ]
    poster_idx = len(global_history["time"]) - 1  # the settled state
    poster = render_result_3d_frame(
        deck,
        global_history,
        displacements,
        reactions,
        metrics,
        poster_idx,
        strain_norm,
        element_strains,
        STRAIN_SOURCE,
    )
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    poster.save(poster_path)
    images[0].save(gif_path, save_all=True, append_images=images[1:], duration=max(20, duration_ms), loop=0)


