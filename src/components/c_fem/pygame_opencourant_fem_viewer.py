#!/usr/bin/env python3
"""Interactive pygame viewer for a solved OpenCourant snapshot FEM case."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from matplotlib import colormaps

try:
    import pygame
except ModuleNotFoundError as exc:
    raise SystemExit("pygame is required. Install dependencies with: uv sync") from exc

from src.components.z_common.dog_description import DEFAULT_DESCRIPTION_PATH, load_dog_description
from src.components.z_common import mass_model as basic_motion
from src.components.c_fem import opencourant_results as results
from src.components.c_fem import opencourant_snapshot as fem
RUN_DIR_DEFAULT = Path("artifacts/fem/snapshot/jump_peak_actuator_torque")
GROUND_FORCE_COLOR = (255, 184, 103)
# Length of the arrow drawn for the largest ground force.
GROUND_FORCE_ARROW_M = 0.08
CMAP = colormaps["seismic"]
Point2 = tuple[int, int]
Color = tuple[int, int, int]


@dataclass
class Camera:
    yaw: float = math.radians(-42.0)
    pitch: float = math.radians(34.0)
    distance: float = 1.25
    target: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.16], dtype=float))
    focal: float = 620.0


@dataclass
class DrawCommand:
    depth: float
    kind: str
    points: tuple[Point2, ...]
    color: Color
    width: int = 1
    label: str = ""


@dataclass
class HoverItem:
    label: str
    point: Point2
    depth: float
    distance_px: float


@dataclass
class ViewerState:
    camera: Camera
    frame_idx: int = 0
    paused: bool = False
    playback_speed: float = 1.0
    accumulator: float = 0.0
    show_help: bool = True
    show_mesh: bool = True
    show_nodes: bool = True
    show_solver_nodes: bool = False
    show_grid: bool = True
    show_loads: bool = True
    hover: HoverItem | None = None


@dataclass
class FemViewerData:
    case: fem.SnapshotCase
    global_history: dict[str, np.ndarray]
    displacements: dict[str, np.ndarray]
    reactions: dict[str, np.ndarray]
    metrics: dict[str, np.ndarray]
    strain_norm: float
    element_strains: dict[str, np.ndarray]
    element_stresses_mpa: dict[str, np.ndarray]
    strain_source: str
    ground_forces: tuple[fem.LoadPart, ...]
    force_norm_n: float


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def camera_basis(camera: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cp = math.cos(camera.pitch)
    sp = math.sin(camera.pitch)
    cy = math.cos(camera.yaw)
    sy = math.sin(camera.yaw)
    camera_pos = camera.target + camera.distance * np.array([cp * cy, cp * sy, sp], dtype=float)
    forward = camera.target - camera_pos
    forward = forward / max(float(np.linalg.norm(forward)), 1.0e-12)
    right = np.array([-sy, cy, 0.0], dtype=float)
    up = np.cross(right, forward)
    up = up / max(float(np.linalg.norm(up)), 1.0e-12)
    return camera_pos, right, up, forward


def project(point: np.ndarray, camera: Camera, screen_size: tuple[int, int]) -> tuple[Point2, float] | None:
    camera_pos, right, up, forward = camera_basis(camera)
    rel = point - camera_pos
    x = float(np.dot(rel, right))
    y = float(np.dot(rel, up))
    z = float(np.dot(rel, forward))
    if z <= 0.02:
        return None
    width, height = screen_size
    scale = camera.focal / z
    return (int(width * 0.5 + x * scale), int(height * 0.56 - y * scale)), z


def project_points(
    points: Iterable[np.ndarray], camera: Camera, screen_size: tuple[int, int]
) -> tuple[tuple[Point2, ...], float] | None:
    projected: list[Point2] = []
    depths: list[float] = []
    for point in points:
        out = project(point, camera, screen_size)
        if out is None:
            return None
        point2, depth = out
        projected.append(point2)
        depths.append(depth)
    return tuple(projected), float(np.mean(depths))


def color_for_strain(strain: float, strain_norm: float) -> Color:
    value = 0.5 + 0.5 * abs(strain) / max(strain_norm, 1.0e-12)
    rgba = CMAP(max(0.0, min(1.0, value)))
    return tuple(int(max(0.0, min(1.0, channel)) * 255) for channel in rgba[:3])


def add_line(
    commands: list[DrawCommand],
    camera: Camera,
    screen_size: tuple[int, int],
    a: np.ndarray,
    b: np.ndarray,
    color: Color,
    width: int = 1,
) -> None:
    out = project_points((a, b), camera, screen_size)
    if out is None:
        return
    points, depth = out
    commands.append(DrawCommand(depth, "line", points, color, width))


def add_projected_arrow(
    commands: list[DrawCommand],
    camera: Camera,
    screen_size: tuple[int, int],
    start_m: np.ndarray,
    end_m: np.ndarray,
    color: Color,
    width: int,
) -> None:
    out = project_points((start_m, end_m), camera, screen_size)
    if out is None:
        return
    points, depth = out
    start2, end2 = points
    commands.append(DrawCommand(depth, "line", (start2, end2), color, width))

    dx = end2[0] - start2[0]
    dy = end2[1] - start2[1]
    length = math.hypot(dx, dy)
    if length < 1.0:
        return
    ux = dx / length
    uy = dy / length
    px = -uy
    py = ux
    head = max(7.0, 4.0 + 2.2 * width)
    spread = 0.55 * head
    left = (int(end2[0] - ux * head + px * spread), int(end2[1] - uy * head + py * spread))
    right = (int(end2[0] - ux * head - px * spread), int(end2[1] - uy * head - py * spread))
    commands.append(DrawCommand(depth, "line", (end2, left), color, width))
    commands.append(DrawCommand(depth, "line", (end2, right), color, width))


def add_grid(commands: list[DrawCommand], camera: Camera, screen_size: tuple[int, int], center: np.ndarray) -> None:
    span = 0.80
    step = 0.10
    origin_x = round(float(center[0]) / step) * step
    origin_y = round(float(center[1]) / step) * step
    for idx in range(-6, 7):
        offset = idx * step
        add_line(
            commands,
            camera,
            screen_size,
            np.array([origin_x - span, origin_y + offset, 0.0], dtype=float),
            np.array([origin_x + span, origin_y + offset, 0.0], dtype=float),
            (42, 48, 56),
            1,
        )
        add_line(
            commands,
            camera,
            screen_size,
            np.array([origin_x + offset, origin_y - span, 0.0], dtype=float),
            np.array([origin_x + offset, origin_y + span, 0.0], dtype=float),
            (42, 48, 56),
            1,
        )


def add_element_wire_command(
    commands: list[DrawCommand],
    camera: Camera,
    screen_size: tuple[int, int],
    start_mm: np.ndarray,
    end_mm: np.ndarray,
    color: Color,
    show_mesh: bool,
) -> None:
    if not show_mesh:
        return
    start_m = start_mm * 0.001
    end_m = end_mm * 0.001
    out = project_points((start_m, end_m), camera, screen_size)
    if out is None:
        return
    points, depth = out
    commands.append(DrawCommand(depth, "line", points, color, 4))


def add_circle_command(
    commands: list[DrawCommand],
    camera: Camera,
    screen_size: tuple[int, int],
    point_m: np.ndarray,
    radius: int,
    color: Color,
    label: str = "",
) -> Point2 | None:
    out = project(point_m, camera, screen_size)
    if out is None:
        return None
    point2, depth = out
    commands.append(DrawCommand(depth, "circle", (point2,), color, radius, label=label))
    return point2


def add_ring_command(
    commands: list[DrawCommand],
    camera: Camera,
    screen_size: tuple[int, int],
    point_m: np.ndarray,
    radius: int,
    color: Color,
    label: str = "",
) -> Point2 | None:
    out = project(point_m, camera, screen_size)
    if out is None:
        return None
    point2, depth = out
    commands.append(DrawCommand(depth, "ring", (point2,), color, radius, label=label))
    return point2


def render_commands(screen: pygame.Surface, commands: list[DrawCommand]) -> None:
    for command in sorted(commands, key=lambda item: item.depth, reverse=True):
        if command.kind == "poly":
            pygame.draw.polygon(screen, command.color, command.points)
        elif command.kind == "line":
            pygame.draw.line(screen, command.color, command.points[0], command.points[1], command.width)
        elif command.kind == "circle":
            pygame.draw.circle(screen, command.color, command.points[0], command.width)
        elif command.kind == "ring":
            pygame.draw.circle(screen, command.color, command.points[0], command.width, max(2, command.width // 4))


def current_coords_mm(data: FemViewerData, frame_idx: int) -> dict[str, np.ndarray]:
    return results.current_coords_mm(data.case.deck, data.displacements, frame_idx)


def current_element_strains(data: FemViewerData, coords: dict[str, np.ndarray], frame_idx: int) -> dict[str, float]:
    _ = coords
    return {name: float(values[frame_idx]) for name, values in data.element_strains.items()}


def load_fraction(data: FemViewerData, frame_idx: int) -> float:
    """How much of the load set is applied at a frame: it ramps up, then holds."""
    return min(1.0, float(data.global_history["time"][frame_idx]) / data.case.ramp_ms)


def ground_force_arrow_m(force_n: np.ndarray, force_norm_n: float, fraction: float) -> np.ndarray:
    """Arrow drawn for a ground force, in metres: along the force, longest for the largest force."""
    magnitude = float(np.linalg.norm(force_n))
    if magnitude <= 0.0 or force_norm_n <= 0.0:
        return np.zeros(3)
    return force_n / magnitude * GROUND_FORCE_ARROW_M * fraction * magnitude / force_norm_n


def add_ground_force_commands(
    commands: list[DrawCommand],
    data: FemViewerData,
    state: ViewerState,
    coords: dict[str, np.ndarray],
    screen_size: tuple[int, int],
    mouse_pos: tuple[int, int],
    hover_candidates: list[HoverItem],
) -> None:
    if not state.show_loads:
        return
    fraction = load_fraction(data, state.frame_idx)
    for load in data.ground_forces:
        tip_m = coords[load.node] * 0.001
        arrow_m = ground_force_arrow_m(load.force_n, data.force_norm_n, fraction)
        if not np.any(arrow_m):
            continue
        # The arrow ends on the node it pushes.
        add_projected_arrow(commands, state.camera, screen_size, tip_m - arrow_m, tip_m, GROUND_FORCE_COLOR, 4)
        point2 = add_ring_command(commands, state.camera, screen_size, tip_m, 8, GROUND_FORCE_COLOR, label=load.node)
        if point2 is not None:
            hover_candidates.append(hover_item(
                f"{load.node} ground force {fraction * float(np.linalg.norm(load.force_n)):.1f} N", point2, mouse_pos))


def make_scene_commands(
    data: FemViewerData,
    state: ViewerState,
    screen_size: tuple[int, int],
    mouse_pos: tuple[int, int],
) -> list[DrawCommand]:
    coords = current_coords_mm(data, state.frame_idx)
    strains = current_element_strains(data, coords, state.frame_idx)
    commands: list[DrawCommand] = []
    center_m = np.array(list(coords.values()), dtype=float).mean(axis=0) * 0.001
    if state.show_grid:
        add_grid(commands, state.camera, screen_size, center_m)

    for item in data.case.deck.members:
        color = color_for_strain(strains[results.beam_element_key(item)], data.strain_norm)
        add_element_wire_command(
            commands,
            state.camera,
            screen_size,
            coords[item.node_a_name],
            coords[item.node_b_name],
            color,
            state.show_mesh,
        )

    hover_candidates: list[HoverItem] = []
    if state.show_solver_nodes:
        for node_name in data.case.deck.node_ids:
            point2 = add_circle_command(
                commands,
                state.camera,
                screen_size,
                coords[node_name] * 0.001,
                2,
                (13, 17, 23),
                label=node_name,
            )
            if point2 is not None:
                hover_candidates.append(hover_item(node_name, point2, mouse_pos))

    if state.show_nodes:
        for node in data.case.deck.rod_model.nodes:
            color = (249, 250, 252)
            if node.contact_candidate:
                color = (255, 184, 103)
            point2 = add_circle_command(
                commands,
                state.camera,
                screen_size,
                coords[node.name] * 0.001,
                5 if not node.contact_candidate else 6,
                color,
                label=node.name,
            )
            if point2 is not None:
                hover_candidates.append(hover_item(node.name, point2, mouse_pos))

    add_ground_force_commands(commands, data, state, coords, screen_size, mouse_pos, hover_candidates)

    state.hover = min(hover_candidates, key=lambda item: item.distance_px) if hover_candidates else None
    if state.hover and state.hover.distance_px > 18.0:
        state.hover = None
    if state.hover is not None:
        commands.append(DrawCommand(state.hover.depth, "circle", (state.hover.point,), (255, 255, 255), 8))
    return commands


def hover_item(label: str, point: Point2, mouse_pos: tuple[int, int]) -> HoverItem:
    dx = point[0] - mouse_pos[0]
    dy = point[1] - mouse_pos[1]
    return HoverItem(label=label, point=point, depth=0.0, distance_px=math.hypot(dx, dy))


def draw_panel(screen: pygame.Surface, font: pygame.font.Font, small_font: pygame.font.Font, data: FemViewerData, state: ViewerState, fps: float) -> None:
    panel_width = 640
    panel_height = 254 if state.show_help else 162
    panel = pygame.Rect(16, 16, panel_width, panel_height)
    pygame.draw.rect(screen, (19, 23, 29), panel, border_radius=8)
    pygame.draw.rect(screen, (78, 89, 102), panel, width=1, border_radius=8)

    time_ms = data.global_history["time"][state.frame_idx]
    max_disp = data.metrics["max_disp"][state.frame_idx]
    max_strain = data.metrics["max_abs_strain"][state.frame_idx]
    max_stress = 0.0
    if data.element_stresses_mpa:
        max_stress = max(abs(float(values[state.frame_idx])) for values in data.element_stresses_mpa.values())
    lines = [
        "OpenCourant FEM pygame viewer",
        (
            f"frame {state.frame_idx + 1}/{len(data.global_history['time'])} | "
            f"t={time_ms:.3f} ms | disp={max_disp:.3f} mm | strain={max_strain:.3e}"
        ),
        (
            f"{data.case.deck.material.name} | elements={len(data.case.deck.members)} | "
            f"nodes={len(data.case.deck.node_ids)} | {'paused' if state.paused else 'play'} x{state.playback_speed:.2g} | fps {fps:4.1f}"
        ),
    ]
    source_line = f"strain source: {data.strain_source}"
    if data.element_stresses_mpa:
        source_line += f" | max stress={max_stress:.2f} MPa"
    lines.append(source_line)
    if data.ground_forces:
        lines.append(
            f"ground forces {'on' if state.show_loads else 'off'} | largest {data.force_norm_n:.1f} N | "
            f"applied {100 * load_fraction(data, state.frame_idx):.0f}%"
        )
    if state.hover is not None:
        lines.append(f"hover: {state.hover.label}")
    if state.show_help:
        lines.extend(
            [
                "mouse drag: rotate camera | wheel: zoom | p: screenshot",
                "space: pause/play | left/right: step | home/end: first/last",
                "m: mesh elements | n: joint nodes | s: solver nodes | t: ground forces | g: grid | h: help | q/esc: quit",
            ]
        )
    y = panel.y + 14
    for idx, line in enumerate(lines):
        surface = (font if idx == 0 else small_font).render(line, True, (231, 235, 240))
        screen.blit(surface, (panel.x + 14, y))
        y += 30 if idx == 0 else 24


def draw_seismic_legend(screen: pygame.Surface, small_font: pygame.font.Font, data: FemViewerData) -> None:
    width, height = screen.get_size()
    bar_width = 360
    bar_height = 16
    x = width - bar_width - 28
    y = height - 52
    panel = pygame.Rect(x - 12, y - 28, bar_width + 24, 66)
    pygame.draw.rect(screen, (19, 23, 29), panel, border_radius=7)
    pygame.draw.rect(screen, (78, 89, 102), panel, width=1, border_radius=7)
    legend_title = "absolute beam strain" if data.element_strains else "absolute strain proxy"
    title = small_font.render(legend_title, True, (231, 235, 240))
    screen.blit(title, (x, y - 24))
    for idx in range(bar_width):
        t = 0.5 + 0.5 * idx / max(bar_width - 1, 1)
        rgba = CMAP(t)
        color = tuple(int(channel * 255) for channel in rgba[:3])
        pygame.draw.line(screen, color, (x + idx, y), (x + idx, y + bar_height), 1)
    pygame.draw.rect(screen, (220, 226, 235), pygame.Rect(x, y, bar_width, bar_height), width=1)
    tick_labels = [
        ("0", x),
        ("tension/load hot", x + bar_width - 158),
    ]
    for label, tx in tick_labels:
        surface = small_font.render(label, True, (231, 235, 240))
        screen.blit(surface, (tx, y + bar_height + 5))
    max_label = small_font.render(f"{data.strain_norm:.1e}", True, (180, 188, 200))
    screen.blit(max_label, (x + bar_width - max_label.get_width(), y - 24))


def default_result_csv(run_dir: Path, run_name: str) -> Path:
    return run_dir / f"{run_name}T01.csv"


def load_case(args: argparse.Namespace) -> fem.SnapshotCase:
    description = load_dog_description(args.description)
    catalog = basic_motion.load_catalog(args.materials, args.actuators, args.batteries, **description.catalog_selection())
    return fem.load_case_from_run_dir(args.run_dir, description, catalog)


def load_viewer_data(args: argparse.Namespace) -> FemViewerData:
    case = load_case(args)
    result_csv = args.result_csv or default_result_csv(args.run_dir, case.deck.run_name)
    if not result_csv.is_file():
        raise SystemExit(
            f"result CSV not found: {result_csv}; solve the case with "
            "`uv run python -m src.components.c_fem.opencourant_snapshot --solve`"
        )
    global_history, displacements, reactions = results.parse_displacement_history(result_csv, case.deck.node_ids)
    element_stresses_mpa, element_strains = results.load_beam_resultant_strains(result_csv, case.deck)
    metrics = results.result_metrics(displacements, reactions, element_strains)
    ground_forces = tuple(part for part in case.load_parts if part.kind == "contact")
    return FemViewerData(
        case=case,
        global_history=global_history,
        displacements=displacements,
        reactions=reactions,
        metrics=metrics,
        strain_norm=max(float(np.nanmax(metrics["max_abs_strain"])), 1.0e-6),
        element_strains=element_strains,
        element_stresses_mpa=element_stresses_mpa,
        strain_source=results.STRAIN_SOURCE,
        ground_forces=ground_forces,
        force_norm_n=max((float(np.linalg.norm(part.force_n)) for part in ground_forces), default=0.0),
    )


def fit_camera_to_case(camera: Camera, data: FemViewerData) -> None:
    coords = np.array(list(results.initial_coords_mm(data.case.deck).values()), dtype=float) * 0.001
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = max(float((maxs - mins).max()), 0.25)
    camera.target = center
    camera.distance = max(1.35, span * 2.25)


def save_screenshot(screen: pygame.Surface, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(screen, path)
    print(f"saved screenshot: {path}")


def handle_key(event: pygame.event.Event, state: ViewerState, frame_count: int) -> bool:
    if event.key in {pygame.K_ESCAPE, pygame.K_q}:
        return False
    if event.key == pygame.K_SPACE:
        state.paused = not state.paused
    elif event.key == pygame.K_LEFT:
        state.paused = True
        state.frame_idx = max(0, state.frame_idx - 1)
    elif event.key == pygame.K_RIGHT:
        state.paused = True
        state.frame_idx = min(frame_count - 1, state.frame_idx + 1)
    elif event.key == pygame.K_HOME:
        state.paused = True
        state.frame_idx = 0
    elif event.key == pygame.K_END:
        state.paused = True
        state.frame_idx = frame_count - 1
    elif event.key in {pygame.K_EQUALS, pygame.K_PLUS}:
        state.playback_speed = min(8.0, state.playback_speed * 1.25)
    elif event.key == pygame.K_MINUS:
        state.playback_speed = max(0.125, state.playback_speed / 1.25)
    elif event.key == pygame.K_h:
        state.show_help = not state.show_help
    elif event.key == pygame.K_m:
        state.show_mesh = not state.show_mesh
    elif event.key == pygame.K_n:
        state.show_nodes = not state.show_nodes
    elif event.key == pygame.K_s:
        state.show_solver_nodes = not state.show_solver_nodes
    elif event.key == pygame.K_t:
        state.show_loads = not state.show_loads
    elif event.key == pygame.K_g:
        state.show_grid = not state.show_grid
    return True


def render_once(screen: pygame.Surface, font: pygame.font.Font, small_font: pygame.font.Font, data: FemViewerData, state: ViewerState, mouse_pos: tuple[int, int], fps: float) -> None:
    screen.fill((12, 15, 19))
    commands = make_scene_commands(data, state, screen.get_size(), mouse_pos)
    render_commands(screen, commands)
    draw_panel(screen, font, small_font, data, state, fps)
    draw_seismic_legend(screen, small_font, data)
    pygame.display.flip()


def run_viewer(args: argparse.Namespace) -> None:
    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    pygame.init()
    pygame.display.set_caption("FEM OpenCourant FEM viewer")
    screen = pygame.display.set_mode((args.width, args.height))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Menlo,Consolas,monospace", 24)
    small_font = pygame.font.SysFont("Menlo,Consolas,monospace", 19)
    data = load_viewer_data(args)
    camera = Camera()
    fit_camera_to_case(camera, data)
    state = ViewerState(camera=camera, paused=args.paused, frame_idx=args.frame)

    frame_count = len(data.global_history["time"])
    state.frame_idx = max(0, min(frame_count - 1, state.frame_idx))
    dragging = False
    last_mouse = (0, 0)
    screenshot_path = args.screenshot
    running = True
    headless_frames = 0

    while running:
        dt = clock.tick(args.fps) / 1000.0
        mouse_pos = pygame.mouse.get_pos()
        if not state.paused and frame_count > 1:
            state.accumulator += dt * args.fps * state.playback_speed
            while state.accumulator >= 1.0:
                state.frame_idx = (state.frame_idx + 1) % frame_count
                state.accumulator -= 1.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_p:
                    screenshot_path = args.run_dir / "pygame_opencourant_fem_viewer_screenshot.png"
                else:
                    running = handle_key(event, state, frame_count)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    dragging = True
                    last_mouse = event.pos
                elif event.button == 4:
                    state.camera.distance = max(0.20, state.camera.distance * 0.92)
                elif event.button == 5:
                    state.camera.distance = min(4.00, state.camera.distance * 1.08)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                dx = event.pos[0] - last_mouse[0]
                dy = event.pos[1] - last_mouse[1]
                state.camera.yaw = wrap_angle(state.camera.yaw - dx * 0.008)
                state.camera.pitch = max(math.radians(-82.0), min(math.radians(82.0), state.camera.pitch - dy * 0.006))
                last_mouse = event.pos

        render_once(screen, font, small_font, data, state, mouse_pos, clock.get_fps())
        if screenshot_path is not None:
            save_screenshot(screen, screenshot_path)
            screenshot_path = None
            if args.headless:
                running = False

        headless_frames += 1
        if args.headless and headless_frames >= args.max_headless_frames:
            running = False

    pygame.quit()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR_DEFAULT,
                        help="Run directory of a solved snapshot case.")
    parser.add_argument("--result-csv", type=Path, default=None)
    parser.add_argument("--description", type=Path, default=DEFAULT_DESCRIPTION_PATH)
    parser.add_argument("--materials", type=Path, default=basic_motion.DEFAULT_MATERIALS_PATH)
    parser.add_argument("--actuators", type=Path, default=basic_motion.DEFAULT_ACTUATORS_PATH)
    parser.add_argument("--batteries", type=Path, default=basic_motion.DEFAULT_BATTERIES_PATH)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--screenshot", type=Path, default=None)
    parser.add_argument("--max-headless-frames", type=int, default=2)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    run_viewer(build_arg_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
