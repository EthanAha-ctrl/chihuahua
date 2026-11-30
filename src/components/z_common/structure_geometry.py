"""STEP solids of the structural parts: the only source of the structure's geometry.

A geometry directory holds one STEP file per structural part, named `<part>.step`. Each file
is one solid, drawn in millimetres in the reference pose of the body. This module reads a
directory once per process and returns, for every part, the solid's volume, centroid and
second moments; it also measures and writes circular rods. It knows nothing about the body
it is used for: callers say which parts they expect and where a rod runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

MM_TO_M = 1.0e-3
STEP_SUFFIX = ".step"
# Stations along a rod, as fractions of its length, where its section is measured.
STATIONS = (0.1, 0.5, 0.9)
AXIS_TOLERANCE_MM = 0.01
RELATIVE_TOLERANCE = 1.0e-3


@dataclass(frozen=True)
class SolidProperties:
    """Geometric properties of one part's solid in the reference pose, in metres.

    `second_moments_m5` is the integral of (r·r I − r rᵀ) over the volume, about the
    centroid; times a density it is the inertia tensor.
    """

    name: str
    path: Path
    volume_m3: float
    centroid_m: np.ndarray
    second_moments_m5: np.ndarray


@dataclass(frozen=True)
class Section:
    """Circular section, hollow when the inner radius is positive."""

    outer_radius_mm: float
    inner_radius_mm: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.inner_radius_mm < self.outer_radius_mm:
            raise ValueError(f"need 0 <= inner radius ({self.inner_radius_mm} mm) < outer radius ({self.outer_radius_mm} mm)")

    @property
    def area_mm2(self) -> float:
        return math.pi * (self.outer_radius_mm ** 2 - self.inner_radius_mm ** 2)

    @property
    def bending_inertia_mm4(self) -> float:
        return math.pi / 4.0 * (self.outer_radius_mm ** 4 - self.inner_radius_mm ** 4)

    @property
    def polar_inertia_mm4(self) -> float:
        return 2.0 * self.bending_inertia_mm4

    @property
    def transverse_shear_factor(self) -> float:
        """Peak over mean transverse shear stress: 4/3 for a solid circle, 2 for a thin tube."""
        outer, inner = self.outer_radius_mm, self.inner_radius_mm
        return 4.0 / 3.0 * (outer * outer + outer * inner + inner * inner) / (outer * outer + inner * inner)


def step_files(directory: Path) -> dict[str, Path]:
    """The directory's STEP files by part name."""
    if not directory.is_dir():
        raise FileNotFoundError(
            f"structure geometry directory not found: {directory}; it is named by build.structure_geometry "
            "in the body description and holds one STEP file per structural part"
        )
    return {path.stem: path for path in sorted(directory.iterdir()) if path.suffix.lower() == STEP_SUFFIX}


def _load_solid(path: Path):
    import cadquery as cq

    solids = cq.importers.importStep(str(path)).solids().vals()
    if len(solids) != 1:
        raise ValueError(f"{path}: holds {len(solids)} solids, expected one")
    return solids[0]


@lru_cache(maxsize=None)
def _read_solids(directory: str, stamps: tuple[tuple[str, int, int], ...]) -> dict[str, SolidProperties]:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    result = {}
    for name, _mtime, _size in stamps:
        path = Path(directory) / f"{name}{STEP_SUFFIX}"
        solid = _load_solid(path)
        properties = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid.wrapped, properties)
        volume_mm3 = float(properties.Mass())
        if volume_mm3 <= 0.0:
            raise ValueError(f"{path}: solid has no volume")
        centre = properties.CentreOfMass()
        matrix = properties.MatrixOfInertia()  # about the centroid, per unit density
        second_moments = np.array([[matrix.Value(row, col) for col in (1, 2, 3)] for row in (1, 2, 3)])
        result[name] = SolidProperties(
            name=name,
            path=path,
            volume_m3=volume_mm3 * MM_TO_M ** 3,
            centroid_m=np.array([centre.X(), centre.Y(), centre.Z()]) * MM_TO_M,
            second_moments_m5=second_moments * MM_TO_M ** 5,
        )
    return result


def read_solids(directory: Path, expected: set[str]) -> dict[str, SolidProperties]:
    """Properties of every part's solid. The directory must hold exactly the expected parts.

    Reading is cached for the process and repeated only when a file changes.
    """
    files = step_files(directory)
    missing, extra = sorted(expected - set(files)), sorted(set(files) - expected)
    if missing or extra:
        raise ValueError(f"{directory}: STEP files do not match the structural parts; "
                         f"missing {missing}, not a part {extra}")
    stamps = tuple((name, path.stat().st_mtime_ns, path.stat().st_size) for name, path in files.items())
    return _read_solids(str(directory.resolve()), stamps)


def _measure_station(solid, origin: np.ndarray, direction: np.ndarray) -> tuple[float, float, float, float, float]:
    """Cut the solid with the plane through `origin` normal to `direction`.

    Returns area, the cut's centroid offset from `origin`, its largest radius about the centroid,
    and the largest and smallest second moment of area about in-plane axes through the centroid.
    """
    import cadquery as cq
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    extent = 4.0 * max(solid.BoundingBox().DiagonalLength, 1.0)
    plane = cq.Face.makePlane(extent, extent, basePnt=cq.Vector(*origin), dir=cq.Vector(*direction))
    cut = solid.intersect(plane)
    faces = cut.Faces()
    if len(faces) != 1:
        raise ValueError(f"the section has {len(faces)} separate faces, expected one")
    properties = GProp_GProps()
    BRepGProp.SurfaceProperties_s(cut.wrapped, properties)
    centre = properties.CentreOfMass()
    centroid = np.array([centre.X(), centre.Y(), centre.Z()])
    matrix = properties.MatrixOfInertia()  # about the centroid, per unit area density
    inertia = np.array([[matrix.Value(row, col) for col in (1, 2, 3)] for row in (1, 2, 3)])
    # In-plane second moments: eigenvalues of the tensor restricted to the section plane.
    helper = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(direction, helper)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    basis = np.array([u, v])
    moments = np.linalg.eigvalsh(basis @ inertia @ basis.T)
    boundary = np.array([[point.x, point.y, point.z]
                         for edge in cut.Edges()
                         for point in (edge.positionAt(float(s)) for s in np.linspace(0.0, 1.0, 25))])
    outer_radius = float(np.linalg.norm(boundary - centroid, axis=1).max())
    return (float(properties.Mass()), float(np.linalg.norm(centroid - origin)), outer_radius,
            float(moments[1]), float(moments[0]))


def measure_rod_section(path: Path, start_mm: np.ndarray, end_mm: np.ndarray) -> Section:
    """Section of a STEP rod that runs from `start_mm` to `end_mm`.

    The solid must be prismatic along that axis, centred on it, exactly as long as it, and
    its section a circle or a concentric ring; anything else raises ValueError.
    """
    solid = _load_solid(path)
    length = float(np.linalg.norm(end_mm - start_mm))
    direction = (end_mm - start_mm) / length
    measured = []
    try:
        for station in STATIONS:
            area, offset, outer_radius, largest, smallest = _measure_station(
                solid, start_mm + station * length * direction, direction)
            if offset > AXIS_TOLERANCE_MM:
                raise ValueError(f"section centre is {offset:.3f} mm off the member axis at {station:.0%} of its length")
            measured.append((area, outer_radius, largest, smallest))
        areas, radii = [item[0] for item in measured], [item[1] for item in measured]
        if (max(areas) - min(areas) > RELATIVE_TOLERANCE * max(areas)
                or max(radii) - min(radii) > RELATIVE_TOLERANCE * max(radii)):
            raise ValueError(f"section changes along the member: areas {[f'{a:.3f}' for a in areas]} mm², "
                             f"outer radii {[f'{r:.3f}' for r in radii]} mm")
        area, outer_radius, largest, smallest = measured[len(measured) // 2]
        inner_squared = outer_radius ** 2 - area / math.pi
        if inner_squared < -RELATIVE_TOLERANCE * outer_radius ** 2:
            raise ValueError(f"section area {area:.3f} mm² exceeds the circle of its outer radius {outer_radius:.3f} mm")
        inner_radius = math.sqrt(inner_squared) if inner_squared > RELATIVE_TOLERANCE * outer_radius ** 2 else 0.0
        section = Section(outer_radius, inner_radius)
        expected = section.bending_inertia_mm4
        if abs(largest - expected) > RELATIVE_TOLERANCE * expected or abs(smallest - expected) > RELATIVE_TOLERANCE * expected:
            raise ValueError(
                f"section is not a circle or a concentric ring: second moments {smallest:.2f} and {largest:.2f} mm⁴, "
                f"a ring of the same area and outer radius has {expected:.2f} mm⁴"
            )
        volume = float(solid.Volume())
        if abs(volume - area * length) > RELATIVE_TOLERANCE * area * length:
            raise ValueError(f"volume {volume:.2f} mm³ differs from section area times member length "
                             f"{area * length:.2f} mm³; the solid does not run exactly from node to node")
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    return section


def write_rod(path: Path, start_mm: np.ndarray, end_mm: np.ndarray, section: Section) -> None:
    """Write a straight cylinder or tube from `start_mm` to `end_mm` as a STEP solid."""
    import cadquery as cq

    length = float(np.linalg.norm(end_mm - start_mm))
    origin, direction = cq.Vector(*start_mm), cq.Vector(*((end_mm - start_mm) / length))
    solid = cq.Solid.makeCylinder(section.outer_radius_mm, length, origin, direction)
    if section.inner_radius_mm > 0.0:
        solid = solid.cut(cq.Solid.makeCylinder(section.inner_radius_mm, length, origin, direction))
    path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(cq.Workplane("XY").add(solid), str(path))
