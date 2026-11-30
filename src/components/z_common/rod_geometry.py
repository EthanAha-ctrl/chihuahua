#!/usr/bin/env python3
"""The structure's STEP solids as rods of the rod graph: beam sections, and a rod writer.

The beam model needs a prismatic circular section, solid or hollow, for every member.
`read_sections` measures it from the member's STEP solid and rejects anything else.

Run as a command to write rods into a geometry directory: all of them at one radius, or
selected members at given radii. The rods run between the rod graph's nodes in the reference
pose, which needs no mass model and therefore no existing geometry.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from src.components.z_common.dog_description import DEFAULT_DESCRIPTION_PATH, DogDescription, load_dog_description
from src.components.z_common import mass_model as basic_motion
from src.components.z_common import rod_graph
from src.components.z_common import structure_geometry
from src.components.z_common.structure_geometry import STEP_SUFFIX, Section

M_TO_MM = 1000.0


def member_axes_mm(description: DogDescription) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per rod member: its two end points in the reference pose, in millimetres."""
    _g, pose, legs, head = basic_motion.reference_chains(description)
    nodes, members, skipped = rod_graph.rod_topology(pose, legs, head)
    if skipped:
        raise ValueError(f"rod graph members of zero length have no rod: {skipped}")
    return {name: (nodes[member.node_a].xyz_m * M_TO_MM, nodes[member.node_b].xyz_m * M_TO_MM)
            for name, member in members.items()}


def read_sections(description: DogDescription, directory: Path | None = None) -> dict[str, Section]:
    """The circular section of every member, measured from its STEP rod.

    `directory` defaults to the body description's geometry; a copy of it kept with a run can
    be read by naming it.
    """
    directory = description.build.structure_geometry_dir if directory is None else directory
    axes = member_axes_mm(description)
    files = structure_geometry.step_files(directory)
    missing, extra = sorted(set(axes) - set(files)), sorted(set(files) - set(axes))
    if missing or extra:
        raise ValueError(f"{directory}: STEP files do not match the rod graph members; "
                         f"missing {missing}, not a member {extra}")
    return {name: structure_geometry.measure_rod_section(files[name], start, end)
            for name, (start, end) in axes.items()}


def write_rods(description: DogDescription, sections: Mapping[str, Section], directory: Path) -> list[Path]:
    """Write the given members' rods into the directory, leaving its other files alone."""
    axes = member_axes_mm(description)
    unknown = sorted(set(sections) - set(axes))
    if unknown:
        raise ValueError(f"not a rod graph member: {unknown}")
    paths = []
    for name, section in sections.items():
        path = directory / f"{name}{STEP_SUFFIX}"
        structure_geometry.write_rod(path, *axes[name], section)
        paths.append(path)
    return paths


def parse_assignment(text: str) -> tuple[str, Section]:
    """`member=outer` or `member=outer,inner`, radii in millimetres."""
    name, separator, radii = text.partition("=")
    values = radii.split(",")
    if not separator or not name or len(values) not in (1, 2):
        raise argparse.ArgumentTypeError(f"expected MEMBER=OUTER or MEMBER=OUTER,INNER, got {text!r}")
    try:
        return name, Section(*(float(value) for value in values))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r}: {error}") from error


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--description", type=Path, default=DEFAULT_DESCRIPTION_PATH)
    parser.add_argument("--dir", type=Path, default=None,
                        help="Geometry directory to write into; default: the one the body description names.")
    parser.add_argument("--uniform-radius-mm", type=float, default=None,
                        help="Rewrite every member as a solid rod of this radius.")
    parser.add_argument("--set", dest="assignments", type=parse_assignment, action="append", default=[],
                        metavar="MEMBER=OUTER[,INNER]",
                        help="Rewrite one member with these radii in millimetres; repeatable.")
    args = parser.parse_args(argv)
    if args.uniform_radius_mm is None and not args.assignments:
        parser.error("nothing to write: give --uniform-radius-mm or --set")
    description = load_dog_description(args.description)
    directory = args.dir or description.build.structure_geometry_dir
    sections: dict[str, Section] = {}
    if args.uniform_radius_mm is not None:
        sections.update({name: Section(args.uniform_radius_mm) for name in member_axes_mm(description)})
    sections.update(dict(args.assignments))
    for path in write_rods(description, sections, directory):
        section = sections[path.stem]
        print(f"wrote {path}: outer {section.outer_radius_mm:g} mm, inner {section.inner_radius_mm:g} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
