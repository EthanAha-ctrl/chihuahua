import dataclasses
import math
import tempfile
import unittest
from pathlib import Path

import cadquery as cq
import numpy as np

from src.components.z_common import mass_model
from src.components.z_common import rod_geometry
from src.components.z_common import rod_graph
from src.components.z_common import structure_geometry
from src.components.z_common.structure_geometry import Section

REPO_ROOT = Path(__file__).resolve().parents[1]
MEMBER = "front_left_lower"
_CACHE: dict = {}


def inputs():
    """The body description and its catalog, loaded once for the module."""
    if not _CACHE:
        description = mass_model.load_dog_description(REPO_ROOT / "vendor/reference/urdf/chihuahua/lists.md")
        _CACHE["description"] = description
        _CACHE["catalog"] = mass_model.load_catalog(
            REPO_ROOT / "vendor/components/material/lists.md",
            REPO_ROOT / "vendor/components/joint/lists.md",
            REPO_ROOT / "vendor/components/battery/lists.md",
            **description.catalog_selection(),
        )
    return _CACHE["description"], _CACHE["catalog"]


def with_geometry(directory: Path):
    """The body description pointed at another geometry directory."""
    description, _catalog = inputs()
    return dataclasses.replace(description, build=dataclasses.replace(description.build, structure_geometry_dir=directory))


class SectionTest(unittest.TestCase):
    def test_solid_and_hollow_circle_properties(self):
        solid, tube = Section(5.0), Section(5.0, 4.0)
        self.assertAlmostEqual(solid.area_mm2, math.pi * 25.0)
        self.assertAlmostEqual(solid.bending_inertia_mm4, math.pi / 4.0 * 625.0)
        self.assertAlmostEqual(solid.polar_inertia_mm4, 2.0 * solid.bending_inertia_mm4)
        self.assertAlmostEqual(solid.transverse_shear_factor, 4.0 / 3.0)
        self.assertAlmostEqual(tube.area_mm2, math.pi * 9.0)
        self.assertAlmostEqual(tube.bending_inertia_mm4, math.pi / 4.0 * (625.0 - 256.0))
        # A thin tube carries transverse shear at twice the mean stress.
        self.assertAlmostEqual(Section(5.0, 4.999).transverse_shear_factor, 2.0, places=3)

    def test_inner_radius_must_be_smaller_than_outer(self):
        for outer, inner in ((5.0, 5.0), (5.0, 6.0), (5.0, -1.0)):
            with self.assertRaises(ValueError):
                Section(outer, inner)


class RodRoundTripTest(unittest.TestCase):
    def test_tracked_geometry_holds_one_circular_rod_per_member(self):
        description, _catalog = inputs()
        sections = rod_geometry.read_sections(description)
        self.assertEqual(set(sections), set(rod_geometry.member_axes_mm(description)))
        self.assertEqual(set(sections), {part.name for part in mass_model.structure_parts()})

    def test_written_rods_are_read_back(self):
        description, _catalog = inputs()
        wanted = {name: Section(9.0, 7.0) for name in rod_geometry.member_axes_mm(description)}
        wanted[MEMBER] = Section(6.5)
        with tempfile.TemporaryDirectory() as tmp:
            rod_geometry.write_rods(description, wanted, Path(tmp))
            for name, section in rod_geometry.read_sections(description, Path(tmp)).items():
                self.assertAlmostEqual(section.outer_radius_mm, wanted[name].outer_radius_mm, places=4, msg=name)
                self.assertAlmostEqual(section.inner_radius_mm, wanted[name].inner_radius_mm, places=4, msg=name)

    def test_command_rewrites_only_the_named_members(self):
        description, _catalog = inputs()
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(rod_geometry.main(["--dir", tmp, "--uniform-radius-mm", "6"]), 0)
            before = (Path(tmp) / "front_left_toe.step").read_bytes()
            self.assertEqual(rod_geometry.main(["--dir", tmp, "--set", f"{MEMBER}=8,6.5"]), 0)
            sections = rod_geometry.read_sections(description, Path(tmp))
            self.assertAlmostEqual(sections[MEMBER].outer_radius_mm, 8.0, places=4)
            self.assertAlmostEqual(sections[MEMBER].inner_radius_mm, 6.5, places=4)
            self.assertEqual((Path(tmp) / "front_left_toe.step").read_bytes(), before)

    def test_command_rejects_unknown_members_and_bad_radii(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as raised:
                rod_geometry.main(["--dir", tmp, "--set", "tail=5"])
            self.assertIn("tail", str(raised.exception))
            for bad in ("front_left_toe", "front_left_toe=5,6", "front_left_toe=a"):
                with self.assertRaises(SystemExit):
                    rod_geometry.main(["--dir", tmp, "--set", bad])


class MassFromGeometryTest(unittest.TestCase):
    """The mass model takes every structural mass property from the STEP solids."""

    def build(self, description, yaw_deg: float = 0.0, pitch_deg: float = 0.0):
        _description, catalog = inputs()
        return mass_model.build_mass_model("geometry_test", description, catalog,
                                           mass_model.BasicMotionAssumptions(), yaw_deg, pitch_deg)

    def test_structural_mass_is_density_times_solid_volume(self):
        description, catalog = inputs()
        density = catalog.materials[catalog.structural_material].density_kg_m3
        solids = structure_geometry.read_solids(
            description.build.structure_geometry_dir, {part.name for part in mass_model.structure_parts()})
        elements = {element.name: element for element in self.build(description).elements}
        for part in mass_model.structure_parts():
            self.assertEqual(elements[part.element].kind, "structure")
            self.assertAlmostEqual(elements[part.element].mass_kg, density * solids[part.name].volume_m3, places=12)

    def test_heavier_rod_changes_mass_and_only_its_own(self):
        description, _catalog = inputs()
        base = {element.name: element.mass_kg for element in self.build(description).elements}
        with tempfile.TemporaryDirectory() as tmp:
            sections = rod_geometry.read_sections(description)
            sections[MEMBER] = Section(2.0 * sections[MEMBER].outer_radius_mm)
            rod_geometry.write_rods(description, sections, Path(tmp))
            changed = {element.name: element.mass_kg for element in self.build(with_geometry(Path(tmp))).elements}
        for name, mass in base.items():
            if name == f"{MEMBER}_link":
                self.assertAlmostEqual(changed[name], 4.0 * mass, places=9)
            else:
                self.assertAlmostEqual(changed[name], mass, places=9, msg=name)

    def test_parts_move_rigidly_with_their_links(self):
        # A rod's centre of mass stays on the midpoint of its member, and its inertia about
        # the member axis stays what it is, whatever the pose.
        description, catalog = inputs()
        density = catalog.materials[catalog.structural_material].density_kg_m3
        for yaw_deg, pitch_deg in ((0.0, 0.0), (25.0, -12.0)):
            model = self.build(description, yaw_deg, pitch_deg)
            rod_model = rod_graph.build_whole_body_rod_model(model)
            nodes = {node.name: node.xyz_m for node in rod_model.nodes}
            members = {member.name: member for member in rod_model.members}
            elements = {element.name: element for element in model.elements}
            for part in mass_model.structure_parts():
                member, element = members[part.name], elements[part.element]
                start, end = nodes[member.node_a], nodes[member.node_b]
                np.testing.assert_allclose(element.com_m, 0.5 * (start + end), atol=1.0e-9, err_msg=part.name)
                axis = (end - start) / np.linalg.norm(end - start)
                radius = math.sqrt(element.mass_kg / (density * math.pi * np.linalg.norm(end - start)))
                self.assertAlmostEqual(float(axis @ element.inertia_kg_m2 @ axis),
                                       0.5 * element.mass_kg * radius ** 2, delta=1.0e-12, msg=part.name)

    def test_off_axis_part_keeps_its_place_on_its_link(self):
        # A solid that is not on its member axis still turns with its link: here a block set
        # 10 mm to the side of the shank keeps its distance from the knee and from the toe joint.
        description, _catalog = inputs()
        start, end = rod_geometry.member_axes_mm(description)[MEMBER]
        direction = (end - start) / np.linalg.norm(end - start)
        helper = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        sideways = np.cross(direction, helper)
        centre = 0.5 * (start + end) + 10.0 * sideways / np.linalg.norm(sideways)
        block = cq.Workplane("XY").box(8.0, 8.0, 8.0).translate(tuple(centre)).val()
        with tempfile.TemporaryDirectory() as tmp:
            rod_geometry.write_rods(description, rod_geometry.read_sections(description), Path(tmp))
            cq.exporters.export(cq.Workplane("XY").add(block), str(Path(tmp) / f"{MEMBER}.step"))
            moved = with_geometry(Path(tmp))
            distances = []
            for yaw_deg, pitch_deg in ((0.0, 0.0), (25.0, -12.0)):
                model = self.build(moved, yaw_deg, pitch_deg)
                element = next(item for item in model.elements if item.name == f"{MEMBER}_link")
                chain = model.legs["front_left"]
                distances.append((np.linalg.norm(element.com_m - chain.knee),
                                  np.linalg.norm(element.com_m - chain.toe_joint)))
            np.testing.assert_allclose(distances[0], distances[1], atol=1.0e-9)
            self.assertGreater(distances[0][0], 0.010)

    def test_geometry_directory_must_hold_exactly_the_structural_parts(self):
        description, _catalog = inputs()
        with tempfile.TemporaryDirectory() as tmp:
            rod_geometry.write_rods(description, rod_geometry.read_sections(description), Path(tmp))
            (Path(tmp) / f"{MEMBER}.step").unlink()
            with self.assertRaises(ValueError) as raised:
                self.build(with_geometry(Path(tmp)))
            self.assertIn(MEMBER, str(raised.exception))
        with self.assertRaises(FileNotFoundError) as raised:
            self.build(with_geometry(Path("/nonexistent/structure")))
        self.assertIn("build.structure_geometry", str(raised.exception))


class RodSectionRejectionTest(unittest.TestCase):
    """Each case replaces one member's rod in an otherwise valid directory."""

    def directory_with(self, tmp: Path, solid: cq.Shape | None, drop: bool = False, extra: str | None = None) -> Path:
        description, _catalog = inputs()
        rod_geometry.write_rods(description, {name: Section(6.0) for name in rod_geometry.member_axes_mm(description)}, tmp)
        path = tmp / f"{MEMBER}.step"
        if drop:
            path.unlink()
        if solid is not None:
            cq.exporters.export(cq.Workplane("XY").add(solid), str(path))
        if extra is not None:
            (tmp / f"{extra}.step").write_bytes((tmp / "front_left_toe.step").read_bytes())
        return tmp

    def axis(self) -> tuple[np.ndarray, float, np.ndarray]:
        description, _catalog = inputs()
        start, end = rod_geometry.member_axes_mm(description)[MEMBER]
        length = float(np.linalg.norm(end - start))
        return start, length, (end - start) / length

    def assert_rejected(self, directory: Path, *fragments: str) -> None:
        description, _catalog = inputs()
        with self.assertRaises(ValueError) as raised:
            rod_geometry.read_sections(description, directory)
        for fragment in fragments:
            self.assertIn(fragment, str(raised.exception))

    def test_missing_member_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_rejected(self.directory_with(Path(tmp), None, drop=True), "missing", MEMBER)

    def test_file_that_is_no_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_rejected(self.directory_with(Path(tmp), None, extra="tail"), "not a member", "tail")

    def test_square_section(self):
        start, length, direction = self.axis()
        plane = cq.Plane(origin=tuple(start), normal=tuple(direction))
        box = cq.Workplane(plane).rect(10.0, 10.0).extrude(length).val()
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_rejected(self.directory_with(Path(tmp), box), MEMBER, "not a circle")

    def test_tapered_rod(self):
        start, length, direction = self.axis()
        cone = cq.Solid.makeCone(6.0, 3.0, length, cq.Vector(*start), cq.Vector(*direction))
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_rejected(self.directory_with(Path(tmp), cone), MEMBER, "section changes along the member")

    def test_rod_off_the_member_axis(self):
        start, length, direction = self.axis()
        helper = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        sideways = np.cross(direction, helper)
        shifted = start + 2.0 * sideways / np.linalg.norm(sideways)
        rod = cq.Solid.makeCylinder(6.0, length, cq.Vector(*shifted), cq.Vector(*direction))
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_rejected(self.directory_with(Path(tmp), rod), MEMBER, "off the member axis")

    def test_rod_longer_than_the_member(self):
        start, length, direction = self.axis()
        rod = cq.Solid.makeCylinder(6.0, 1.2 * length, cq.Vector(*start), cq.Vector(*direction))
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_rejected(self.directory_with(Path(tmp), rod), MEMBER, "does not run exactly from node to node")


if __name__ == "__main__":
    unittest.main()
