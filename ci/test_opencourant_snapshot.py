import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.components.z_common import mass_model
from src.components.b_mujoco_sim import fem_snapshot
from src.components.c_fem import opencourant_results as results
from src.components.c_fem import opencourant_snapshot as snapshot_fem
from src.components.c_fem import opencourant_solver as solver
from src.components.z_common import rod_geometry

REPO_ROOT = Path(__file__).resolve().parents[1]
_TMP: tempfile.TemporaryDirectory | None = None
_PATHS: dict[str, Path] | None = None


def snapshot_paths() -> dict[str, Path]:
    """Snapshot file per criterion; the jump is simulated once for the whole module."""
    global _TMP, _PATHS
    if _PATHS is None:
        _TMP = tempfile.TemporaryDirectory()
        _PATHS = {}
        for path in fem_snapshot.export_jump_snapshots(Path(_TMP.name) / "snapshots"):
            for item in json.loads(path.read_text(encoding="utf-8"))["criteria"]:
                _PATHS[item["criterion"]] = path
    return _PATHS


def tearDownModule() -> None:
    if _TMP is not None:
        _TMP.cleanup()


def inputs():
    description = mass_model.load_dog_description(REPO_ROOT / "vendor/reference/urdf/chihuahua/lists.md")
    catalog = mass_model.load_catalog(
        REPO_ROOT / "vendor/components/material/lists.md",
        REPO_ROOT / "vendor/components/joint/lists.md",
        REPO_ROOT / "vendor/components/battery/lists.md",
        **description.catalog_selection(),
    )
    return description, catalog


def installed_solver() -> Path | None:
    try:
        return solver.opencourant_path()
    except (FileNotFoundError, RuntimeError):
        return None


class SnapshotLoadSetTest(unittest.TestCase):
    def build(self, criterion: str, out_dir: Path, **options):
        description, catalog = inputs()
        return snapshot_fem.build_snapshot_case(
            description, catalog, snapshot_paths()[criterion], out_dir, **options)

    def test_load_set_is_in_equilibrium(self):
        for criterion in snapshot_fem.CRITERIA:
            with tempfile.TemporaryDirectory() as tmp:
                case = self.build(criterion, Path(tmp))
                force, moment = snapshot_fem.load_resultant(case.deck, case.loads, snapshot_fem.CLAMP_NODE)
                contact, _moment = snapshot_fem.load_resultant(case.deck, case.contact_loads, snapshot_fem.CLAMP_NODE)
                self.assertGreater(float(np.linalg.norm(contact)), 100.0)
                self.assertLess(float(np.linalg.norm(force)), 1.0e-6, criterion)
                # Point masses carry no rotary inertia of their own; that is all the moment left over.
                self.assertLess(float(np.linalg.norm(moment)), 0.1, criterion)

    def test_sections_and_masses_come_from_the_same_step_rods(self):
        with tempfile.TemporaryDirectory() as tmp:
            description, _catalog = inputs()
            case = self.build(snapshot_fem.CRITERIA[0], Path(tmp))
            self.assertEqual(case.geometry_dir, description.build.structure_geometry_dir)
            self.assertEqual(case.sections, rod_geometry.read_sections(description))
            # MuJoCo's masses, the load masses and the rods' own masses are one and the same.
            self.assertAlmostEqual(case.deck.rod_model.total_mass_kg, case.snapshot["total_mass_kg"], places=9)
            density_kg_mm3 = case.deck.material.density_kg_m3 * 1.0e-9
            lengths = {}
            for item in case.deck.members:
                lengths[item.member.name] = lengths.get(item.member.name, 0.0) + item.length_mm
            for member in case.deck.rod_model.members:
                rod_mass = density_kg_mm3 * case.sections[member.name].area_mm2 * lengths[member.name]
                self.assertAlmostEqual(member.mass_kg, rod_mass, places=7, msg=member.name)

    def test_load_set_reproduces_the_joint_torques_of_mujoco(self):
        # Joint torques are not applied; the ground and inertial loads must already imply them.
        for criterion in snapshot_fem.CRITERIA:
            with tempfile.TemporaryDirectory() as tmp:
                case = self.build(criterion, Path(tmp))
                self.assertEqual(len(case.joint_checks), 21)
                for check in case.joint_checks:
                    self.assertAlmostEqual(check.load_set_nm, check.mujoco_nm, delta=0.1,
                                           msg=f"{criterion}: {check.joint}")
                self.assertGreater(max(abs(check.mujoco_nm) for check in case.joint_checks), 3.0)

    def test_deck_is_a_clamped_static_load_case_without_joint_torque_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.build(snapshot_fem.CRITERIA[0], Path(tmp))
            snapshot_fem.write_case(case)
            starter = case.deck.starter_path.read_text(encoding="utf-8")
            engine = case.deck.engine_path.read_text(encoding="utf-8")
            self.assertIn("/BCS/1", starter)
            self.assertIn("/CLOAD/3001", starter)
            self.assertIn(f"/TH/NODE/5\n{snapshot_fem.TH_CLAMP_GROUP}", starter)
            for absent in ("/ADMAS", "/GRAV", "/IMPDISP", "/SPRING"):
                self.assertNotIn(absent, starter)
            self.assertIn(f"{case.deck.material.name}_linear_elastic", starter)
            self.assertIn("/DYREL", engine)
            for name in (snapshot_fem.SNAPSHOT_COPY_NAME, snapshot_fem.CASE_FILE_NAME, snapshot_fem.LOADS_FILE_NAME):
                self.assertTrue((Path(tmp) / name).is_file(), name)

    def test_run_directory_reloads_to_the_same_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.build(snapshot_fem.CRITERIA[1], Path(tmp), target_element_length_mm=16.0, duration_ms=60.0)
            snapshot_fem.write_case(case)
            description, catalog = inputs()
            again = snapshot_fem.load_case_from_run_dir(Path(tmp), description, catalog)
            self.assertEqual(again.deck.node_ids, case.deck.node_ids)
            self.assertEqual(again.duration_ms, 60.0)
            # The reload reads the rods kept in the run directory.
            self.assertEqual(again.geometry_dir, Path(tmp) / snapshot_fem.GEOMETRY_COPY_NAME)
            self.assertEqual(len(list(again.geometry_dir.glob("*.step"))), len(case.deck.rod_model.members))
            self.assertEqual(again.sections, case.sections)
            for one, other in zip(case.loads, again.loads):
                np.testing.assert_allclose(one.force_n, other.force_n, atol=1.0e-12)

    def test_run_of_another_geometry_is_not_reloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.build(snapshot_fem.CRITERIA[1], Path(tmp))
            snapshot_fem.write_case(case)
            kept = Path(tmp) / snapshot_fem.GEOMETRY_COPY_NAME / "front_left_toe.step"
            kept.write_bytes(kept.read_bytes() + b"\n")
            description, catalog = inputs()
            with self.assertRaises(ValueError) as raised:
                snapshot_fem.load_case_from_run_dir(Path(tmp), description, catalog)
            self.assertIn("front_left_toe.step", str(raised.exception))
            self.assertIn("has changed since this run", str(raised.exception))

    def tampered(self, tmp: Path, change) -> Path:
        snapshot = copy.deepcopy(json.loads(snapshot_paths()[snapshot_fem.CRITERIA[0]].read_text(encoding="utf-8")))
        change(snapshot)
        path = tmp / "tampered.json"
        path.write_text(json.dumps(snapshot), encoding="utf-8")
        return path

    def test_stretched_link_is_rejected(self):
        def stretch(snapshot):
            snapshot["nodes"]["front_left_toe_endpoint"]["xyz_m"][2] -= 0.001

        with tempfile.TemporaryDirectory() as tmp:
            description, catalog = inputs()
            with self.assertRaises(ValueError) as raised:
                snapshot_fem.build_snapshot_case(
                    description, catalog, self.tampered(Path(tmp), stretch), Path(tmp))
            self.assertIn("front_left_toe", str(raised.exception))

    def test_contact_between_robot_parts_is_rejected(self):
        def touch(snapshot):
            snapshot["internal_contacts"].append({"geom_a": "a", "geom_b": "b", "force_n": 3.0})

        with tempfile.TemporaryDirectory() as tmp:
            description, catalog = inputs()
            with self.assertRaises(ValueError) as raised:
                snapshot_fem.build_snapshot_case(
                    description, catalog, self.tampered(Path(tmp), touch), Path(tmp))
            self.assertIn("not mapped to FEM loads", str(raised.exception))

    def test_missing_snapshot_names_the_command_that_writes_it(self):
        with self.assertRaises(FileNotFoundError) as raised:
            snapshot_fem.load_snapshot(Path("/nonexistent/snapshot.json"))
        self.assertIn("src.components.b_mujoco_sim.fem_snapshot", str(raised.exception))

    def resultant_csv(self, case, tmp: Path, first_element: dict[str, float]) -> Path:
        """A one-row time history whose first beam element carries the given section resultants."""
        first = case.deck.members[0]
        headers = ["time"]
        values = ["0"]
        for item in case.deck.members:
            for var_idx, name in enumerate(results.BEAM_RESULTANTS, start=1):
                headers.append(f"{results.TH_BEAM_GROUP} {item.beam_id} var {var_idx}")
                values.append(f"{first_element.get(name, 0.0) if item is first else 0.0}")
        path = tmp / "beam_resultants.csv"
        path.write_text(",".join(headers) + "\n" + ",".join(values) + "\n", encoding="utf-8")
        return path

    def test_axial_force_and_bending_convert_to_outer_fiber_stress_and_strain(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.build(snapshot_fem.CRITERIA[0], Path(tmp))
            first = case.deck.members[0]
            key = results.beam_element_key(first)
            radius = results.element_radius_mm(first)
            # Axial force equal to the area in kN gives 1 kN/mm², which is 1000 MPa.
            axial = self.resultant_csv(case, Path(tmp), {"F1": first.area_mm2})
            stresses_mpa, strains = results.load_beam_resultant_strains(axial, case.deck)
            self.assertAlmostEqual(float(stresses_mpa[key][0]), 1000.0, places=6)
            self.assertAlmostEqual(float(strains[key][0]),
                                   1000.0 / (case.deck.material.youngs_modulus_pa * 1.0e-6), places=9)
            self.assertAlmostEqual(float(results.load_beam_shear_stresses(axial, case.deck)[key][0]), 0.0)
            # Bending moment I/r gives 1 kN/mm² at the outer fibre; compression adds to it.
            bent = self.resultant_csv(case, Path(tmp), {"F1": -first.area_mm2, "M2": first.iyy_mm4 / radius})
            stresses_mpa, _strains = results.load_beam_resultant_strains(bent, case.deck)
            self.assertAlmostEqual(float(stresses_mpa[key][0]), -2000.0, places=6)

    def test_torsion_and_transverse_shear_convert_to_shear_stress(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.build(snapshot_fem.CRITERIA[0], Path(tmp))
            first = case.deck.members[0]
            key = results.beam_element_key(first)
            radius = results.element_radius_mm(first)
            # Torque J/r gives 1 kN/mm² at the outer fibre; it leaves the normal stress alone.
            twisted = self.resultant_csv(case, Path(tmp), {"M1": -first.ixx_mm4 / radius})
            self.assertAlmostEqual(float(results.load_beam_shear_stresses(twisted, case.deck)[key][0]), 1000.0, places=6)
            stresses_mpa, _strains = results.load_beam_resultant_strains(twisted, case.deck)
            self.assertAlmostEqual(float(stresses_mpa[key][0]), 0.0)
            # A solid circle peaks at 4/3 of the mean transverse shear stress.
            sheared = self.resultant_csv(case, Path(tmp), {"F2": 0.6 * first.area_mm2, "F3": 0.8 * first.area_mm2})
            self.assertAlmostEqual(float(results.load_beam_shear_stresses(sheared, case.deck)[key][0]),
                                   4000.0 / 3.0, places=6)

    def test_strength_check_compares_peak_stresses_with_the_material_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.build(snapshot_fem.CRITERIA[0], Path(tmp))
            self.assertEqual(case.strength.material, case.deck.material.name)
            check = snapshot_fem.strength_check(case, {"a": -27.0, "b": 10.0}, {"a": 1.0, "b": 4.0})
            self.assertEqual(check["max_normal_stress_element"], "a")
            self.assertEqual(check["max_shear_stress_element"], "b")
            self.assertAlmostEqual(check["normal_stress_over_yield_strength"], 27.0 / case.strength.yield_mpa)
            self.assertAlmostEqual(check["normal_stress_over_ultimate_strength"], 27.0 / case.strength.ultimate_mpa)
            self.assertAlmostEqual(check["shear_stress_over_shear_strength"], 4.0 / case.strength.shear_mpa)


@unittest.skipUnless(
    installed_solver() is not None,
    "OpenCourant is not installed; run `bash ci/bootstrap.sh` (CI always installs it)",
)
class SnapshotSolveTest(unittest.TestCase):
    def test_peak_contact_snapshot_solves_to_a_settled_static_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            description, catalog = inputs()
            case = snapshot_fem.build_snapshot_case(
                description, catalog, snapshot_paths()[snapshot_fem.CRITERIA[1]], Path(tmp),
                target_element_length_mm=16.0,
            )
            snapshot_fem.write_case(case)
            summary = snapshot_fem.solve_case(case, None)
            self.assertTrue(summary["settled"])
            self.assertTrue((Path(tmp) / snapshot_fem.RESULTS_FILE_NAME).is_file())
            self.assertGreater(summary["max_abs_outer_fiber_stress_mpa"], 1.0)
            self.assertLess(summary["max_displacement_mm"], 20.0)
            strength = summary["strength"]
            self.assertAlmostEqual(strength["max_normal_stress_mpa"], summary["max_abs_outer_fiber_stress_mpa"])
            self.assertGreater(strength["max_shear_stress_mpa"], 0.0)
            self.assertLess(strength["normal_stress_over_ultimate_strength"], 1.0)
            # The solver's clamp reaction is what statics says the clamp has to hold.
            reaction = np.array(summary["clamp_reaction"]["force_n"])
            expected = np.array(summary["clamp_reaction"]["expected_force_n"])
            self.assertLess(float(np.linalg.norm(reaction - expected)), 0.02 * float(np.linalg.norm(expected)))
            # So is its moment, once the lever arms are taken in the deflected shape.
            moment = np.array(summary["clamp_reaction"]["moment_nm"])
            expected_moment = np.array(summary["clamp_reaction"]["expected_moment_nm"])
            self.assertLess(float(np.linalg.norm(moment - expected_moment)),
                            0.02 * float(np.linalg.norm(expected_moment)))
            undeflected = np.array(summary["clamp_reaction"]["snapshot_pose_moment_nm"])
            self.assertGreater(float(np.linalg.norm(moment - undeflected)),
                               float(np.linalg.norm(moment - expected_moment)))


if __name__ == "__main__":
    unittest.main()
