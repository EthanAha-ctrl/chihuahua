import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.components.z_common import mass_model
from src.components.b_mujoco_sim import fem_snapshot
from src.components.c_fem import opencourant_snapshot as snapshot_fem
from src.components.c_fem import opencourant_solver as solver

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
        return snapshot_fem.build_snapshot_case(description, catalog, snapshot_paths()[criterion], out_dir, **options)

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

    def test_loads_use_the_mujoco_masses_whatever_the_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            derived = self.build(snapshot_fem.CRITERIA[0], Path(tmp) / "derived")
            uniform = self.build(snapshot_fem.CRITERIA[0], Path(tmp) / "uniform", uniform_radius_mm=12.0)
            self.assertAlmostEqual(derived.deck.rod_model.total_mass_kg, derived.snapshot["total_mass_kg"], places=9)
            for one, other in zip(derived.loads, uniform.loads):
                self.assertEqual(one.node, other.node)
                np.testing.assert_allclose(one.force_n, other.force_n, atol=1.0e-12)
                np.testing.assert_allclose(one.moment_nm, other.moment_nm, atol=1.0e-12)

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
            for one, other in zip(case.loads, again.loads):
                np.testing.assert_allclose(one.force_n, other.force_n, atol=1.0e-12)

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
                snapshot_fem.build_snapshot_case(description, catalog, self.tampered(Path(tmp), stretch), Path(tmp))
            self.assertIn("front_left_toe", str(raised.exception))

    def test_contact_between_robot_parts_is_rejected(self):
        def touch(snapshot):
            snapshot["internal_contacts"].append({"geom_a": "a", "geom_b": "b", "force_n": 3.0})

        with tempfile.TemporaryDirectory() as tmp:
            description, catalog = inputs()
            with self.assertRaises(ValueError) as raised:
                snapshot_fem.build_snapshot_case(description, catalog, self.tampered(Path(tmp), touch), Path(tmp))
            self.assertIn("not mapped to FEM loads", str(raised.exception))

    def test_missing_snapshot_names_the_command_that_writes_it(self):
        with self.assertRaises(FileNotFoundError) as raised:
            snapshot_fem.load_snapshot(Path("/nonexistent/snapshot.json"))
        self.assertIn("src.components.b_mujoco_sim.fem_snapshot", str(raised.exception))

    def test_beam_resultants_convert_to_outer_fiber_stress_and_strain(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = self.build(snapshot_fem.CRITERIA[0], Path(tmp))
            first = case.deck.members[0]
            headers = ["time"]
            values = ["0"]
            for item in case.deck.members:
                for var_idx in range(1, 4):
                    headers.append(f"{snapshot_fem.TH_BEAM_GROUP} {item.beam_id} var {var_idx}")
                values.extend([f"{item.area_mm2}", "0", "0"] if item is first else ["0", "0", "0"])
            csv_path = Path(tmp) / "beam_resultants.csv"
            csv_path.write_text(",".join(headers) + "\n" + ",".join(values) + "\n", encoding="utf-8")

            stresses_mpa, strains = snapshot_fem.load_beam_resultant_strains(csv_path, case)
            key = snapshot_fem.beam_element_key(first)
            # Axial force equal to the area in kN gives 1 kN/mm², which is 1000 MPa.
            self.assertAlmostEqual(float(stresses_mpa[key][0]), 1000.0, places=6)
            self.assertAlmostEqual(float(strains[key][0]),
                                   1000.0 / (case.deck.material.youngs_modulus_pa * 1.0e-6), places=9)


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
            results = snapshot_fem.solve_case(case, None)
            self.assertTrue(results["settled"])
            self.assertTrue((Path(tmp) / snapshot_fem.RESULTS_FILE_NAME).is_file())
            self.assertGreater(results["max_abs_outer_fiber_stress_mpa"], 1.0)
            self.assertLess(results["max_displacement_mm"], 20.0)
            # The solver's clamp reaction is what statics says the clamp has to hold.
            reaction = np.array(results["clamp_reaction"]["force_n"])
            expected = np.array(results["clamp_reaction"]["expected_force_n"])
            self.assertLess(float(np.linalg.norm(reaction - expected)), 0.02 * float(np.linalg.norm(expected)))


if __name__ == "__main__":
    unittest.main()
