import os
import platform
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.components.c_fem import opencourant_deck
from src.components.c_fem import opencourant_solver as solver

IS_LOCKED_PLATFORM = (platform.system(), platform.machine()) == ("Linux", "x86_64")


def installed_solver() -> Path | None:
    try:
        return solver.opencourant_path()
    except (FileNotFoundError, RuntimeError):
        return None


@unittest.skipUnless(IS_LOCKED_PLATFORM, "OpenCourant is locked for Linux x86_64 only")
class OpenCourantSolverLocationTest(unittest.TestCase):
    def test_missing_install_is_reported_with_the_install_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as raised:
                solver.opencourant_path(Path(tmp) / "absent")
        message = str(raised.exception)
        self.assertIn("bash ci/bootstrap.sh", message)
        self.assertIn("exec/starter_linux64_gf", message)

    def test_environment_variable_is_used_and_never_silently_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"OPENCOURANT_PATH": tmp}):
                with self.assertRaises(FileNotFoundError) as raised:
                    solver.opencourant_path()
        self.assertIn("OPENCOURANT_PATH", str(raised.exception))
        self.assertIn(tmp, str(raised.exception))

    def test_solver_env_sets_the_names_read_by_the_binaries(self):
        root = Path("/opt/opencourant")
        with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/usr/local/lib"}):
            env = solver.solver_env(root)
        self.assertEqual(env["OPENCOURANT_PATH"], str(root))
        self.assertEqual(env["RAD_CFG_PATH"], str(root / "hm_cfg_files"))
        self.assertEqual(env["RAD_H3D_PATH"], str(root / "extlib/h3d/lib/linux64"))
        self.assertEqual(
            env["LD_LIBRARY_PATH"],
            f"{root / 'extlib/hm_reader/linux64'}:{root / 'extlib/h3d/lib/linux64'}:/usr/local/lib",
        )


class OpenCourantSolverPlatformTest(unittest.TestCase):
    def test_unsupported_platform_is_rejected(self):
        with mock.patch("platform.system", return_value="Windows"), mock.patch("platform.machine", return_value="AMD64"):
            with self.assertRaises(RuntimeError) as raised:
                solver.opencourant_path()
        self.assertIn("Linux x86_64 only", str(raised.exception))


@unittest.skipUnless(
    installed_solver() is not None,
    "OpenCourant is not installed; run `bash ci/bootstrap.sh` (CI always installs it)",
)
class OpenCourantSolveTest(unittest.TestCase):
    def test_whole_body_beam_deck_solves_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(opencourant_deck.main(
                ["--out-dir", tmp, "--no-gif", "--solve"]), 0)
            run_dir = Path(tmp)
            self.assertIn("NORMAL TERMINATION", (run_dir / "engine.log").read_text(encoding="utf-8", errors="ignore"))
            header = (run_dir / f"{opencourant_deck.RUN_NAME}T01.csv").read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("KINETIC ENERGY", header)

    def test_missing_deck_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as raised:
                solver.solve(Path(tmp), "absent_case")
        self.assertIn("absent_case_0000.rad", str(raised.exception))

    def test_failed_starter_stops_the_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "broken_0000.rad").write_text("#RADIOSS STARTER\n/BEGIN\nthis is not a deck\n", encoding="utf-8")
            (run_dir / "broken_0001.rad").write_text("/RUN/broken/1/\n0.1\n", encoding="utf-8")
            with self.assertRaises(RuntimeError) as raised:
                solver.solve(run_dir, "broken")
            self.assertIn("starter.log", str(raised.exception))
            self.assertFalse((run_dir / "engine.log").exists())


if __name__ == "__main__":
    unittest.main()
