import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from md_agent.engines.probe import probe_engine


class ProbeTests(unittest.TestCase):
    def test_missing_and_amber_unknown_version(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "engine"
            self.assertEqual(probe_engine("gromacs", path).verification_level, "unavailable")
            path.write_text("not executable", encoding="utf-8")
            with patch("subprocess.run", side_effect=AssertionError("no amber execution")):
                self.assertIsNone(probe_engine("amber", path).version)

    def test_gromacs_success_failure_timeout(self):
        with tempfile.NamedTemporaryFile() as file:
            for code, expected in ((0, "2000.1"), (1, None)):
                result = subprocess.CompletedProcess([], code, "GROMACS version: 2000.1\n", "")
                with patch("subprocess.run", return_value=result) as run:
                    actual = probe_engine("gromacs", file.name)
                    self.assertEqual(actual.version, expected)
                    self.assertEqual(run.call_args.args[0][1], "--version")
            with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("gmx", 10)):
                self.assertEqual(probe_engine("gromacs", file.name).verification_level, "discovered")
