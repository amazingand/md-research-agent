"""工作区只读服务与 CLI：真实读取合成 PDB/SQLite，不启动 MD。"""

import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from md_agent.interfaces import InterfaceResponse, InterfaceService
from md_agent.interfaces.cli import main

PDB = "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 10.00           C  \nEND\n"
JOB_ID = "00000000-0000-0000-0000-000000000001"


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        (self.workspace / "input.pdb").write_text(PDB, encoding="utf-8")
        self.service = InterfaceService(self.workspace)

    def tearDown(self):
        self.temporary.cleanup()

    def test_inspection_success_is_not_simulation_ready(self):
        response = self.service.execute("inspect_pdb", {"path": "input.pdb"})
        self.assertTrue(response.success)
        self.assertFalse(response.result["ready_for_simulation"])
        self.assertTrue(any(issue["code"] == "MISSING_HEAVY_ATOMS" for issue in response.result["issues"]))

    def test_research_draft_with_pdb(self):
        response = self.service.execute("research_draft", {
            "text": "研究肽链 A:1-1 局部稳定性", "study_id": "synthetic", "pdb_path": "input.pdb"})
        self.assertTrue(response.success)
        self.assertEqual(response.result["draft"]["stage"], "draft")
        self.assertTrue(response.result["draft"]["unresolved_choices"])

    def test_research_without_structure_keeps_unresolved(self):
        response = self.service.execute("research_draft", {"text": "peptide local stability residues 2-8", "study_id": "synthetic"})
        self.assertTrue(response.success)
        self.assertEqual(response.result["target_residues"], [])

    def test_strict_unknown_fields_and_types(self):
        for payload in ({"path": 1}, {"path": "input.pdb", "command": "unsafe"}, [], None):
            with self.subTest(payload=payload):
                self.assertEqual(self.service.execute("inspect_pdb", payload).error.code, "INVALID_REQUEST")
        self.assertEqual(self.service.execute("research_draft", {"text": "", "study_id": "x"}).error.code, "INVALID_REQUEST")

    def test_path_traversal_and_absolute_rejected(self):
        for path in ("../outside.pdb", "/tmp/file.pdb", "C:/file.pdb", "a\\b.pdb", "./input.pdb", "a//b.pdb"):
            with self.subTest(path=path):
                response = self.service.execute("inspect_pdb", {"path": path})
                self.assertEqual(response.error.code, "PATH_OUTSIDE_WORKSPACE")

    def test_symlink_escape_rejected(self):
        outside = self.root / "outside.pdb"
        outside.write_text(PDB, encoding="utf-8")
        try:
            (self.workspace / "link.pdb").symlink_to(outside)
        except OSError as error:
            self.skipTest(f"本机不允许建立符号链接: {error}")
        self.assertEqual(self.service.execute("inspect_pdb", {"path": "link.pdb"}).error.code, "PATH_OUTSIDE_WORKSPACE")

    def test_missing_wrong_extension_and_size(self):
        self.assertEqual(self.service.execute("inspect_pdb", {"path": "missing.pdb"}).error.code, "FILE_NOT_FOUND")
        (self.workspace / "input.txt").write_text(PDB, encoding="utf-8")
        self.assertEqual(self.service.execute("inspect_pdb", {"path": "input.txt"}).error.code, "INVALID_FILE")
        bounded = InterfaceService(self.workspace, max_pdb_bytes=1)
        self.assertEqual(bounded.execute("inspect_pdb", {"path": "input.pdb"}).error.code, "FILE_TOO_LARGE")

    def test_malformed_pdb_reports_parse_error(self):
        (self.workspace / "bad.pdb").write_text("ATOM invalid\n", encoding="utf-8")
        self.assertEqual(self.service.execute("inspect_pdb", {"path": "bad.pdb"}).error.code, "PDB_PARSE_ERROR")

    def test_no_arbitrary_operation(self):
        for operation in ("submit", "approve", "shell", "cancel"):
            response = self.service.execute(operation, {"command": "ignored"})
            self.assertFalse(response.success)
            self.assertEqual(response.error.code, "INVALID_REQUEST")

    def test_response_schema_rejects_inconsistent_success(self):
        with self.assertRaises(ValidationError):
            InterfaceResponse(operation="inspect_pdb", success=True)
        response = self.service.execute("inspect_pdb", {"path": "input.pdb"})
        self.assertEqual(InterfaceResponse.model_validate_json(response.model_dump_json()), response)

    def _database(self):
        path = self.workspace / "jobs.sqlite"
        with sqlite3.connect(path) as database:
            database.execute("CREATE TABLE jobs (id TEXT, state TEXT, plan_hash TEXT, created_at TEXT, updated_at TEXT, exit_code INTEGER, reason TEXT)")
            database.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?)", (
                JOB_ID, "SUCCEEDED", "a" * 64, "2000-01-02T00:00:00+00:00", "2000-01-02T00:01:00+00:00", 0, None))
        database.close()
        return path

    def test_stored_job_is_read_only_persistent_snapshot(self):
        path = self._database()
        before = path.read_bytes()
        service = InterfaceService(self.workspace, job_database="jobs.sqlite")
        response = service.execute("stored_job", {"job_id": JOB_ID})
        self.assertTrue(response.success)
        self.assertEqual(response.result["observation"], "stored_snapshot_not_live_poll")
        self.assertEqual(response.result["scientific_validation"], "NOT_RUN")
        self.assertEqual(before, path.read_bytes())

    def test_stored_job_missing_invalid_and_unavailable(self):
        self.assertEqual(self.service.execute("stored_job", {"job_id": JOB_ID}).error.code, "JOB_STORE_UNAVAILABLE")
        self._database()
        service = InterfaceService(self.workspace, job_database="jobs.sqlite")
        self.assertEqual(service.execute("stored_job", {"job_id": JOB_ID[:-1] + "2"}).error.code, "JOB_NOT_FOUND")
        self.assertEqual(service.execute("stored_job", {"job_id": "' OR 1=1"}).error.code, "INVALID_REQUEST")

    def test_corrupt_stored_record_not_success(self):
        path = self._database()
        with sqlite3.connect(path) as database:
            database.execute("UPDATE jobs SET state='CONVERGED'")
        database.close()
        service = InterfaceService(self.workspace, job_database="jobs.sqlite")
        self.assertEqual(service.execute("stored_job", {"job_id": JOB_ID}).error.code, "JOB_STORE_UNAVAILABLE")

    def test_cli_json_success_and_failure_exit_codes(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--workspace", str(self.workspace), "inspect", "input.pdb"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(output.getvalue())["success"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--workspace", str(self.workspace), "inspect", "../outside.pdb"])
        self.assertEqual(code, 2)
        self.assertFalse(json.loads(output.getvalue())["success"])

    def test_cli_bad_arguments_are_structured(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["nonsense"])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(output.getvalue())["error"]["code"], "INVALID_REQUEST")

    def test_cli_missing_mcp_dependency(self):
        output = io.StringIO()
        with patch("md_agent.interfaces.mcp_server.create_server", side_effect=ImportError), contextlib.redirect_stderr(output):
            code = main(["--workspace", str(self.workspace), "serve"])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(output.getvalue())["error"]["code"], "DEPENDENCY_UNAVAILABLE")
