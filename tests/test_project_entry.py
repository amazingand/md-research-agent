"""独立目录创建、初始化中断、迁移后交接与旧页面冲突。"""

import http.client
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from md_agent.interfaces.project_entry import create_project, project_state
from md_agent.interfaces.workbench_web import Workbench, make_server


@unittest.skipUnless(sys.platform.startswith("linux"), "首版创建入口面向 Linux")
class ProjectEntryTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.source = self.base / "release"
        (self.source / "recovery").mkdir(parents=True)
        (self.source / "recovery/fixture.whl").write_bytes(b"mock recovery payload")
        (self.source / "README.md").write_text("release guide")
        (self.source / "start.sh").write_text("#!/bin/sh\n")
        (self.source / "inputs").mkdir()
        (self.source / "inputs/private.pdb").write_text("reference project input")
        self.target = self.base / "new research"

    def test_interrupted_creation_repairs_partial_copy_and_preserves_existing(self):
        def interrupt(source, target, **kwargs):
            target.mkdir()
            (target / "fixture.whl").write_bytes(b"partial")
            raise InterruptedError("模拟复制中断")

        self.target.mkdir()
        with patch("md_agent.interfaces.project_entry.shutil.copytree", side_effect=interrupt):
            with self.assertRaises(InterruptedError):
                create_project(self.source, self.target, "研究问题甲")
        with self.assertRaises(FileNotFoundError):
            project_state(self.target)
        with self.assertRaisesRegex(ValueError, "原研究问题"):
            create_project(self.source, self.target, "问题乙")
        create_project(self.source, self.target, "研究问题甲")
        self.assertEqual((self.target / "recovery/fixture.whl").read_bytes(), b"mock recovery payload")
        self.assertFalse((self.target / "inputs/private.pdb").exists())
        with self.assertRaisesRegex(ValueError, "已有项目"):
            create_project(self.source, self.target, "问题乙")
        self.assertIn("研究问题甲", project_state(self.target)["notes"])
        existing = self.base / "existing"
        existing.mkdir()
        (existing / "keep.txt").write_text("keep")
        with self.assertRaisesRegex(ValueError, "空目录"):
            create_project(self.source, existing, "问题乙")
        self.assertEqual((existing / "keep.txt").read_text(), "keep")

    def test_new_project_web_read_write_stale_edit_and_reopen_after_move(self):
        create_project(self.source, self.target, "研究问题乙")
        server = make_server(Workbench(self.target), 0)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def request(method, value=None):
                conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                try:
                    conn.request(method, "/api/project", json.dumps(value) if value is not None else None,
                                 {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    conn.close()

            code, before = request("GET")
            self.assertEqual((code, before["examples"], before["structure_records"]), (200, [], []))
            edit = {"notes": before["notes"] + "\n等待专家审批\n", "revision": before["revision"]}
            code, after = request("POST", edit)
            self.assertEqual(code, 200)
            self.assertNotEqual(after["revision"], before["revision"])
            code, failure = request("POST", edit)
            self.assertEqual(code, 400)
            self.assertIn("已被修改", failure["error"])
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
        moved = self.target.rename(self.base / "移交 研究")
        self.assertIn("等待专家审批", project_state(moved)["notes"])
        self.assertFalse(any((moved / "runs").iterdir()))


if __name__ == "__main__":
    unittest.main()
