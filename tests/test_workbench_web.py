"""本地网页读取公开示例，并核对下载资料与清单。"""
import hashlib
import http.client
import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

from md_agent.interfaces.workbench_web import Workbench, make_server
from tests.demo_project_fixture import build_test_project


class WebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = build_test_project(Path(self.temp.name) / "project")
        self.examples = Path(self.temp.name) / "example"
        shutil.copytree(Path(__file__).parents[1] / "examples/1L2Y-results", self.examples)
        self.server = make_server(Workbench(self.root, self.examples), 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            conn.request("POST" if body is not None else "GET", path,
                         json.dumps(body).encode() if body is not None else None,
                         {"Content-Type": "application/json", **(headers or {})})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_published_files_match_manifest(self):
        index = json.loads(self.request("/api/demo")[1])
        self.assertTrue(index["ready"])
        manifest = dict(line.split(maxsplit=1)[::-1] for line in
                        (self.examples / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
        for doc in index["documents"]:
            status, data = self.request(doc["url"])
            self.assertEqual(status, 200)
            self.assertEqual(hashlib.sha256(data).hexdigest(), manifest[doc["url"].rsplit("/", 1)[1]])

    def test_changed_image_and_unlisted_path_are_rejected(self):
        (self.examples / "structure.png").write_bytes(b"changed")
        self.assertEqual(self.request("/api/demo")[0], 503)
        self.assertEqual(self.request("/files/example/structure.png")[0], 409)
        self.assertEqual(self.request("/files/example/../PROJECT.md")[0], 404)
        self.assertEqual(self.request("/files/custom/../PROJECT.md")[0], 404)

    def test_unconfigured_sample_preserves_import_page(self):
        (self.examples / "SHA256SUMS").unlink()
        self.assertEqual(self.request("/api/demo")[0], 503)
        status, page = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(b'id="import-form"', page)
        self.assertIn(b'id="figure-submit"', page)

    def test_plan_uses_existing_planner_with_no_engine(self):
        with patch("md_agent.compute.LocalBackend.submit", side_effect=AssertionError("No simulation")):
            code, raw = self.request("/api/plan", {"question": "研究肽链 A:3-9 的局部稳定性"})
        data = json.loads(raw)
        self.assertEqual((code, data["status"], data["target_start"], data["target_end"]), (200, "PLANNED", 3, 9))

    def test_cross_origin_host_and_execution_routes_are_rejected(self):
        for headers in ({"Origin": "https://foreign.example"}, {"Host": "foreign.example"}):
            self.assertEqual(self.request("/api/plan", {"question": "A:2-8"}, headers)[0], 403)
        self.assertEqual(self.request("/api/run", {"command": "anything"})[0], 404)
        self.assertEqual(self.request("/api/plan", {"command": "anything"})[0], 400)
