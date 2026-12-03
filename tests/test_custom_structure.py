"""自定义PDB网页闭环；合成异常结构与公共PDB，不执行模拟。"""
import base64
import hashlib
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from md_agent.interfaces.custom_structure import CustomStructures, STORE
from md_agent.interfaces.workbench_web import Workbench, make_server
from test_preparation import atom, residue, remark

PROJECT = Path(__file__).resolve().parents[1]


class CustomStructureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.server = make_server(Workbench(self.root), 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def request(self, route, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        conn.request("POST" if body is not None else "GET", route,
                     json.dumps(body).encode() if body is not None else None,
                     {"Content-Type": "application/json", **(headers or {})})
        response = conn.getresponse()
        code, raw = response.status, response.read()
        conn.close()
        return code, raw

    def test_figure_without_component_keeps_import_available(self):
        imported = self.imported()
        target = imported["inspection"]["residues"][0]["address"]
        payload = {"structure_id": imported["structure_id"], "targets": [target]}
        code, raw = self.request("/api/structures/figure", payload)
        self.assertEqual(code, 400)
        self.assertIn("restore-pymol", json.loads(raw)["error"])
        self.assertEqual(self.request(imported["documents"][0]["url"])[0], 200)
        self.assertEqual(len(list((self.root / STORE).glob("*/manifest.json"))), 1)

    def imported(self, data=None, filename="own.pdb"):
        if data is None:
            data = (residue(number=31, chain="B") + "\n" + residue(number=32, chain="B", serial=10)).encode()
        code, raw = self.request("/api/structures", {"filename": filename,
            "content_base64": base64.b64encode(data).decode()})
        self.assertEqual(code, 200, raw)
        return json.loads(raw)

    def payload(self, imported, **overrides):
        return {"structure_id": imported["structure_id"], "question": "研究蛋白目标区域的局部稳定性",
                "targets": [r["address"] for r in imported["inspection"]["residues"]], **overrides}

    def test_public_pdb_import_bytes_and_plan_without_demo_data_or_compute(self):
        data = (PROJECT / "examples/peptide_demo/input/1L2Y.model1.pdb").read_bytes()
        with patch("md_agent.compute.LocalBackend.submit", side_effect=AssertionError("no simulation")):
            imported = self.imported(data)
            payload = self.payload(imported, targets=[r["address"] for r in imported["inspection"]["residues"][1:8]])
            code, raw = self.request("/api/structures/plan", payload)
        self.assertEqual(code, 200, raw)
        result = json.loads(raw)
        self.assertEqual(result["status"], "PLANNED")
        self.assertEqual(imported["sha256"], hashlib.sha256(data).hexdigest())
        self.assertFalse(imported["inspection"]["ready_for_simulation"])
        self.assertEqual([a["residue_number"] for a in result["target_residues"]], list(range(2, 9)))
        output = self.root / result["output_directory"]
        research = json.loads((output / "research.json").read_text(encoding="utf-8"))
        self.assertIsNone(research["draft"]["system"])
        self.assertEqual(research["structure_sha256"], imported["sha256"])
        self.assertNotIn("282", result["protocol_text"])
        self.assertNotIn("ff14SB", result["protocol_text"])
        self.assertTrue(any("力场" in c for c in result["unresolved_choices"]))
        self.assertFalse((output / "authorization.json").exists())
        self.assertEqual((self.root / STORE / imported["structure_id"] / "input.pdb").read_bytes(), data)
        for document in result["documents"]:
            self.assertEqual(self.request(document["url"])[0], 200)
        key = result["documents"][0]["url"].removeprefix("/files/")
        self.assertIsNotNone(CustomStructures(self.root).asset(key))

    def test_crlf_preserved_and_filename_never_becomes_path(self):
        data = (residue() + "\r\nEND\r\n").encode()
        imported = self.imported(data, "../../outside.pdb")
        saved = self.root / STORE / imported["structure_id"] / "input.pdb"
        self.assertEqual(saved.read_bytes(), data)
        self.assertEqual(imported["sha256"], hashlib.sha256(data).hexdigest())
        self.assertFalse((self.root / "outside.pdb").exists())

    def test_multimodel_blank_chain_negative_number_and_insertion_are_exact(self):
        data = ("MODEL        1\n" + residue(number=-2, chain="", insertion="A") +
                "\nENDMDL\nMODEL        2\n" + residue(number=-2, chain="", insertion="B") + "\nENDMDL").encode()
        imported = self.imported(data)
        target = imported["inspection"]["residues"][1]["address"]
        code, raw = self.request("/api/structures/plan", self.payload(imported, targets=[target]))
        self.assertEqual(code, 200, raw)
        self.assertEqual(json.loads(raw)["target_residues"], [target])
        self.assertEqual(target, {"model_id": 2, "chain_id": "", "residue_number": -2, "insertion_code": "B"})
        self.assertIn("MODEL_SELECTION_REQUIRED", json.loads(raw)["protocol_text"])

    def test_anomalies_retained_without_repair_or_ready_claim(self):
        lines = [line for line in residue(number=1, alt="A").splitlines() if line[12:16].strip() != "CB"]
        lines += [residue(number=8, serial=20), atom(40, "SE", resname="MSE", number=9, record="HETATM"),
                  atom(40, "SE", resname="MSE", number=9, record="HETATM"), remark("465", "GLY", 5)]
        imported = self.imported("\n".join(lines).encode())
        codes = {i["code"] for i in imported["inspection"]["issues"]}
        self.assertTrue({"MISSING_HEAVY_ATOMS", "ALTLOC_UNRESOLVED", "NUMBERING_GAP",
                         "NONSTANDARD_RESIDUE", "DUPLICATE_ATOM", "DECLARED_MISSING_RESIDUE"} <= codes)
        code, raw = self.request("/api/structures/plan", self.payload(imported))
        self.assertEqual(code, 200, raw)
        result = json.loads(raw)
        self.assertTrue(any("error" in item for item in result["unresolved_choices"]))
        for code in codes:
            self.assertIn(code, result["protocol_text"])

    def test_invalid_format_base64_extension_and_size_rejected_without_storage(self):
        for body in ({"filename": "bad.pdb", "content_base64": "%%%"},
                     {"filename": "bad.cif", "content_base64": "YWJj"},
                     {"filename": "bad.pdb", "content_base64": base64.b64encode(b"no atoms").decode()},
                     {"filename": "bad.pdb", "content_base64": "YWJj", "path": "elsewhere"}):
            self.assertEqual(self.request("/api/structures", body)[0], 400)
        with patch("md_agent.interfaces.custom_structure.MAX_PDB_BYTES", 8):
            body = {"filename": "big.pdb", "content_base64": base64.b64encode(b"x" * 9).decode()}
            self.assertEqual(self.request("/api/structures", body)[0], 400)
        self.assertFalse((self.root / STORE).exists())

    def test_invalid_and_conflicting_targets_rejected(self):
        imported = self.imported()
        targets = self.payload(imported)["targets"]
        for changes in ({"targets": []}, {"targets": targets + targets},
                        {"targets": [{**targets[0], "residue_number": 99}]},
                        {"targets": [{**targets[0], "chain_id": "A"}]},
                        {"question": "蛋白局部稳定性 A:31-32"},
                        {"question": "蛋白局部稳定性 B:30-32"},
                        {"question": "蛋白局部稳定性 chain A"},
                        {"question": "蛋白局部稳定性 model 2"},
                        {"question": "蛋白局部稳定性 model -1"},
                        {"structure_id": "../outside"}):
            with self.subTest(changes=changes):
                self.assertEqual(self.request("/api/structures/plan", self.payload(imported, **changes))[0], 400)
        self.assertEqual(len(list((self.root / STORE).iterdir())), 1)

    def test_multiple_models_cannot_be_combined(self):
        imported = self.imported(("MODEL        1\n" + residue() + "\nENDMDL\nMODEL        2\n" + residue() + "\nENDMDL").encode())
        self.assertEqual(self.request("/api/structures/plan", self.payload(imported))[0], 400)

    def test_negative_number_short_chain_conflict_is_rejected(self):
        imported = self.imported((residue(number=-2, chain="B") + "\n" +
                                  residue(number=-1, chain="B", serial=10)).encode())
        self.assertEqual(self.request("/api/structures/plan", self.payload(
            imported, question="研究蛋白局部稳定性 A:-2--1"))[0], 400)
        self.assertEqual(self.request("/api/structures/plan", self.payload(
            imported, question="研究蛋白局部稳定性 B:-2--1"))[0], 200)

    def test_tampered_input_blocks_plan_and_download(self):
        imported = self.imported()
        (self.root / STORE / imported["structure_id"] / "input.pdb").write_text("changed")
        self.assertEqual(self.request("/api/structures/plan", self.payload(imported))[0], 400)
        self.assertEqual(self.request(imported["documents"][0]["url"])[0], 409)

    def test_origin_and_path_boundary_and_unsupported_goal(self):
        imported = self.imported()
        payload = self.payload(imported)
        self.assertEqual(self.request("/api/structures/plan", payload, {"Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.request("/files/custom/../../AGENTS.md")[0], 404)
        code, raw = self.request("/api/structures/plan", self.payload(imported, question="不要模拟蛋白局部稳定性"))
        self.assertEqual(code, 200, raw)
        self.assertTrue(any("否定" in c for c in json.loads(raw)["unresolved_choices"]))


if __name__ == "__main__":
    unittest.main()
