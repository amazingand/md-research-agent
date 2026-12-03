"""真实文件到报告的合成集成测试；测试轨迹不是 MD 结果。"""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from md_agent.interfaces.analyze import main


@unittest.skipUnless(importlib.util.find_spec("mdtraj"), "需要可选 MDTraj 环境")
class AnalysisCliTests(unittest.TestCase):
    def setUp(self):
        import mdtraj as md
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pdb = Path(__file__).resolve().parents[1] / "examples/peptide_demo/input/1L2Y.model1.pdb"
        initial = md.load(str(self.pdb))
        self.paths = []
        for index in range(2):
            xyz = np.repeat(initial.xyz, 8, axis=0)
            xyz[:, 10, 0] += np.arange(8) * (.001 + index * .001)
            trajectory = md.Trajectory(xyz, initial.topology, time=np.arange(8, dtype=float),
                                       unitcell_lengths=np.full((8, 3), 5.), unitcell_angles=np.full((8, 3), 90.))
            path = self.root / f"synthetic-{index}.xtc"
            trajectory.save_xtc(str(path))
            self.paths.append(path)
        self.arguments = ["--topology", str(self.pdb), "--reference", str(self.paths[0]),
                          "--trajectory", "replica1", str(self.paths[0]),
                          "--trajectory", "replica2", str(self.paths[1]),
                          "--output", str(self.root / "reports"), "--source-kind", "synthetic_fixture",
                          "--selection", "resSeq 2 to 8 and name CA", "--alignment-selection", "name CA",
                          "--feature-selection", "protein", "--report-id", "synthetic-test",
                          "--title", "合成输入归档验证", "--question", "验证分析工程衔接",
                          "--pbc", "make_whole", "--contact-cutoff-nm", "0.8", "--hbond-distance-nm", "0.25",
                          "--hbond-angle-deg", "120", "--block-size-frames", "2",
                          "--independence-rationale", "仅合成测试：两组不同扰动，不主张物理独立性", "--no-figures"]

    def call(self, arguments):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(arguments)
        return code, json.loads(output.getvalue())

    def test_file_to_archive_and_index_mapping(self):
        code, manifest = self.call(self.arguments)
        self.assertEqual(code, 0)
        archive = Path(manifest["archive_path"])
        inputs = json.loads((archive / "inputs.json").read_text(encoding="utf-8"))
        data = inputs["analyses"]["replica1"]
        self.assertEqual(len(data["atom_indices"]), 7)
        self.assertEqual(data["replica_comparison"]["rmsd_nm"]["n_replicas"], 2)
        self.assertEqual(data["dssp"]["status"], "available")
        self.assertEqual(data["hydrogen_bonds"]["status"], "available")
        self.assertEqual(manifest["scientific_validation"], "NOT_RUN")

    def test_duplicate_replica_identity_rejected(self):
        arguments = self.arguments.copy()
        arguments[arguments.index("replica2")] = "replica1"
        code, result = self.call(arguments)
        self.assertEqual(code, 1)
        self.assertIn("唯一", result["error"])

    def test_additional_records_are_hashed_and_scope_is_preserved(self):
        record = self.root / "execution-record.json"
        record.write_text('{"kind":"synthetic_test_record"}', encoding="utf-8")
        args = [*self.arguments, "--trajectory-scope", "diagnostic",
                "--additional-source", "execution_record", str(record),
                "--additional-source", "research_request", str(record)]
        code, manifest = self.call(args)
        self.assertEqual(code, 0, manifest)
        data = json.loads((Path(manifest["archive_path"]) / "inputs.json").read_text(encoding="utf-8"))
        records = [item for item in data["sources"] if item["role"] in {"execution_record", "research_request"}]
        self.assertEqual(len(records), 2)
        self.assertTrue(all(item["sha256"] == hashlib.sha256(record.read_bytes()).hexdigest() for item in records))
        self.assertEqual(data["context"]["trajectory_scope"], "diagnostic")

    def test_missing_additional_source_rejected_without_archive(self):
        code, result = self.call([*self.arguments, "--additional-source", "validation_receipt", str(self.root / "missing.json")])
        self.assertEqual(code, 1)
        self.assertEqual(result["status"], "FAILED")
        self.assertFalse((self.root / "reports").exists())

    def test_duplicate_trajectory_rejected(self):
        arguments = self.arguments.copy()
        arguments[arguments.index(str(self.paths[1]))] = str(self.paths[0])
        code, result = self.call(arguments)
        self.assertEqual(code, 1)
        self.assertIn("同一轨迹", result["error"])

    def test_empty_selection_and_missing_real_metadata(self):
        arguments = self.arguments.copy()
        arguments[arguments.index("resSeq 2 to 8 and name CA")] = "resSeq 999"
        self.assertEqual(self.call(arguments)[0], 1)
        arguments = self.arguments.copy()
        arguments[arguments.index("synthetic_fixture")] = "real_md"
        code, result = self.call(arguments)
        self.assertEqual(code, 1)
        self.assertIn("协议", result["error"])

    def test_replica_independence_not_inferred(self):
        arguments = self.arguments.copy()
        index = arguments.index("--independence-rationale")
        del arguments[index:index + 2]
        code, result = self.call(arguments)
        self.assertEqual(code, 1)
        self.assertIn("独立性依据", result["error"])

    def test_embedded_topology_mismatch_rejected_for_reference_and_trajectory(self):
        import mdtraj as md
        mismatched = self.root / "mismatched.pdb"
        md.load(str(self.paths[1]), top=str(self.pdb)).save_pdb(str(mismatched))
        lines = mismatched.read_text().splitlines(keepends=True)
        for index, line in enumerate(lines):
            if line.startswith("ATOM"):
                lines[index] = line[:12] + " QQ " + line[16:]
                break
        mismatched.write_text("".join(lines))
        for field in ("reference", "trajectory"):
            with self.subTest(field=field):
                arguments = self.arguments.copy()
                index = arguments.index("--reference") + 1 if field == "reference" else arguments.index(str(self.paths[1]))
                arguments[index] = str(mismatched)
                code, result = self.call(arguments)
                self.assertEqual(code, 1)
                self.assertIn("拓扑", result["error"])

    def test_supported_binary_formats_file_to_report(self):
        self.check_formats(("trr", "nc", "dcd"))

    @unittest.skipUnless(importlib.util.find_spec("tables"), "可选 H5 需要 PyTables，当前未安装")
    def test_optional_h5_file_to_report(self):
        self.check_formats(("h5",))

    def check_formats(self, extensions):
        import mdtraj as md
        for extension in extensions:
            with self.subTest(extension=extension):
                arguments = self.arguments.copy()
                for index, original in enumerate(self.paths):
                    converted = self.root / f"synthetic-{index}.{extension}"
                    md.load(str(original), top=str(self.pdb)).save(str(converted))
                    arguments = [str(converted) if item == str(original) else item for item in arguments]
                arguments[arguments.index("synthetic-test")] = f"synthetic-{extension}"
                code, result = self.call(arguments)
                self.assertEqual(code, 0, result)
                self.assertEqual(result["source_kind"], "synthetic_fixture")


if __name__ == "__main__":
    unittest.main()
