"""精确结构选择、渲染失败恢复与可选 PyMOL 原生重绘。"""
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from md_agent.interfaces.custom_structure import CustomStructures, ImportStructure, StructureFigure
from md_agent.interfaces.structure_figure import make_pml, model_coordinates
from md_agent.preparation import parse_pdb
from md_agent.schemas.simulation import ResidueAddress
from md_agent.workflow.contracts import digest
from test_preparation import residue


def address(number, insertion="", chain="", model=7):
    return ResidueAddress(model_id=model, chain_id=chain, residue_number=number, insertion_code=insertion)


class StructureFigureTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        self.store = CustomStructures(self.project)
        self.text = "\n".join([
            "MODEL        2", residue(number=-2, insertion="A", chain="", x=91), "ENDMDL",
            "MODEL        7", residue(number=-2, insertion="A", chain="", x=-3),
            residue(number=-2, insertion="B", chain="", serial=10, x=1),
            residue(number=3, chain="", serial=20, x=3), "TER",
            residue(number=3, chain="X", serial=30, x=7), "ENDMDL",
        ])
        self.targets = [address(-2, "A"), address(3)]
        source = self.store.import_pdb(ImportStructure(filename="model.pdb",
                              content_base64=base64.b64encode(self.text.encode()).decode()))
        self.request = StructureFigure(structure_id=source["structure_id"], targets=self.targets)

    def test_exact_model_and_address(self):
        records = model_coordinates(self.text, parse_pdb(self.text), 7)
        self.assertNotIn("91.000", records)
        self.assertIn("TER\n", records)
        _, count, total, title = make_pml(self.text, self.targets)
        self.assertEqual((count, total), (10, 20))
        self.assertIn("Model 7", title)
        self.assertIn("-2A, 3", title)
        self.assertIn("blank", title)

    def test_invalid_selection(self):
        for malformed in ([], self.targets * 2, [address(8)], [*self.targets, address(3, chain="X")],
                          [*self.targets, address(-2, "A", model=2)]):
            with self.subTest(targets=malformed), self.assertRaises(ValueError):
                make_pml(self.text, malformed)

    def test_component_and_changed_source_diagnoses_create_no_figure(self):
        with self.assertRaisesRegex(ValueError, "restore-pymol"):
            self.store.figure(self.request)
        source = self.store.directory(self.request.structure_id)
        (source / "input.pdb").write_text("changed")
        with self.assertRaisesRegex(ValueError, "input.pdb"):
            self.store.figure(self.request)
        self.assertEqual(list(source.parent.iterdir()), [source])

    @unittest.skipUnless(os.environ.get("MDRA_TEST_PYMOL_PREFIX"), "设置真实可选 PyMOL 前缀以运行原生重绘")
    def test_real_renderer_and_self_contained_replay(self):
        prefix = Path(os.environ["MDRA_TEST_PYMOL_PREFIX"]).resolve()
        runtime = self.project / ".runtime"
        runtime.mkdir()
        (runtime / "pymol").symlink_to(prefix, target_is_directory=True)
        result = self.store.figure(self.request)
        figure = self.project / result["output_directory"]
        provenance = json.loads((figure / "figure-provenance.json").read_text())
        self.assertEqual(provenance["pymol_version"], "3.1.0")
        self.assertEqual((provenance["selected_atom_count"], provenance["model_atom_count"]), (10, 20))
        self.assertEqual(provenance["target_residues"], [x.model_dump(mode="json") for x in self.targets])
        for link in result["documents"]:
            self.assertIsNotNone(self.store.asset(link["url"].removeprefix("/files/")))
        replay = self.project / "仅有 PML 的目录"
        replay.mkdir()
        shutil.copy2(figure / "render.pml", replay)
        subprocess.run([str(prefix / "bin/python"), "-I", "-m", "pymol", "-cq", "render.pml"],
                       timeout=120, cwd=replay, capture_output=True, check=True)
        self.assertEqual(digest(replay / "structure.png"), provenance["png_sha256"])


if __name__ == "__main__":
    unittest.main()
