"""LEaP实际模板重排的身份映射回归；不依赖科学引擎。"""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from md_agent.workflow.convert import heavy_atom_correspondence, preserve_orthogonal_gro_box


def residues():
    return [SimpleNamespace(name="GLY", atoms=[SimpleNamespace(name=name, atomic_number=element, idx=index * 3 + offset)
            for offset, (name, element) in enumerate((("N", 7), ("CA", 6), ("C", 6)))]) for index in range(2)]


class PreparedMappingTests(unittest.TestCase):
    def test_box_roundtrip_and_nonorthogonal_rejection(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "system.gro"
            path.write_text("title\n0\n5.27177 5.03729 4.35569\n", encoding="utf-8")
            box = [52.717661, 50.372915, 43.55692, 90, 90, 90]
            preserve_orthogonal_gro_box(path, box)
            observed = [float(x) * 10 for x in path.read_text().splitlines()[-1].split()]
            for actual, expected in zip(observed, box[:3], strict=True):
                self.assertAlmostEqual(actual, expected, places=7)
            with self.assertRaises(ValueError):
                preserve_orthogonal_gro_box(path, [52, 50, 43, 90, 90, 80])

    def test_template_reordering_preserves_residue_membership(self):
        original = residues()
        prepared = deepcopy(original)
        for residue in prepared:
            residue.atoms.reverse()
        for index, atom in enumerate(a for r in prepared for a in r.atoms):
            atom.idx = index
        self.assertEqual(dict(heavy_atom_correspondence(prepared, original)), {0: 2, 1: 1, 2: 0, 3: 5, 4: 4, 5: 3})

    def test_duplicate_name_rejected(self):
        prepared = residues()
        prepared[0].atoms[1].name = "N"
        prepared[0].atoms[1].atomic_number = 7
        with self.assertRaisesRegex(ValueError, "重复"):
            heavy_atom_correspondence(prepared, residues())

    def test_missing_element_and_residue_membership_rejected(self):
        for mutation in (lambda r: r[0].atoms.pop(), lambda r: setattr(r[0].atoms[0], "atomic_number", 8),
                         lambda r: setattr(r[1], "name", "ALA"),
                         lambda r: r[1].atoms.append(r[0].atoms.pop())):
            prepared = residues()
            mutation(prepared)
            with self.assertRaises(ValueError):
                heavy_atom_correspondence(prepared, residues())


if __name__ == "__main__":
    unittest.main()
