"""合成 PDB 的解析和问题识别；不是物理体系验证。"""

import hashlib
import tempfile
import unittest
from pathlib import Path

from md_agent.preparation import PdbParseError, inspect_pdb, inspect_structure, parse_pdb, read_pdb
from md_agent.preparation.pdb import HEAVY_ATOMS


def atom(serial, name, resname="ALA", number=1, chain="A", alt="", insertion="", x=1.0, occupancy=1.0, record="ATOM", element=None):
    element = element if element is not None else name[0]
    return (f"{record:<6}{serial:5d} {name:^4}{alt:1}{resname:>3} {chain:1}{number:4d}{insertion:1}   "
            f"{x:8.3f}{2.0:8.3f}{3.0:8.3f}{occupancy:6.2f}{0.0:6.2f}          {element:>2}  ")


def residue(number=1, name="ALA", serial=1, **kwargs):
    return "\n".join(atom(serial+i, atom_name, resname=name, number=number, **kwargs)
                     for i, atom_name in enumerate(sorted(HEAVY_ATOMS[name])))


def remark(kind, name, number, atoms="", model="", chain="A", insertion=""):
    chars = list(" " * 80)
    chars[:10] = list(f"REMARK {kind}")
    chars[11:14] = list(f"{model:>3}")
    chars[15:18] = list(f"{name:>3}")
    chars[19] = chain
    chars[21:26] = list(f"{number:5d}")
    chars[26] = insertion or " "
    chars[31:31+len(atoms)] = list(atoms)
    return "".join(chars)


class PreparationTests(unittest.TestCase):
    def test_preserves_complete_address_and_coordinates(self):
        structure = parse_pdb(residue(number=-2, insertion="B", chain=""))
        first = structure.atoms[0]
        self.assertEqual((first.residue.model_id, first.residue.chain_id, first.residue.residue_number, first.residue.insertion_code), (1, "", -2, "B"))
        self.assertEqual(first.xyz_angstrom, (1.0, 2.0, 3.0))
        self.assertEqual(first.occupancy, 1.0)
        self.assertEqual(inspect_structure(structure).ready_for_simulation, False)

    def test_all_twenty_standard_templates(self):
        self.assertEqual(len(HEAVY_ATOMS), 20)
        for name in HEAVY_ATOMS:
            with self.subTest(name=name):
                report = inspect_structure(parse_pdb(residue(name=name)))
                self.assertFalse(report.has_errors)
                self.assertNotIn("MISSING_HEAVY_ATOMS", {issue.code for issue in report.issues})

    def test_missing_heavy_atom_detected(self):
        text = "\n".join(line for line in residue().splitlines() if line[12:16].strip() != "CB")
        report = inspect_structure(parse_pdb(text))
        issue = next(issue for issue in report.issues if issue.code == "MISSING_HEAVY_ATOMS")
        self.assertIn("CB", issue.message)
        self.assertTrue(report.has_errors)

    def test_altlocs_are_not_merged_to_fill_missing_atoms(self):
        text = "\n".join([atom(1, "N"), atom(2, "CA"), atom(3, "C"), atom(4, "O", alt="A"), atom(5, "CB", alt="B")])
        report = inspect_structure(parse_pdb(text))
        issues = [issue for issue in report.issues if issue.code == "MISSING_HEAVY_ATOMS"]
        self.assertEqual(len(issues), 2)
        self.assertEqual(report.residues[0].altlocs, ("A", "B"))

    def test_duplicates_detected_but_different_altloc_valid_identity(self):
        text = residue() + "\n" + atom(1, "C")
        codes = {issue.code for issue in inspect_structure(parse_pdb(text)).issues}
        self.assertIn("DUPLICATE_SERIAL", codes)
        self.assertIn("DUPLICATE_ATOM", codes)
        alternatives = parse_pdb(atom(1, "CA", alt="A") + "\n" + atom(2, "CA", alt="B"))
        self.assertNotIn("DUPLICATE_ATOM", {issue.code for issue in inspect_structure(alternatives).issues})

    def test_ter_address_reuse_detected(self):
        report = inspect_structure(parse_pdb(residue() + "\nTER\n" + residue(serial=10)))
        self.assertIn("RESIDUE_ADDRESS_REUSED", {issue.code for issue in report.issues})

    def test_nonstandard_residue_preserved(self):
        report = inspect_structure(parse_pdb(atom(1, "SE", resname="MSE", record="HETATM", element="SE")))
        self.assertEqual(report.residues[0].name, "MSE")
        self.assertIn("NONSTANDARD_RESIDUE", {issue.code for issue in report.issues})

    def test_numbering_gap_is_not_declared_missing(self):
        report = inspect_structure(parse_pdb(residue(number=1) + "\n" + residue(number=8, serial=10)))
        codes = {issue.code for issue in report.issues}
        self.assertIn("NUMBERING_GAP", codes)
        self.assertNotIn("DECLARED_MISSING_RESIDUE", codes)
        self.assertIn("不足以断言", next(issue.message for issue in report.issues if issue.code == "NUMBERING_GAP"))

    def test_missing_annotations(self):
        text = "\n".join([remark("465", "GLY", 3, insertion="A"), remark("470", "ALA", 1, atoms="CB"), residue()])
        structure = parse_pdb(text)
        self.assertEqual(len(structure.missing_annotations), 2)
        self.assertEqual(structure.missing_annotations[0].insertion_code, "A")
        self.assertEqual(structure.missing_annotations[1].atom_names, ("CB",))
        codes = {issue.code for issue in inspect_structure(structure).issues}
        self.assertIn("DECLARED_MISSING_RESIDUE", codes)
        self.assertIn("DECLARED_MISSING_ATOMS", codes)

    def test_seqres_mismatch_is_not_automatic_reconstruction(self):
        seqres = "SEQRES   1 A    2  ALA GLY"
        report = inspect_structure(parse_pdb(seqres + "\n" + residue()))
        self.assertIn("SEQRES_COORDINATE_DISCREPANCY", {issue.code for issue in report.issues})
        self.assertEqual(len(report.residues), 1)

    def test_official_remark_shapes_have_distinct_column_widths(self):
        text = "\n".join(["REMARK 465     MET A     1", "REMARK 470     ARG  A 412    CG  CD NE CZ NH1 NH2", residue()])
        annotations = parse_pdb(text).missing_annotations
        self.assertEqual(len(annotations), 2)
        self.assertEqual(annotations[0].residue_number, 1)
        self.assertEqual(annotations[1].residue_number, 412)
        self.assertEqual(annotations[1].atom_names, ("CG", "CD", "NE", "CZ", "NH1", "NH2"))

    def test_multiple_models_preserved(self):
        text = "MODEL        1\n" + residue() + "\nENDMDL\nMODEL        2\n" + residue() + "\nENDMDL\n"
        report = inspect_structure(parse_pdb(text))
        self.assertEqual(report.models, (1, 2))
        self.assertEqual(len(report.residues), 2)
        self.assertIn("MODEL_SELECTION_REQUIRED", {issue.code for issue in report.issues})

    def test_model_boundary_errors(self):
        for text in ("MODEL        1\n" + residue(), "ENDMDL\n" + residue(),
                     residue() + "\nMODEL        2\n" + residue() + "\nENDMDL",
                     "MODEL        1\n" + residue() + "\nENDMDL\n" + residue()):
            with self.subTest(text=text[:20]), self.assertRaises(PdbParseError):
                parse_pdb(text)

    def test_malformed_nonfinite_and_empty_inputs_rejected(self):
        line = atom(1, "CA")
        for text in ("ATOM      1", "data_example", "", line[:30] + f"{'NaN':>8}" + line[38:],
                     line[:22] + "oops" + line[26:]):
            with self.subTest(text=text[:35]), self.assertRaises(PdbParseError):
                parse_pdb(text)

    def test_occupancy_and_missing_element_flags(self):
        report = inspect_structure(parse_pdb(atom(1, "CA", occupancy=0, element="")))
        codes = {issue.code for issue in report.issues}
        self.assertIn("OCCUPANCY_RANGE", codes)
        self.assertIn("ELEMENT_UNKNOWN", codes)

    def test_actual_file_hash_and_no_modification(self):
        data = (residue() + "\r\n").encode("ascii")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.pdb"
            path.write_bytes(data)
            parsed = read_pdb(path)
            report = inspect_pdb(path)
            self.assertEqual(parsed.source_sha256, hashlib.sha256(data).hexdigest())
            self.assertEqual(report.source_sha256, parsed.source_sha256)
            self.assertEqual(path.read_bytes(), data)

    def test_inspection_roundtrip(self):
        report = inspect_structure(parse_pdb(residue()))
        self.assertEqual(type(report).model_validate_json(report.model_dump_json()), report)


if __name__ == "__main__":
    unittest.main()
