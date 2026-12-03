"""参数比较的合成正反例；不执行科学引擎。"""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

from md_agent.engines.parameter_validation import compare_parameter_structures


def fixture():
    residues = [NS(name="GLY", idx=0), NS(name="GLY", idx=1)]
    atoms = [NS(idx=i, name=f"C{i}", atomic_number=6, residue=residues[i // 3], mass=12., charge=0.,
                rmin=1.8, epsilon=.12, rmin_14=1.8, epsilon_14=.12,
                atom_type=NS(nbfix={}), exclusion_partners=[]) for i in range(5)]
    bonds = [NS(atom1=atoms[i], atom2=atoms[i+1], type=NS(k=300., req=1.5), funct=1) for i in range(4)]
    angles = [NS(atom1=atoms[i], atom2=atoms[i+1], atom3=atoms[i+2], type=NS(k=40., theteq=110.), funct=1)
              for i in range(3)]
    def term(k, per, phase):
        return NS(phi_k=k, per=per, phase=phase, scee=1.2, scnb=2.)
    proper = NS(atom1=atoms[0], atom2=atoms[1], atom3=atoms[2], atom4=atoms[3],
                type=[term(.5, 1, 0.), term(.3, 3, 180.)], improper=False, ignore_end=False)
    improper = NS(atom1=atoms[0], atom2=atoms[2], atom3=atoms[1], atom4=atoms[3],
                  type=term(1.1, 2, 180.), improper=True, ignore_end=True)
    return NS(atoms=atoms, residues=residues, bonds=bonds, angles=angles, dihedrals=[proper, improper],
              adjusts=[], nrexcl=3, combining_rule="lorentz")


class ParameterValidationTests(unittest.TestCase):
    def test_equal_and_reordered_term_list(self):
        before = fixture()
        after = deepcopy(before)
        after.dihedrals[0].type.reverse()
        result = compare_parameter_structures(before, after)
        self.assertTrue(result["parameter_tables_match"])
        self.assertEqual(result["energy_force_equivalence"], "NOT_VERIFIED")
        self.assertIn("E=k*", result["units"]["bond_k"])

    def test_native_explicit_pair_matches_amber_scaling(self):
        before = fixture()
        after = deepcopy(before)
        after.adjusts = [NS(atom1=after.atoms[0], atom2=after.atoms[3], type=NS(chgscale=1/1.2, rmin=3.6, epsilon=.06))]
        self.assertTrue(compare_parameter_structures(before, after)["parameter_tables_match"])
        after.adjusts[0].type.chgscale = 1.
        self.assertFalse(compare_parameter_structures(before, after)["parameter_tables_match"])

    def test_mutations_are_rejected(self):
        changes = [lambda s: setattr(s.atoms[0], "charge", .1), lambda s: setattr(s.atoms[0], "epsilon", .2),
                   lambda s: setattr(s.atoms[0], "rmin_14", 2.), lambda s: setattr(s.bonds[0].type, "k", 600.),
                   lambda s: setattr(s.angles[0].type, "theteq", 120.),
                   lambda s: setattr(s.dihedrals[0].type[1], "phi_k", .4),
                   lambda s: setattr(s.dihedrals[1].type, "phase", 0.),
                   lambda s: setattr(s.dihedrals[0].type[0], "scee", 2.),
                   lambda s: setattr(s.atoms[0], "residue", s.residues[1]),
                   lambda s: s.atoms[0].exclusion_partners.append(s.atoms[4])]
        for change in changes:
            with self.subTest(change=changes.index(change)):
                before, after = fixture(), fixture()
                change(after)
                try:
                    result = compare_parameter_structures(before, after)
                    self.assertEqual(result["status"], "failed")
                except ValueError:
                    pass

    def test_missing_multiterm_or_improper_rejected(self):
        before, after = fixture(), fixture()
        after.dihedrals[0].type.pop()
        self.assertFalse(compare_parameter_structures(before, after)["parameter_tables_match"])
        after = fixture()
        after.dihedrals.pop()
        self.assertFalse(compare_parameter_structures(before, after)["parameter_tables_match"])

    def test_unsupported_and_nonfinite_rejected(self):
        for field, value in (("cmaps", [object()]), ("nrexcl", 2), ("combining_rule", "geometric")):
            with self.subTest(field=field):
                after = fixture()
                setattr(after, field, value)
                with self.assertRaises(ValueError):
                    compare_parameter_structures(fixture(), after)
        after = fixture()
        after.atoms[0].epsilon = float("nan")
        with self.assertRaises(ValueError):
            compare_parameter_structures(fixture(), after)

    def test_actual_amber_exclusion_table_overrides_graph_guess(self):
        before, after = fixture(), fixture()
        before.parm_data = {"NUMBER_EXCLUDED_ATOMS": [1, 1, 1, 1, 1], "EXCLUDED_ATOMS_LIST": [2, 3, 4, 5, 0]}
        result = compare_parameter_structures(before, after)
        self.assertFalse(result["parameter_tables_match"])
        self.assertTrue(any(item["category"] == "exclusions" for item in result["differences"]))

    def test_torsion_function_forms_rejected(self):
        for index, function in ((0, 2), (0, 4), (0, 3), (1, 1), (1, 9)):
            with self.subTest(index=index, function=function):
                after = fixture()
                after.dihedrals[index].funct = function
                with self.assertRaisesRegex(ValueError, "周期函数"):
                    compare_parameter_structures(fixture(), after)
        after = fixture()
        after.dihedrals[0].funct = 9
        after.dihedrals[1].funct = 4
        self.assertTrue(compare_parameter_structures(fixture(), after)["parameter_tables_match"])

    def test_malformed_amber_exclusion_table_rejected(self):
        for counts, entries in (([0], []), ([1]*5, [2, 3, 4, 5, 6]), ([1]*5, [1, 3, 4, 5, 0]),
                                ([1]*5, [2, 3]), ([-1, 0, 0, 0, 0], [])):
            after = fixture()
            after.parm_data = {"NUMBER_EXCLUDED_ATOMS": counts, "EXCLUDED_ATOMS_LIST": entries}
            with self.assertRaises(ValueError):
                compare_parameter_structures(fixture(), after)


if __name__ == "__main__":
    unittest.main()
