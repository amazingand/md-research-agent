"""有限模式需求解析和结构映射的正反例。"""

import unittest

from md_agent.preparation import inspect_structure, parse_pdb
from md_agent.research import build_research_draft, parse_research_request
from test_preparation import residue


class ResearchTests(unittest.TestCase):
    def test_invalid_explicit_model_is_not_replaced_by_only_model(self):
        report = inspect_structure(parse_pdb(residue(number=2) + "\n" + residue(number=3, serial=10)))
        for token in ("-1", "1.5", "0", "first", "1abc"):
            with self.subTest(token=token):
                draft = build_research_draft(f"peptide local stability chain A residues 2-3 model {token}", "test", report)
                self.assertEqual(draft.target_residues, ())
                self.assertTrue(any("模型编号" in text for text in draft.draft.unresolved_choices))

    def test_multiple_ranges_without_repeated_prefix_remain_unresolved(self):
        for text in ("peptide local stability chain A residues 2-8 and 10-12",
                     "肽局部稳定性A链残基2-8和10-12", "肽局部稳定性A:2-8,10-12"):
            with self.subTest(text=text):
                request = parse_research_request(text)
                self.assertIsNone(request.requested_region)
                self.assertTrue(request.unresolved_choices)

    def test_chinese_request(self):
        request = parse_research_request("研究肽的局部稳定性，A链残基15至30")
        self.assertEqual(request.goal, "local_stability")
        self.assertEqual(request.research_object, "peptide")
        self.assertEqual((request.requested_region.chain_id, request.requested_region.start, request.requested_region.end), ("A", 15, 30))

    def test_english_and_short_chain_range(self):
        for text in ("Study peptide local stability in chain B residues 2-8 model 3",
                     "peptide structural stability B:2-8 model 3"):
            with self.subTest(text=text):
                region = parse_research_request(text).requested_region
                self.assertEqual((region.chain_id, region.start, region.end, region.model_id), ("B", 2, 8, 3))

    def test_ambiguous_and_unsupported_request_remains_unresolved(self):
        for text in ("帮我研究一下", "peptide local stability residues 8-2", "peptide local stability residues 1-3 and residues 5-8"):
            request = parse_research_request(text)
            self.assertTrue(request.unresolved_choices)
            self.assertIsNone(request.requested_region)

    def test_insertion_code_language_not_silently_simplified(self):
        request = parse_research_request("peptide local stability chain A residues 15A-20")
        self.assertIsNone(request.requested_region)
        self.assertTrue(any("插入码" in item for item in request.unresolved_choices))

    def test_draft_with_structure_maps_complete_addresses(self):
        report = inspect_structure(parse_pdb(residue(number=2) + "\n" + residue(number=3, serial=10)))
        draft = build_research_draft("肽局部稳定性，残基2-3", "study-test", report)
        self.assertEqual(draft.method_candidate, "classical_md")
        self.assertEqual([r.residue_number for r in draft.target_residues], [2, 3])
        self.assertEqual(draft.target_residues[0].chain_id, "A")
        self.assertEqual(draft.structure_sha256, report.source_sha256)
        self.assertEqual(draft.draft.stage, "draft")
        self.assertTrue(any("力场" in item for item in draft.draft.unresolved_choices))
        self.assertIsNone(draft.draft.system)

    def test_missing_structure_never_complete_protocol(self):
        draft = build_research_draft("肽局部稳定性，A链残基2-3", "study-test")
        self.assertEqual(draft.target_residues, ())
        self.assertIn("engineering_draft_not_approved_protocol", draft.evidence_kind)
        self.assertTrue(draft.draft.unresolved_choices)

    def test_wrong_chain_and_out_of_range(self):
        report = inspect_structure(parse_pdb(residue(number=2)))
        wrong = build_research_draft("肽局部稳定性，B链残基2-3", "test", report)
        self.assertEqual(wrong.target_residues, ())
        self.assertTrue(any("chain" in item for item in wrong.draft.unresolved_choices))
        out = build_research_draft("肽局部稳定性，A链残基2-8", "test", report)
        self.assertTrue(any("端点" in item for item in out.draft.unresolved_choices))

    def test_multimodel_requires_explicit_model(self):
        pdb = "MODEL        1\n" + residue() + "\nENDMDL\nMODEL        2\n" + residue() + "\nENDMDL\n"
        report = inspect_structure(parse_pdb(pdb))
        result = build_research_draft("peptide local stability chain A residues 1-1", "test", report)
        self.assertEqual(result.target_residues, ())
        self.assertTrue(any("model" in item for item in result.draft.unresolved_choices))

    def test_research_draft_roundtrip(self):
        draft = build_research_draft("研究蛋白局部稳定性，A链残基15-30", "test")
        self.assertEqual(type(draft).model_validate_json(draft.model_dump_json()), draft)

    def test_empty_text_rejected(self):
        with self.assertRaises(ValueError):
            parse_research_request(" ")

    def test_negation_requires_resolution(self):
        draft = build_research_draft("不要模拟肽的局部稳定性，A链残基1-3", "test")
        self.assertIsNone(draft.method_candidate)
        self.assertTrue(any("否定" in item for item in draft.draft.unresolved_choices))


if __name__ == "__main__":
    unittest.main()
