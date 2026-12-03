"""报告归档的合成正反例；Windows 核心测试不依赖 Matplotlib。"""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

from md_agent.analysis import analyze_coordinates
from md_agent.reporting import ReportContext, SourceArtifact, write_report


def analysis():
    ref = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    second = ref.copy()
    second[3, 2] += .4
    return analyze_coordinates([ref, second], [0., 1.], atom_indices=[3], alignment_indices=[0, 1, 2],
                               masses_dalton=[1., 1., 1., 1.], contact_cutoff_nm=.8,
                               block_size_frames=1, pbc_treatment="nonperiodic")


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = {"replica1": analysis()}
        self.source_path = self.root / "synthetic-analysis.json"
        self.source_path.write_text(json.dumps(self.data), encoding="utf-8")
        self.source = SourceArtifact(path=str(self.source_path), sha256=hashlib.sha256(self.source_path.read_bytes()).hexdigest(),
                                     role="analysis_input", description="synthetic validation data; not MD")
        self.context = ReportContext(report_id="synthetic-validation", title="合成报告验证", research_question="验证归档数学与来源",
                                     source_kind="synthetic_fixture")

    def write(self, **updates):
        args = dict(output_root=self.root / "reports", context=self.context, analyses=self.data,
                    sources=[self.source], render_figures=False)
        args.update(updates)
        return write_report(**args)

    def test_actual_report_observations_and_hash_manifest(self):
        manifest = self.write()
        directory = Path(manifest["archive_path"])
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(report["observations"][0]["mean_rmsd_nm"], .2)
        self.assertEqual(report["scientific_validation"], "NOT_RUN")
        self.assertEqual(report["additional_features"]["replica1"]["dssp"], {"status": "NOT_RUN"})
        text = (directory / "report.md").read_text(encoding="utf-8")
        self.assertIn("SYNTHETIC VALIDATION", text)
        self.assertIn("不是 MD 研究结果", text)
        self.assertIn("数值图表：NOT_RUN", text)
        for item in manifest["files"]:
            self.assertEqual(hashlib.sha256((directory / item["path"]).read_bytes()).hexdigest(), item["sha256"])
        self.assertEqual(hashlib.sha256((directory / "inputs.json").read_bytes()).hexdigest(), report["input_sha256"])

    def test_refuses_overwrite_and_preserves_original(self):
        manifest = self.write()
        path = Path(manifest["archive_path"]) / "report.md"
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.write()
        self.assertEqual(path.read_bytes(), original)

    def test_changed_source_hash_rejected_before_creation(self):
        self.source_path.write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.write()
        self.assertFalse((self.root / "reports" / self.context.report_id).exists())

    def test_source_missing_rejected(self):
        with self.assertRaises(ValueError):
            self.write(sources=[])
        with self.assertRaises(FileNotFoundError):
            self.write(sources=[self.source.model_copy(update={"path": str(self.root / "absent.json")})])

    def test_nmr_is_not_time_trajectory(self):
        context = self.context.model_copy(update={"source_kind": "nmr_ensemble"})
        with self.assertRaises(ValueError):
            self.write(context=context)
        manifest = self.write(context=context, analyses={})
        text = (Path(manifest["archive_path"]) / "report.md").read_text(encoding="utf-8")
        self.assertIn("NMR 结构集合", text)
        self.assertIn("不是时间轨迹", text)

    def test_real_md_requires_protocol_engine_and_trajectory(self):
        with self.assertRaises(ValidationError):
            self.write(context=self.context.model_copy(update={"source_kind": "real_md"}))
        context = self.context.model_copy(update={"source_kind": "real_md", "protocol_sha256": "a" * 64, "engines": ("amber",)})
        with self.assertRaises(ValueError):
            self.write(context=context)
        with self.assertRaises(ValueError):
            self.write(context=context, sources=[self.source.model_copy(update={"role": "trajectory"})])

    def test_missing_data_is_not_fabricated(self):
        for key in ("rmsd_nm", "rmsf_nm", "rg_nm", "contact_frequency", "times_ps", "methods", "contact_cutoff_nm"):
            data = deepcopy(self.data)
            del data["replica1"][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.write(analyses=data)
        with self.assertRaises(ValueError):
            self.write(analyses={})

    def test_invalid_numbers_units_and_convergence_rejected(self):
        for update in ({"rmsd_nm": [0, float("nan")]}, {"rg_nm": [-1, 0]}, {"convergence": "converged"},
                       {"units": {"length": "angstrom", "time": "ps", "mass": "dalton"}}, {"times_ps": [0, 0]}):
            data = deepcopy(self.data)
            data["replica1"].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.write(analyses=data)

    def test_bad_contact_frequency_rejected(self):
        for contact in ([[1.]], [[-1.]], [[1.1]], [[float("inf")]]):
            data = deepcopy(self.data)
            data["replica1"]["contact_frequency"] = contact
            with self.subTest(contact=contact), self.assertRaises(ValueError):
                self.write(analyses=data)

    def test_unsafe_identifiers_rejected(self):
        for name in ("../escape", "/absolute", "nested/name"):
            with self.subTest(name=name), self.assertRaises(ValidationError):
                self.write(context=self.context.model_copy(update={"report_id": name}))
            with self.subTest(replica=name), self.assertRaises(ValueError):
                self.write(analyses={name: analysis()})

    def test_replica_selection_mismatch_rejected(self):
        data = {"replica1": analysis(), "replica2": analysis()}
        data["replica2"]["atom_indices"] = [2]
        with self.assertRaises(ValueError):
            self.write(analyses=data)

    def test_interpretations_and_hypotheses_remain_separate(self):
        context = self.context.model_copy(update={"interpretations": ("调用方解释",), "hypotheses": ("待检验假设",)})
        manifest = self.write(context=context)
        result = json.loads((Path(manifest["archive_path"]) / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(result["interpretations"], ["调用方解释"])
        self.assertEqual(result["hypotheses"], ["待检验假设"])
        self.assertEqual(result["scientific_validation"], "NOT_RUN")

    def test_disabled_figures_do_not_import_renderer(self):
        with patch("md_agent.reporting.archive._render", side_effect=AssertionError("must not render")):
            manifest = self.write()
        self.assertFalse(any(item["path"].endswith(".png") for item in manifest["files"]))

    def test_renderer_failure_is_recorded_without_success_manifest(self):
        # import 检测使用已存在的 numpy 模块占位；真正渲染函数在此失败注入。
        with patch.dict("sys.modules", {"matplotlib": np}), patch("md_agent.reporting.archive._render", side_effect=RuntimeError("test failure")):
            with self.assertRaises(RuntimeError):
                self.write(render_figures=True)
        directory = self.root / "reports" / self.context.report_id
        self.assertTrue((directory / "failure.json").exists())
        self.assertFalse((directory / "manifest.json").exists())

    def test_scope_and_attached_execution_record_remain_explicit(self):
        context = self.context.model_copy(update={"trajectory_scope": "diagnostic"})
        record = self.source.model_copy(update={"role": "execution_record"})
        manifest = self.write(context=context, sources=[record])
        directory = Path(manifest["archive_path"])
        result = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(result["trajectory_scope"], "diagnostic")
        self.assertEqual(manifest["trajectory_scope"], "diagnostic")
        self.assertEqual(result["execution_provenance"], "records_attached_not_reviewed")
        self.assertIn("短诊断轨迹", (directory / "report.md").read_text(encoding="utf-8"))

    def test_invalid_feature_dimensions_and_counts_rejected_before_archive(self):
        for features in (
            {"dssp": {"status": "available", "assignments": [["H"]], "residue_labels": ["ALA1"]}},
            {"dssp": {"status": "available", "assignments": [["H"], ["Q"]], "residue_labels": ["ALA1"]}},
            {"hydrogen_bonds": {"status": "available", "count_per_frame": [1]}},
            {"hydrogen_bonds": {"status": "available", "count_per_frame": [1, -1]}},
            {"hydrogen_bonds": {"status": "available", "count_per_frame": [1, .5]}},
        ):
            data = deepcopy(self.data)
            data["replica1"].update(features)
            with self.subTest(features=features), self.assertRaises(ValueError):
                self.write(analyses=data)
        self.assertFalse((self.root / "reports").exists())

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "可选图表测试需要 Matplotlib")
    def test_feature_figures_render_available_data_and_omit_unavailable(self):
        data = deepcopy(self.data)
        data["replica1"].update(
            dssp={"status": "available", "assignments": [["H", "C"], ["E", "NA"]],
                  "residue_labels": ["chain_index=0:ALA1", "chain_index=0:GLY2"]},
            hydrogen_bonds={"status": "available", "count_per_frame": [0, 2]},
        )
        manifest = self.write(analyses=data, render_figures=True)
        directory = Path(manifest["archive_path"])
        figures = {item["path"] for item in manifest["files"] if item["path"].endswith(".png")}
        self.assertEqual(len(figures), 6)
        self.assertIn("dssp-replica1.png", figures)
        self.assertIn("hydrogen-bonds-replica1.png", figures)
        for name in figures:
            self.assertEqual((directory / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        data["replica1"].update(dssp={"status": "unavailable"}, hydrogen_bonds={"status": "unavailable", "reason": "无氢"})
        context = self.context.model_copy(update={"report_id": "unavailable-features"})
        manifest = self.write(analyses=data, context=context, render_figures=True)
        names = [item["path"] for item in manifest["files"]]
        self.assertFalse(any(name.startswith(("dssp-", "hydrogen-bonds-")) for name in names))


if __name__ == "__main__":
    unittest.main()
