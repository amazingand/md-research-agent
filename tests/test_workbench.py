"""工作台连接测试；使用公共PDB、合成回执和临时SQLite，不执行引擎。"""
import contextlib
import argparse
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from md_agent.interfaces.cli import main as installed_main
from md_agent.interfaces.workbench import (analysis_inputs, checked_receipt, execute, load_study, main, plan,
                                          residue_mapping, status)
from md_agent.preparation import inspect_pdb
from md_agent.workflow.contracts import digest
from md_agent.workflow.pipeline import ValidationReceipt, ValidationRequest, bind_files

PROJECT = Path(__file__).resolve().parents[1]
QUESTION = "研究肽链A:2-8局部稳定性"


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.study_dir = self.root / "study"

    def tearDown(self):
        self.temp.cleanup()

    def make_study(self):
        plan(PROJECT, self.study_dir, QUESTION, "test-study")
        return load_study(PROJECT, self.study_dir)

    def test_installed_entry_plan_keeps_only_selected_stages_without_execution(self):
        with patch("md_agent.compute.LocalBackend.submit", side_effect=AssertionError("must not execute")):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                code = installed_main(["workbench", "plan", "--project", str(PROJECT), "--output", str(self.study_dir),
                                       "--question", QUESTION, "--study-id", "test-study"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "PLANNED")
        selected = json.loads((self.study_dir / "selected-settings.json").read_text())
        self.assertEqual(len(selected["settings"]), 10)
        self.assertTrue(all(i["path"].startswith("gromacs/") for i in selected["settings"]))
        self.assertEqual(load_study(PROJECT, self.study_dir).target_start, 2)
        self.assertFalse((self.study_dir / "authorization.json").exists())

    def test_ambiguous_request_does_not_generate_runnable_plan(self):
        with self.assertRaises(ValueError):
            plan(PROJECT, self.study_dir, "研究肽稳定性", "test-study")
        self.assertFalse((self.study_dir / "study.json").exists())

    def test_changed_research_is_rejected(self):
        self.make_study()
        (self.study_dir / "research.json").write_text("{}")
        with self.assertRaises((ValueError, KeyError)):
            load_study(PROJECT, self.study_dir)

    def test_changed_selected_parameters_are_rejected(self):
        self.make_study()
        (self.study_dir / "selected-settings.json").write_text("{}")
        with self.assertRaises(ValueError):
            load_study(PROJECT, self.study_dir)

    def test_changed_study_target_is_rejected(self):
        self.make_study()
        path = self.study_dir / "study.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["target_start"] = 3
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            load_study(PROJECT, self.study_dir)

    def test_run_missing_authorization_does_not_submit(self):
        self.make_study()
        programs = self.root / "programs.json"
        programs.write_text("{}")
        with patch("md_agent.compute.LocalBackend.submit", side_effect=AssertionError("must not execute")):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                code = main(["run", "--project", str(PROJECT), "--study-dir", str(self.study_dir),
                             "--work-dir", str(self.root / "work"), "--authorization", str(self.root / "missing.json"),
                             "--programs-json", str(programs)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output.getvalue())["status"], "FAILED")

    def test_status_does_not_create_a_database(self):
        self.assertEqual(status(self.root)["status"], "NOT_STARTED")
        self.assertFalse((self.root / "jobs.sqlite").exists())

    def test_existing_global_options_can_precede_workbench(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = installed_main(["--workspace", str(self.root), "workbench", "status", "--work-dir", str(self.root)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "NOT_STARTED")

    def test_status_reports_failure_without_mutating_database(self):
        path = self.root / "jobs.sqlite"
        with contextlib.closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE jobs(id,state,created_at,updated_at,exit_code,reason)")
            db.execute("INSERT INTO jobs VALUES('job','FAILED','now','now',1,'observed failure')")
        before = digest(path)
        result = status(self.root)
        self.assertEqual(result["counts"], {"FAILED": 1})
        self.assertEqual(result["jobs"][0]["reason"], "observed failure")
        self.assertEqual(digest(path), before)

    def receipt_fixture(self):
        directory = self.root / "jobs/job-1"
        directory.mkdir(parents=True)
        (directory / "md.xtc").write_bytes(b"synthetic-not-a-trajectory")
        report = self.root / "report.json"
        report.write_text('{"accepted": true}')
        request = ValidationRequest(stage_id="gromacs/replica-1/nvt_adapt", gate="stage_artifacts",
            engine="gromacs", phase="nvt_adapt", operation="simulation", replica=1,
            candidate_sha256="a" * 64, manifest_sha256="b" * 64, parameters_json="{}", plan_sha256="c" * 64,
            artifacts=bind_files(self.root, ("jobs/job-1/md.xtc",)))
        receipt = ValidationReceipt(validator="synthetic-test-fixture", request_sha256=request.content_sha256(),
            accepted=True, basis="scientific_review", source_kind="native_engine_artifacts", artifacts=request.artifacts,
            notes=json.dumps({"report": "report.json", "sha256": digest(report)}))
        with contextlib.closing(sqlite3.connect(self.root / "jobs.sqlite")) as db, db:
            db.execute("CREATE TABLE jobs(id,state,plan_hash)")
            db.execute("INSERT INTO jobs VALUES('job-1','SUCCEEDED',?)", (request.plan_sha256,))
        return request, receipt

    def test_receipt_must_match_successful_job(self):
        request, receipt = self.receipt_fixture()
        self.assertEqual(checked_receipt(self.root, request, receipt)["trajectory"].path, "jobs/job-1/md.xtc")
        with contextlib.closing(sqlite3.connect(self.root / "jobs.sqlite")) as db, db:
            db.execute("UPDATE jobs SET state='FAILED'")
        with self.assertRaises(ValueError):
            checked_receipt(self.root, request, receipt)

    def test_changed_trajectory_rejected(self):
        request, receipt = self.receipt_fixture()
        (self.root / "jobs/job-1/md.xtc").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            checked_receipt(self.root, request, receipt)

    def test_mock_receipt_cannot_enter_real_analysis(self):
        request, receipt = self.receipt_fixture()
        receipt = receipt.model_copy(update={"basis": "engineering_test", "source_kind": "synthetic_artifacts"})
        with self.assertRaises(ValueError):
            checked_receipt(self.root, request, receipt)

    def test_failed_or_diagnostic_record_cannot_be_called_production(self):
        study = self.make_study()
        path = self.root / "result.json"
        for state in ("FAILED", "DIAGNOSTIC_NOT_PRODUCTION"):
            path.write_text(json.dumps({"status": state}))
            with self.assertRaises(ValueError):
                analysis_inputs(self.root, path, "production", study)

    def test_json_diagnostic_receipt_and_study_binding(self):
        study = self.make_study()
        request, receipt = self.receipt_fixture()
        request = request.model_copy(update={"candidate_sha256": study.candidate_sha256,
                                             "manifest_sha256": study.manifest_sha256})
        receipt = receipt.model_copy(update={"request_sha256": request.content_sha256()})
        protocol = self.root / "short-engineering/gromacs/replica-1-2ps/result.json"
        protocol.parent.mkdir(parents=True)
        protocol.write_text('{"status":"DIAGNOSTIC_NOT_PRODUCTION"}')
        record = self.root / "diagnostic.json"
        record.write_text(json.dumps({"request": request.model_dump(mode="json"),
            "receipt": receipt.model_dump(mode="json"), "source_result_sha256": digest(protocol)}))
        trajectories, _, _, _ = analysis_inputs(self.root, record, "diagnostic", study)
        self.assertEqual(len(trajectories), 1)
        wrong_study = study.model_copy(update={"candidate_sha256": "d" * 64})
        with self.assertRaises(ValueError):
            analysis_inputs(self.root, record, "diagnostic", wrong_study)

    def run_args(self):
        self.make_study()
        programs = self.root / "programs.json"
        programs.write_text("{}")
        return argparse.Namespace(command="run", project=PROJECT, study_dir=self.study_dir,
            work_dir=self.root / "work", prepared_json=None, output=None, programs_json=programs,
            authorization=self.root / "authorization.json", walltime_seconds=120)

    def test_successful_run_automatically_calls_analysis(self):
        args = self.run_args()
        prepared = {"amber_topology": "a.prmtop", "amber_coordinates": "a.inpcrd", "gromacs_topology": "g.top",
                    "gromacs_coordinates": "g.gro", "conversion_evidence": "mapping.json"}
        result = {"status": "pipeline_completed", "validation_basis": "scientific_review", "prepared": prepared}
        with patch("md_agent.workflow.single_engine.run_gromacs_demo", return_value=result):
            with patch("md_agent.interfaces.workbench.analyze", return_value={"status": "ANALYSIS_COMPLETED"}) as analysis:
                output = execute(args)
        self.assertEqual(output["status"], "WORKBENCH_COMPLETED")
        self.assertEqual(analysis.call_count, 1)
        self.assertTrue((self.study_dir / "execution-result.json").is_file())
        self.assertEqual(analysis.call_args.args[-1], "production")

    def test_failed_run_never_calls_analysis(self):
        args = self.run_args()
        with patch("md_agent.workflow.single_engine.run_gromacs_demo", side_effect=RuntimeError("engine failed")):
            with patch("md_agent.interfaces.workbench.analyze") as analysis:
                with self.assertRaises(RuntimeError):
                    execute(args)
        analysis.assert_not_called()
        self.assertFalse((self.study_dir / "execution-result.json").exists())

    def test_existing_report_is_checked_and_reused_without_submission(self):
        args = self.run_args()
        record = self.study_dir / "execution-result.json"
        record.write_text('{"status":"pipeline_completed"}')
        report = self.study_dir / "production-report"
        report.mkdir()
        result = report / "workbench-result.json"
        result.write_text(json.dumps({"execution_record_sha256": digest(record), "trajectory_scope": "production",
                                      "study_sha256": digest(self.study_dir / "study.json")}))
        (report / "manifest.json").write_text(json.dumps({"files": [{"path": result.name, "sha256": digest(result),
                                                                     "size_bytes": result.stat().st_size}]}))
        with patch("md_agent.interfaces.workbench.analysis_inputs", return_value=([], [], record, [])):
            with patch("md_agent.workflow.single_engine.run_gromacs_demo", side_effect=AssertionError("no resubmit")):
                self.assertTrue(execute(args)["reused_report"])
                result.write_text("changed")
                with self.assertRaises((ValueError, KeyError)):
                    execute(args)

    def test_pdb_to_topology_mapping_records_zero_based_labels_and_target(self):
        study = self.make_study()
        inspection = inspect_pdb(PROJECT / "examples/peptide_demo/input/1L2Y.model1.pdb")
        residues = [SimpleNamespace(is_protein=True, name=r.name, index=i, resSeq=i,
                                   chain=SimpleNamespace(index=0)) for i, r in enumerate(inspection.residues)]
        topology = SimpleNamespace(residues=residues)
        mapping = residue_mapping(inspection, topology, study, "a" * 64)
        targets = [r for r in mapping["rows"] if r["target"]]
        self.assertEqual([r["pdb_residue_number"] for r in targets], list(range(2, 9)))
        self.assertEqual([r["topology_index"] for r in targets], list(range(1, 8)))
        residues[0].name = "ALA"
        with self.assertRaises(ValueError):
            residue_mapping(inspection, topology, study, "a" * 64)


if __name__ == "__main__":
    unittest.main()
