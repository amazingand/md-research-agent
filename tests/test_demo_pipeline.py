"""持久mock和合成文件验证阶段串联；禁止运行外部程序。"""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from md_agent.schemas.core import ArtifactRef
from md_agent.schemas.job import JobSnapshot, ResourceRequest
from md_agent.workflow.contracts import DemoAuthorization, digest, inside
from md_agent.workflow.execution import BudgetedExecutor
from md_agent.workflow.pipeline import PreparedArtifacts, ValidationReceipt, bind_files, run_pipeline

from tests.demo_project_fixture import build_test_project


class MockExecutor:
    def __init__(self, root, authorization):
        self.backend = SimpleNamespace(root=root)
        self.authorization = authorization
        self.record = root / "mock-jobs.json"
        self.saved = json.loads(self.record.read_text()) if self.record.exists() else {}
        self.calls, self.launches = [], 0
        self.fail_stage, self.corrupt_artifacts = None, False

    def run(self, stage_id, plan, *, production):
        assert production is True
        self.calls.append((stage_id, plan))
        if stage_id == self.fail_stage:
            raise RuntimeError("MOCK_BACKEND_STOP")
        for item in plan.inputs:
            assert digest(inside(self.backend.root, item.source)) == item.sha256
        if stage_id in self.saved:
            entry = self.saved[stage_id]
            assert entry["plan_sha256"] == plan.content_sha256()
        else:
            self.launches += 1
            job_id = hashlib.sha256(stage_id.encode()).hexdigest()[:24]
            directory = self.backend.root / "jobs" / job_id
            directory.mkdir(parents=True)
            for output in plan.outputs:
                (directory / output.path).write_text(f"SYNTHETIC ENGINEERING FIXTURE ONLY\n{stage_id}\n{output.path}\n")
            now = datetime.now(timezone.utc)
            snapshot = JobSnapshot(job_id=job_id, state="SUCCEEDED", plan_sha256=plan.content_sha256(),
                                   program_id=plan.program_id, created_at=now, updated_at=now, exit_code=0,
                                   reason=None, work_directory=str(directory))
            refs = tuple(ArtifactRef(artifact_id=f"{job_id}:{output.path}", environment_id="demo-local",
                                     uri=(directory / output.path).as_uri(), sha256=digest(directory / output.path),
                                     size_bytes=(directory / output.path).stat().st_size,
                                     media_type="application/octet-stream", role="synthetic_test", producer_job_id=job_id)
                         for output in plan.outputs)
            entry = {"plan_sha256": plan.content_sha256(), "snapshot": snapshot.model_dump(mode="json"),
                     "artifacts": [ref.model_dump(mode="json") for ref in refs]}
            self.saved[stage_id] = entry
            self.record.write_text(json.dumps(self.saved))
        snapshot = JobSnapshot.model_validate_json(json.dumps(entry["snapshot"]))
        artifacts = tuple(ArtifactRef.model_validate_json(json.dumps(ref)) for ref in entry["artifacts"])
        if self.corrupt_artifacts:
            artifacts = (artifacts[0].model_copy(update={"sha256": "0" * 64}), *artifacts[1:])
        return snapshot, artifacts


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prepared = PreparedArtifacts(amber_topology="prepared/system.prmtop", amber_coordinates="prepared/system.inpcrd",
                                          gromacs_topology="prepared/system.top", gromacs_coordinates="prepared/system.gro",
                                          conversion_evidence="prepared/conversion.json",
                                          parameter_energy_evidence="prepared/parameter-energy-review.json")
        for filename in self.prepared.model_dump().values():
            path = self.root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("SYNTHETIC ENGINEERING FIXTURE ONLY " + filename)
        self.project = build_test_project(self.root / "fixture-project")
        protocol = self.project / "examples/peptide_demo/protocol"
        now = datetime.now(timezone.utc)
        self.auth = DemoAuthorization(authorization_id="synthetic-pipeline-test", approver="unittest",
                                       decision_evidence="not a scientific approval", workspace_absolute=str(self.root),
                                       scope="short_demo", manifest_sha256=digest(protocol / "manifest.json"),
                                       candidate_sha256=digest(protocol / "candidate_parameters.json"),
                                       approved_at=now - timedelta(seconds=1), expires_at=now + timedelta(hours=1),
                                       max_cpu_core_seconds=900.0, max_gpu_seconds=240.0, max_elapsed_seconds=600,
                                       max_cpus=2, max_gpus=1, max_memory_gb=3.0, max_output_bytes=2 ** 23, cost_usd=0)
        self.executor = MockExecutor(self.root, self.auth)
        self.resources = {name: ResourceRequest(cpus=1, gpus=0, memory_gb=1.0, walltime_seconds=10)
                          for name in ("amber", "grompp", "gromacs")}
        self.requests = []

    def receipt(self, request, **changes):
        fields = dict(validator="mock-only-not-scientific", request_sha256=request.content_sha256(), accepted=True,
                      basis="engineering_test", source_kind="synthetic_artifacts", artifacts=request.artifacts,
                      notes="SYNTHETIC callback validates dependency wiring only")
        fields.update(changes)
        return ValidationReceipt(**fields)

    def validate(self, request):
        self.requests.append(request)
        self.assertEqual(bind_files(self.root, tuple(item.path for item in request.artifacts)), request.artifacts)
        return self.receipt(request)

    def run_pipeline(self, **changes):
        arguments = dict(project=self.project, executor=self.executor, prepared=self.prepared, resources=self.resources,
                         initial_validator=self.validate, stage_validator=self.validate, validation_basis="engineering_test")
        arguments.update(changes)
        with patch("subprocess.Popen", side_effect=AssertionError("本测试禁止启动外部程序")):
            return run_pipeline(**arguments)

    def test_complete_dependency_graph_and_replica_isolation(self):
        result = self.run_pipeline()
        self.assertEqual(len(result["jobs"]), 30)
        self.assertEqual(len(self.requests), 31)
        self.assertEqual(self.executor.launches, 30)
        self.assertEqual(result["scientific_conclusion"], "NOT_EVALUATED")
        plans = dict(self.executor.calls)
        jobs = {item["stage_id"]: item for item in result["jobs"]}
        for replica in (1, 2, 3):
            prefix = f"amber/replica-{replica}"
            inputs = {item.destination: item.source for item in plans[f"{prefix}/nvt_adapt"].inputs}
            self.assertEqual(inputs["start.rst7"], jobs["amber/minimize"]["outputs"]["final.rst7"])
            for previous, following in (("nvt_adapt", "npt_adapt"), ("npt_adapt", "nvt_production")):
                inputs = {item.destination: item.source for item in plans[f"{prefix}/{following}"].inputs}
                self.assertEqual(inputs["start.rst7"], jobs[f"{prefix}/{previous}"]["outputs"]["final.rst7"])
            prefix = f"gromacs/replica-{replica}"
            first = plans[f"{prefix}/nvt_adapt/grompp"]
            self.assertEqual(first.arguments, ())
            inputs = {item.destination: item.source for item in first.inputs}
            self.assertEqual(inputs["start.gro"], jobs["gromacs/minimize"]["outputs"]["md.gro"])
            self.assertNotIn("start.cpt", inputs)
            for previous, following in (("nvt_adapt", "npt_adapt"), ("npt_adapt", "nvt_production")):
                compiled = plans[f"{prefix}/{following}/grompp"]
                inputs = {item.destination: item.source for item in compiled.inputs}
                self.assertEqual(compiled.arguments, ("-t", "start.cpt"))
                self.assertEqual(inputs["start.cpt"], jobs[f"{prefix}/{previous}"]["outputs"]["md.cpt"])
                simulation = plans[f"{prefix}/{following}"]
                self.assertEqual(simulation.inputs[0].source, jobs[f"{prefix}/{following}/grompp"]["outputs"]["run.tpr"])
        request = next(item for item in self.requests if item.stage_id == "amber/replica-3/nvt_production")
        self.assertEqual(json.loads(request.parameters_json)["nstlim"], 200000)

    def test_gromacs_only_needs_no_energy_review_or_amber_execution(self):
        self.prepared = self.prepared.model_copy(update={"parameter_energy_evidence": None})
        self.resources.pop("amber")
        result = self.run_pipeline(selected_engine="gromacs")
        self.assertEqual(len(result["jobs"]), 20)
        self.assertEqual(len(self.requests), 21)
        self.assertEqual(result["selected_engine"], "gromacs")
        self.assertEqual(self.requests[0].gate, "initial_system")
        self.assertEqual(self.requests[0].engine, "gromacs")
        self.assertTrue(all(plan.program_id in {"grompp", "gromacs"} for _, plan in self.executor.calls))
        self.assertFalse((self.root / "pipeline/native/amber").exists())
        self.assertEqual(len(list((self.root / "pipeline/native/gromacs").rglob("*.mdp"))), 10)
        for replica in (1, 2, 3):
            self.assertIn(f"gromacs/replica-{replica}/nvt_production", [job["stage_id"] for job in result["jobs"]])

    def test_gromacs_checkpoint_resumes_without_duplicate_stages(self):
        self.resources.pop("amber")
        first = self.run_pipeline(selected_engine="gromacs", stop_after_first_nvt=True)
        self.assertEqual(first["status"], "pipeline_checkpoint")
        self.assertEqual(len(first["jobs"]), 4)
        self.assertEqual(first["jobs"][-1]["stage_id"], "gromacs/replica-1/nvt_adapt")
        self.assertFalse((self.root / "pipeline/result.json").exists())
        self.assertTrue((self.root / "pipeline/checkpoint-result.json").is_file())
        self.executor = MockExecutor(self.root, self.auth)
        final = self.run_pipeline(selected_engine="gromacs")
        self.assertEqual(final["status"], "pipeline_completed")
        self.assertEqual(self.executor.launches, 16)
        self.assertEqual(final["jobs"][:4], first["jobs"])

    def test_checkpoint_rejects_other_engine_or_non_boolean(self):
        for value in (True, "yes", 1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "分段检查"):
                self.run_pipeline(stop_after_first_nvt=value)
        self.assertEqual(self.executor.calls, [])

    def test_gromacs_resume_after_explicit_authorization_renewal(self):
        self.resources.pop("amber")
        first = self.run_pipeline(selected_engine="gromacs")
        renewed = self.auth.model_copy(update={"authorization_id": "renewed", "previous_authorization_id": self.auth.authorization_id})
        self.executor = MockExecutor(self.root, renewed)
        resumed = self.run_pipeline(selected_engine="gromacs")
        self.assertEqual(first, resumed)
        self.assertEqual(self.executor.launches, 0)

    def test_gromacs_stage_rejection_stops_chain(self):
        self.resources.pop("amber")
        with self.assertRaisesRegex(ValueError, "门禁拒绝"):
            self.run_pipeline(selected_engine="gromacs", stage_validator=lambda request: self.receipt(request, accepted=False))
        self.assertEqual([stage for stage, _ in self.executor.calls], ["gromacs/minimize/grompp"])

    def test_resume_revalidates_without_new_jobs(self):
        first = self.run_pipeline()
        self.executor = MockExecutor(self.root, self.auth)
        self.requests.clear()
        resumed = self.run_pipeline()
        self.assertEqual(first, resumed)
        self.assertEqual(self.executor.launches, 0)
        self.assertEqual(len(self.requests), 31)

    def test_midway_stop_resumes_from_persistent_executor(self):
        self.executor.fail_stage = "amber/replica-1/npt_adapt"
        with self.assertRaisesRegex(RuntimeError, "MOCK_BACKEND_STOP"):
            self.run_pipeline()
        completed = len(self.executor.saved)
        self.executor = MockExecutor(self.root, self.auth)
        result = self.run_pipeline()
        self.assertEqual(self.executor.launches, 30 - completed)
        self.assertEqual(len(result["jobs"]), 30)

    def test_scope_and_callbacks_required_before_launch(self):
        with self.assertRaisesRegex(ValueError, "回调"):
            self.run_pipeline(initial_validator=None)
        with self.assertRaisesRegex(ValueError, "回调"):
            self.run_pipeline(stage_validator=None)
        self.executor.authorization = self.auth.model_copy(update={"scope": "preparation_validation"})
        with self.assertRaisesRegex(ValueError, "short_demo"):
            self.run_pipeline()
        self.assertEqual(self.executor.calls, [])

    def test_initial_gate_rejection_leaves_zero_jobs(self):
        with self.assertRaisesRegex(ValueError, "门禁拒绝"):
            self.run_pipeline(initial_validator=lambda request: self.receipt(request, accepted=False))
        self.assertEqual(self.executor.calls, [])

    def test_stage_gate_rejection_and_exception_stop_successors(self):
        with self.assertRaisesRegex(ValueError, "门禁拒绝"):
            self.run_pipeline(stage_validator=lambda request: self.receipt(request, accepted=False))
        self.assertEqual([stage for stage, _ in self.executor.calls], ["amber/minimize"])
        self.executor.calls.clear()
        def broken(request):
            raise RuntimeError("VALIDATOR_ERROR")
        with self.assertRaisesRegex(RuntimeError, "VALIDATOR_ERROR"):
            self.run_pipeline(stage_validator=broken)
        self.assertEqual([stage for stage, _ in self.executor.calls], ["amber/minimize"])

    def test_receipt_requires_exact_hash_and_source_basis(self):
        for changes in ({"request_sha256": "0" * 64}, {"artifacts": ()}, {"basis": "scientific_review"},
                        {"source_kind": "native_engine_artifacts"}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "没有绑定"):
                self.run_pipeline(initial_validator=lambda request: self.receipt(request, **changes))
        self.assertEqual(self.executor.calls, [])

    def test_invalid_verdict_not_default_pass(self):
        for bad in (None, True, False, {"status": "passed"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_pipeline(initial_validator=lambda request: bad)
        self.assertEqual(self.executor.calls, [])

    def test_mutated_artifacts_or_future_controls_stop_successors(self):
        def tamper(request):
            (self.root / "pipeline/native/amber/replica-1/nvt_adapt.in").write_text("altered candidate")
            return self.receipt(request)
        with self.assertRaisesRegex(ValueError, "发生变化"):
            self.run_pipeline(initial_validator=tamper)
        self.assertEqual(self.executor.calls, [])

    def test_callback_mutating_bound_input_is_rejected(self):
        def tamper(request):
            (self.root / request.artifacts[0].path).write_text("tampered during callback")
            return self.receipt(request)
        with self.assertRaisesRegex(ValueError, "发生变化"):
            self.run_pipeline(initial_validator=tamper)
        self.assertEqual(self.executor.calls, [])

    def test_collected_hash_mismatch_stops_before_stage_validator(self):
        self.executor.corrupt_artifacts = True
        with self.assertRaisesRegex(ValueError, "收集记录"):
            self.run_pipeline()
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(len(self.executor.calls), 1)

    def test_engineering_gate_cannot_use_real_budgeted_executor(self):
        real_executor = BudgetedExecutor(SimpleNamespace(root=self.root), self.auth)
        with self.assertRaisesRegex(ValueError, "不得放行真实"):
            self.run_pipeline(executor=real_executor)

    def test_scientific_mode_rejects_synthetic_receipt(self):
        with self.assertRaisesRegex(ValueError, "没有绑定"):
            self.run_pipeline(validation_basis="scientific_review")
        self.assertEqual(self.executor.calls, [])


if __name__ == "__main__":
    unittest.main()
