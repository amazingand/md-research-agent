"""本地 worker 的真实合成进程测试；不运行任何科学引擎。"""

import hashlib
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError

from md_agent.compute import BackendError, LocalBackend, SlurmInterface, TrustedProgram
from md_agent.schemas.engine import NativeInputPlan
from md_agent.schemas.job import ExecutionPlan, ExpectedOutput, InputFile, ResourceBudget, ResourceRequest


class ComputeTests(unittest.TestCase):
    def test_windows_aliases_and_reserved_paths_rejected(self):
        for path in ("_CONTROL/cancel.request", "_Control/result.json", "dir./x", "dir /x", "CON", "NUL.txt"):
            with self.subTest(path=path), self.assertRaises(ValidationError):
                ExpectedOutput(path=path, role="test", media_type="text/plain")
        source = InputFile(source="source.txt", destination="result.txt", sha256="a" * 64)
        with self.assertRaises(ValidationError):
            self.plan(inputs=(source,), outputs=(ExpectedOutput(path="RESULT.TXT", role="test", media_type="text/plain"),))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.code = "from pathlib import Path; print('synthetic worker'); Path('result.txt').write_text('synthetic result')"
        self.registry = {"synthetic": TrustedProgram(sys.executable, ("-c", self.code), lambda args: args == ())}
        self.budget = ResourceBudget(max_cpus=4, max_gpus=0, max_memory_gb=4.0, max_walltime_seconds=15)
        self.backend = self.make_backend()
        self.jobs = []

    def make_backend(self):
        return LocalBackend(self.root, self.root / "jobs.sqlite", self.registry, self.budget)

    def plan(self, **updates):
        values = dict(purpose="engineering_validation", environment_id="local", program_id="synthetic",
                      arguments=(), spec_sha256="a" * 64, inputs=(),
                      outputs=(ExpectedOutput(path="result.txt", role="synthetic", media_type="text/plain"),),
                      resources=ResourceRequest(cpus=1, gpus=0, memory_gb=0.1, walltime_seconds=10))
        values.update(updates)
        return ExecutionPlan(**values)

    def start(self, plan=None, key="test"):
        plan = plan or self.plan()
        authorization = self.backend.approve(plan, "test-admin", plan.purpose)
        snapshot = self.backend.submit(plan, authorization, key)
        self.jobs.append(snapshot.job_id)
        return snapshot

    def wait(self, job_id, backend=None):
        backend = backend or self.backend
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            snapshot = backend.poll(job_id)
            if snapshot.state in {"SUCCEEDED", "FAILED", "CANCELLED"}:
                return snapshot
            time.sleep(0.04)
        self.fail(f"job did not finish: {snapshot}")

    def tearDown(self):
        for job_id in self.jobs:
            snapshot = self.backend.poll(job_id)
            if snapshot.state not in {"SUCCEEDED", "FAILED", "CANCELLED", "UNKNOWN"}:
                self.backend.cancel(job_id)
                self.wait(job_id)
        self.temporary.cleanup()

    def test_real_local_worker_collects_verified_artifact_and_logs(self):
        start = self.start()
        end = self.wait(start.job_id)
        self.assertEqual(end.state, "SUCCEEDED")
        self.assertEqual(end.exit_code, 0)
        self.assertEqual(end.scientific_validation, "NOT_RUN")
        artifacts = self.backend.collect(start.job_id)
        self.assertEqual(artifacts[0].sha256, hashlib.sha256(b"synthetic result").hexdigest())
        self.assertEqual(artifacts[0].producer_job_id, start.job_id)
        self.assertIn("synthetic worker", (Path(end.work_directory) / "_control/stdout.log").read_text())
        self.assertEqual(self.backend.events(start.job_id)[0]["state"], "SUBMITTING")

    def test_duplicate_submission_survives_backend_reconstruction(self):
        plan = self.plan()
        authorization = self.backend.approve(plan, "test-admin", plan.purpose)
        first = self.backend.submit(plan, authorization, "stable-key")
        self.jobs.append(first.job_id)
        rebuilt = self.make_backend()
        second = rebuilt.submit(plan, authorization, "stable-key")
        self.assertEqual(first.job_id, second.job_id)
        self.assertEqual(self.wait(first.job_id, rebuilt).state, "SUCCEEDED")
        self.assertEqual(len(list((self.root / "jobs").iterdir())), 1)

    def test_unknown_submission_never_blindly_retries(self):
        plan = self.plan()
        authorization = self.backend.approve(plan, "test-admin", plan.purpose)
        with patch.object(self.backend, "_launch_worker", side_effect=TimeoutError("uncertain")) as launch:
            first = self.backend.submit(plan, authorization, "uncertain-key")
            self.assertEqual(first.state, "UNKNOWN")
            second = self.backend.submit(plan, authorization, "uncertain-key")
            self.assertEqual(first.job_id, second.job_id)
            launch.assert_called_once()

    def test_idempotency_conflict_is_not_second_job(self):
        first = self.start()
        self.wait(first.job_id)
        other = self.plan(spec_sha256="b" * 64)
        authorization = self.backend.approve(other, "test-admin", other.purpose)
        with self.assertRaises(BackendError) as error:
            self.backend.submit(other, authorization, "test")
        self.assertEqual(error.exception.code, "IDEMPOTENCY_CONFLICT")

    def test_native_plan_and_dict_cannot_execute(self):
        for value in (NativeInputPlan.model_construct(), self.plan().model_dump()):
            with self.subTest(value=type(value)), self.assertRaises(BackendError) as error:
                self.backend.submit(value, "missing", "key")
            self.assertEqual(error.exception.code, "EXECUTABLE_PLAN_REQUIRED")

    def test_missing_revoked_expired_changed_authorization_rejected(self):
        plan = self.plan()
        with self.assertRaises(BackendError):
            self.backend.submit(plan, "missing", "key")
        authorization = self.backend.approve(plan, "test-admin", plan.purpose)
        self.backend.revoke(authorization)
        with self.assertRaises(BackendError):
            self.backend.submit(plan, authorization, "key")
        authorization = self.backend.approve(plan, "test-admin", plan.purpose)
        with self.backend._db() as db:
            db.execute("UPDATE authorizations SET expires_at='2000-01-01T00:00:00+00:00' WHERE id=?", (authorization,))
        with self.assertRaises(BackendError):
            self.backend.submit(plan, authorization, "key")
        authorization = self.backend.approve(plan, "test-admin", plan.purpose)
        with self.assertRaises(BackendError):
            self.backend.submit(self.plan(spec_sha256="b" * 64), authorization, "key")

    def test_changed_trusted_program_invalidates_authorization(self):
        plan = self.plan()
        authorization = self.backend.approve(plan, "test-admin", plan.purpose)
        self.backend.registry["synthetic"] = TrustedProgram(sys.executable, ("-c", "print('different')"), lambda args: args == ())
        with self.assertRaises(BackendError) as error:
            self.backend.submit(plan, authorization, "key")
        self.assertEqual(error.exception.code, "APPROVAL_REQUIRED")

    def test_resource_limits_environment_arguments_and_unknown_program(self):
        plans = (self.plan(resources=ResourceRequest(cpus=5, gpus=0, memory_gb=0.1, walltime_seconds=10)),
                 self.plan(resources=ResourceRequest(cpus=1, gpus=1, memory_gb=0.1, walltime_seconds=10)),
                 self.plan(resources=ResourceRequest(cpus=1, gpus=0, memory_gb=0.1, walltime_seconds=10, estimated_cost_usd=0.01)),
                 self.plan(arguments=("-c", "print('injection')")), self.plan(environment_id="elsewhere"),
                 self.plan(program_id="not-registered"))
        for plan in plans:
            with self.subTest(plan=plan), self.assertRaises(BackendError):
                self.backend.approve(plan, "test-admin", plan.purpose)

    def test_input_hash_checked_and_copied(self):
        source = self.root / "source.txt"
        source.write_bytes(b"input")
        plan = self.plan(inputs=(InputFile(source="source.txt", destination="input.txt", sha256=hashlib.sha256(b"input").hexdigest()),))
        snapshot = self.start(plan)
        self.assertEqual(self.wait(snapshot.job_id).state, "SUCCEEDED")
        self.assertEqual((Path(snapshot.work_directory) / "input.txt").read_bytes(), b"input")
        bad = self.plan(inputs=(InputFile(source="source.txt", destination="input.txt", sha256="f" * 64),))
        self.assertEqual(self.start(bad, "bad-hash").state, "FAILED")

    def test_missing_output_or_wrong_hash_not_success(self):
        for index, output in enumerate((ExpectedOutput(path="absent.txt", role="synthetic", media_type="text/plain"),
                                         ExpectedOutput(path="result.txt", role="synthetic", media_type="text/plain", expected_sha256="0" * 64))):
            snapshot = self.start(self.plan(outputs=(output,)), f"output-{index}")
            self.assertEqual(self.wait(snapshot.job_id).state, "FAILED")
            with self.assertRaises(BackendError):
                self.backend.collect(snapshot.job_id)

    def test_process_nonzero_exit_fails(self):
        self.backend.registry["synthetic"] = TrustedProgram(sys.executable, ("-c", "raise SystemExit(7)"), lambda args: args == ())
        snapshot = self.start()
        end = self.wait(snapshot.job_id)
        self.assertEqual(end.state, "FAILED")
        self.assertEqual(end.exit_code, 7)

    def test_changed_output_after_success_is_not_collected(self):
        snapshot = self.start()
        self.wait(snapshot.job_id)
        (Path(snapshot.work_directory) / "result.txt").write_text("changed")
        with self.assertRaises(BackendError) as error:
            self.backend.collect(snapshot.job_id)
        self.assertEqual(error.exception.code, "ARTIFACT_CHANGED")

    def test_cancel_request_confirmed_by_worker(self):
        self.backend.registry["synthetic"] = TrustedProgram(sys.executable, ("-c", "import time; time.sleep(8)"), lambda args: args == ())
        snapshot = self.start()
        requested = self.backend.cancel(snapshot.job_id)
        self.assertEqual(requested.state, "CANCEL_REQUESTED")
        self.assertEqual(self.wait(snapshot.job_id).state, "CANCELLED")
        self.assertEqual(self.backend.cancel(snapshot.job_id).state, "CANCELLED")

    def test_walltime_enforced(self):
        self.backend.registry["synthetic"] = TrustedProgram(sys.executable, ("-c", "import time; time.sleep(8)"), lambda args: args == ())
        plan = self.plan(resources=ResourceRequest(cpus=1, gpus=0, memory_gb=0.1, walltime_seconds=1))
        end = self.wait(self.start(plan).job_id)
        self.assertEqual(end.state, "FAILED")
        self.assertEqual(end.reason, "WALLTIME_EXCEEDED")

    def test_active_resource_budget_counts_unknown_jobs(self):
        plan = self.plan(resources=ResourceRequest(cpus=4, gpus=0, memory_gb=0.1, walltime_seconds=10))
        authorization = self.backend.approve(plan, "test-admin", plan.purpose)
        with patch.object(self.backend, "_launch_worker", side_effect=TimeoutError()):
            self.assertEqual(self.backend.submit(plan, authorization, "first").state, "UNKNOWN")
        with self.assertRaises(BackendError) as error:
            self.backend.submit(plan, authorization, "second")
        self.assertEqual(error.exception.code, "RESOURCE_LIMIT")

    def test_strict_paths_and_no_input_overwrite(self):
        for path in ("../escape", "/tmp/escape", "C:/escape", "a\\b", "a/../b", "_control/finished.json", "a//b"):
            with self.subTest(path=path), self.assertRaises(ValidationError):
                ExpectedOutput(path=path, role="test", media_type="text/plain")
        with self.assertRaises(ValidationError):
            self.plan(inputs=(InputFile(source="x", destination="result.txt", sha256="a" * 64),))
        with self.assertRaises(BackendError):
            LocalBackend(self.root, self.root.parent / "outside.sqlite", self.registry, self.budget)

    def test_plan_tampering_revalidated(self):
        with self.assertRaises(BackendError):
            self.backend.approve(self.plan().model_copy(update={"resources": {"cpus": "4"}}), "test-admin", "engineering_validation")
        plan = self.plan()
        self.assertEqual(ExecutionPlan.model_validate_json(plan.model_dump_json()), plan)
        self.assertNotEqual(plan.content_sha256(), self.plan(spec_sha256="f" * 64).content_sha256())

    def test_slurm_mock_preserves_raw_states_and_cancel_request(self):
        transport = Mock()
        interface = SlurmInterface(transport)
        for raw, expected in (("PENDING", "QUEUED"), ("RUNNING", "RUNNING"), ("COMPLETED", "PROCESS_COMPLETED"),
                              ("CANCELLED by 123", "CANCELLED"), ("OUT_OF_MEMORY", "FAILED"), ("unrecognized", "UNKNOWN")):
            transport.status.return_value = (raw, 0)
            observed = interface.poll("123_4")
            self.assertEqual(observed.state, expected)
            self.assertEqual(observed.raw_state, raw)
            self.assertEqual(observed.integration_verification, "NOT_RUN")
        self.assertEqual(interface.cancel("123").state, "CANCEL_REQUESTED")
        transport.cancel.assert_called_once_with("123")
        with self.assertRaises(BackendError):
            interface.poll("123; rm -rf /")


if __name__ == "__main__":
    unittest.main()
