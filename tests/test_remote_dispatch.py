"""远端dispatcher本地真实合成进程测试；无SSH或MD。"""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from md_agent.workflow import remote_dispatch as remote
from md_agent.workflow.contracts import digest

PROJECT = Path(__file__).resolve().parents[1]
STUB = """import argparse,json,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('workbench');p.add_argument('run')
p.add_argument('--work-dir');p.add_argument('--study-dir');p.add_argument('--stop-after-first-nvt',action='store_true')
a,rest=p.parse_known_args()
work=Path(a.work_dir);work.mkdir(parents=True,exist_ok=True)
mode=json.loads((Path(__file__).parent/'stub-mode.json').read_text())
(work/'controller-started').write_text('yes')
if mode in ('backend','backend-failure'):
 from md_agent.compute import LocalBackend,TrustedProgram
 from md_agent.schemas.job import ResourceBudget,ExecutionPlan,ResourceRequest,ExpectedOutput
 import sys
 backend=LocalBackend(work,work/'jobs.sqlite',{'synthetic':TrustedProgram(sys.executable,('-c',"import time;from pathlib import Path;time.sleep(20);Path('done').write_text('yes')"),lambda args:not args)},ResourceBudget(max_cpus=1,max_gpus=0,max_memory_gb=1.,max_walltime_seconds=30))
 plan=ExecutionPlan(purpose='engineering_validation',environment_id='local',program_id='synthetic',arguments=(),spec_sha256='0'*64,inputs=(),outputs=(ExpectedOutput(path='done',role='test',media_type='text/plain'),),resources=ResourceRequest(cpus=1,gpus=0,memory_gb=1.,walltime_seconds=30))
 token=backend.approve(plan,'test','engineering_validation',60)
 job=backend.submit(plan,token,'test-synthetic')
 (work/'backend-started').write_text(job.job_id)
 if mode=='backend-failure':raise SystemExit(7)
 while backend.poll(job.job_id).state not in {'SUCCEEDED','FAILED','CANCELLED'}:time.sleep(.1)
elif mode == 'slow':time.sleep(20)
elif mode == 'detached':time.sleep(1)
elif mode == 'failure':raise SystemExit(7)
elif mode == 'false-success':print(json.dumps({'status':'PLANNED'}));raise SystemExit(0)
(work/'data.txt').write_text('synthetic,not MD')
print(json.dumps({'status':'WORKBENCH_CHECKPOINT' if a.stop_after_first_nvt else 'WORKBENCH_COMPLETED'}))
"""


class RemoteDispatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.project = self.root / "project"
        self.package = self.project / "src/md_agent"
        shutil.copytree(PROJECT / "src/md_agent", self.package, ignore=shutil.ignore_patterns("__pycache__"))
        (self.package / "__main__.py").write_text(STUB, encoding="utf-8")
        (self.package / "stub-mode.json").write_text(json.dumps("success"))
        protocol = self.project / "examples/peptide_demo/protocol"
        protocol.mkdir(parents=True)
        for name in ("manifest.json", "candidate_parameters.json"):
            (protocol / name).write_text("{}")
        self.work = self.root / "work"
        self.work.mkdir()
        self.study = self.root / "study"
        self.study.mkdir()
        (self.study / "study.json").write_text("{}")
        self.auth = self.root / "authorization.json"
        now = datetime.now(timezone.utc)
        self.authorization = dict(
            authorization_id="test-only",
            approver="unit-test",
            decision_evidence="synthetic fixtures",
            workspace_absolute=str(self.work),
            scope="short_demo",
            manifest_sha256=digest(protocol / "manifest.json"),
            candidate_sha256=digest(protocol / "candidate_parameters.json"),
            approved_at=(now - timedelta(seconds=10)).isoformat(),
            expires_at=(now + timedelta(minutes=5)).isoformat(),
            max_cpu_core_seconds=60.0,
            max_gpu_seconds=60.0,
            max_elapsed_seconds=120,
            max_cpus=4,
            max_gpus=1,
            max_memory_gb=8.0,
            max_output_bytes=1000000,
            cost_usd=0,
        )
        self.auth.write_text(json.dumps(self.authorization))
        programs = self.root / "programs.json"
        programs.write_text("{}")
        self.request = remote.RunRequest(
            run_id="run-1",
            project=str(self.project),
            study_dir=str(self.study),
            work_dir=str(self.work),
            authorization=str(self.auth),
            programs_json=str(programs),
        )
        self.runs = []
        self.processes = []

    def tearDown(self):
        for run_id in self.runs:
            try:
                if remote.status(self.root, run_id)["state"] not in remote.TERMINAL:
                    remote.dispatch("cancel", self.root, {"run_id": run_id})
                    self.wait(run_id)
            except (OSError, ValueError):
                pass
        for process in self.processes:
            process.wait(timeout=15)
        self.temp.cleanup()

    def start(self, request=None):
        request = request or self.request
        launch = remote.subprocess.Popen

        def tracked(*args, **kwargs):
            process = launch(*args, **kwargs)
            self.processes.append(process)
            return process

        with patch.object(remote.subprocess, "Popen", side_effect=tracked):
            result = remote.start(self.root, request)
        self.runs.append(request.run_id)
        return result

    def wait(self, run_id="run-1", limit=20):
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            state = remote.status(self.root, run_id)
            if state["state"] in remote.TERMINAL or state["state"] == "UNKNOWN":
                return state
            time.sleep(0.1)
        self.fail("synthetic run did not finish")

    def await_file(self, file):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if file.exists():
                return
            time.sleep(0.1)
        self.fail(f"missing synthetic marker: {file}")

    def test_runtime_caches_stay_in_root_without_changing_parent_environment(self):
        before = os.environ.copy()
        env = remote.runtime_environment(self.root, self.project)
        for key in ("TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR", "CUDA_CACHE_PATH", "PIP_CACHE_DIR"):
            self.assertTrue(Path(env[key]).is_relative_to(self.root))
            self.assertTrue(Path(env[key]).is_dir())
        self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(dict(os.environ), before)

    def test_detached_worker_completes_and_same_request_never_relaunches(self):
        result = self.start()
        self.assertFalse(result["reused"])
        final = self.wait()
        self.assertEqual(final["state"], "SUCCEEDED", final)
        launch = json.loads((remote.directory(self.root, "run-1") / "launch.json").read_text())
        again = remote.start(self.root, self.request)
        self.assertTrue(again["reused"])
        self.assertEqual(json.loads((remote.directory(self.root, "run-1") / "launch.json").read_text()), launch)
        manifest = Path(final["artifact_manifest"])
        self.assertEqual(digest(manifest), final["artifact_manifest_sha256"])
        self.assertTrue(any(i["path"] == "work/data.txt" for i in json.loads(manifest.read_text())["files"]))

    def test_process_failure_and_false_success_are_not_success(self):
        for mode in ("failure", "false-success"):
            with self.subTest(mode=mode):
                (self.package / "stub-mode.json").write_text(json.dumps(mode))
                self.start(self.request.model_copy(update={"run_id": mode}))
                self.assertEqual(self.wait(mode)["state"], "FAILED")

    def test_different_inputs_and_concurrent_workspace_are_rejected(self):
        (self.package / "stub-mode.json").write_text(json.dumps("slow"))
        self.start()
        with self.assertRaisesRegex(ValueError, "不同请求"):
            remote.start(self.root, self.request.model_copy(update={"cpus": 2}))
        with self.assertRaisesRegex(ValueError, "workspace"):
            remote.start(self.root, self.request.model_copy(update={"run_id": "run-2"}))

    def test_checkpoint_can_continue_new_run_same_workspace(self):
        self.start(self.request.model_copy(update={"stop_after_first_nvt": True}))
        self.assertEqual(self.wait()["state"], "CHECKPOINT")
        self.start(self.request.model_copy(update={"run_id": "continued"}))
        self.assertEqual(self.wait("continued")["state"], "SUCCEEDED")

    def test_cancel_stops_real_backend_child_and_preserves_reservations(self):
        (self.package / "stub-mode.json").write_text(json.dumps("backend"))
        self.start()
        marker = self.work / "backend-started"
        self.await_file(marker)
        job_id = marker.read_text()
        result = remote.dispatch("cancel", self.root, {"run_id": "run-1"})
        self.assertEqual(result["state"], "CANCEL_REQUESTED")
        final = self.wait()
        self.assertEqual(final["state"], "CANCELLED", final)
        completed = json.loads((self.work / "jobs" / job_id / "_control/finished.json").read_text())
        self.assertTrue(completed["cancelled"])
        self.assertNotEqual(completed["exit_code"], 0)
        self.assertTrue(final["budget_reservations_preserved"])

    def test_controller_failure_also_cancels_backend_process(self):
        (self.package / "stub-mode.json").write_text(json.dumps("backend-failure"))
        self.start()
        final = self.wait()
        self.assertEqual(final["state"], "FAILED", final)
        job_id = (self.work / "backend-started").read_text()
        finished = json.loads((self.work / "jobs" / job_id / "_control/finished.json").read_text())
        self.assertTrue(finished["cancelled"])
        self.assertNotEqual(finished["exit_code"], 0)

    def test_expired_or_wrong_workspace_authorization_cannot_launch(self):
        for change in (
            {"expires_at": (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()},
            {"workspace_absolute": str(self.root / "other")},
        ):
            self.auth.write_text(json.dumps(self.authorization | change))
            with self.assertRaises(ValueError):
                remote.start(self.root, self.request)
            self.assertFalse(remote.directory(self.root, "run-1").exists())

    def test_paths_unknown_fields_and_resource_overrun_are_rejected(self):
        with self.assertRaises(ValueError):
            remote.dispatch("start", self.root, self.request.model_dump() | {"shell": "true"})
        with self.assertRaises(ValueError):
            remote.start(self.root, self.request.model_copy(update={"work_dir": str(self.root.parent)}))
        with self.assertRaises(ValueError):
            remote.start(self.root, self.request.model_copy(update={"memory_gb": 9.0}))
        with self.assertRaises(ValueError):
            remote.dispatch("logs", self.root, {"run_id": "../outside"})

    def test_unknown_submission_is_not_retried(self):
        with patch.object(remote.subprocess, "Popen", side_effect=OSError("simulated failure after intent")) as launch:
            result = self.start()
            self.assertEqual(result["state"], "UNKNOWN")
            self.assertEqual(remote.start(self.root, self.request)["state"], "UNKNOWN")
            self.assertEqual(launch.call_count, 1)
        self.runs.clear()

    def test_logs_are_bounded_and_stale_heartbeat_is_unknown(self):
        folder = remote.directory(self.root, "run-1")
        folder.mkdir(parents=True)
        remote.write_json(folder / "request.json", {"request_sha256": "0" * 64, "request": self.request.model_dump()})
        (folder / "stdout.log").write_text("one\ntwo\nthree\n")
        result = remote.dispatch("logs", self.root, {"run_id": "run-1", "tail_lines": 2})
        self.assertEqual(result["stdout.log"], "two\nthree\n")
        os.utime(folder / "request.json", (time.time() - 60, time.time() - 60))
        self.assertEqual(remote.status(self.root, "run-1")["state"], "UNKNOWN")

    def test_failed_backend_logs_are_available_without_artifact_manifest(self):
        (self.package / "stub-mode.json").write_text(json.dumps("backend-failure"))
        self.start()
        self.assertEqual(self.wait()["state"], "FAILED")
        job_id = (self.work / "backend-started").read_text()
        error = self.work / "jobs" / job_id / "_control/stderr.log"
        error.write_text("original line\nsynthetic backend failure\n")
        result = remote.dispatch("logs", self.root, {"run_id": "run-1", "tail_lines": 1})
        self.assertEqual(result["backend_jobs"][0]["job_id"], job_id)
        self.assertEqual(result["backend_jobs"][0]["logs"]["_control/stderr.log"], "synthetic backend failure\n")

    @unittest.skipUnless(os.name == "posix", "SSH工作站目标为POSIX；会话脱离在WSL验证")
    def test_submission_caller_exits_before_detached_worker_finishes(self):
        (self.package / "stub-mode.json").write_text(json.dumps("detached"))
        inventory = subprocess.run([sys.executable, "-m", "pip", "list"], capture_output=True, check=False)
        self.assertEqual(inventory.returncode, 0)
        caller = subprocess.run(
            [sys.executable, str(Path(remote.__file__)), "start", "--root", str(self.root)],
            input=self.request.model_dump_json(),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(caller.returncode, 0, caller.stderr)
        self.runs.append("run-1")
        snapshot = json.loads(caller.stdout)
        self.assertIn(snapshot["state"], {"SUBMITTING", "RUNNING"})
        launch = json.loads((remote.directory(self.root, "run-1") / "launch.json").read_text())
        self.assertNotEqual(os.getsid(launch["worker_pid"]), os.getsid(0))
        self.assertEqual(self.wait()["state"], "SUCCEEDED")

    def test_command_only_uses_fixed_workbench_and_resource_flags(self):
        req = self.request.model_copy(update={"cpus": 4, "gpu_device": "GPU-1234", "stop_after_first_nvt": True})
        args = remote.command(req)
        self.assertEqual(args[:5], [sys.executable, "-m", "md_agent", "workbench", "run"])
        self.assertIn("--stop-after-first-nvt", args)
        self.assertEqual(args[args.index("--cpus") + 1], "4")
        self.assertEqual(args[args.index("--gpu-device") + 1], "GPU-1234")


if __name__ == "__main__":
    unittest.main()
