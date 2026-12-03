"""SSH工作台入口合成测试，不连接远端或提交模拟。"""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from md_agent.interfaces.cli import main as installed_main
from md_agent.interfaces.remote_workbench import main
from md_agent.interfaces.workbench import execute


GPU = "GPU-" + "00000000-0000-0000-0000-000000000001"  # synthetic test device


class RemoteWorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.profile = self.root / "profile.json"
        self.profile.write_text("{}")
        self.request = self.root / "request.json"
        self.request.write_text('{"run_id":"demo-1"}')
        self.model = patch("md_agent.interfaces.remote_workbench.SSHProfile.model_validate_json", return_value=object())
        self.model.start()
        self.transport_patch = patch("md_agent.interfaces.remote_workbench.OpenSSHTransport")
        self.transport = self.transport_patch.start().return_value

    def tearDown(self):
        self.transport_patch.stop()
        self.model.stop()
        self.temp.cleanup()

    @staticmethod
    def result(code=0, stdout="{}", stderr="", timeout=False):
        return SimpleNamespace(returncode=code, stdout=stdout, stderr=stderr, timed_out=timeout)

    def call(self, action, *extra):
        with redirect_stdout(io.StringIO()) as stream:
            code = main(["--profile", str(self.profile), action, *extra])
        return code, json.loads(stream.getvalue())

    def test_installed_entry_routes_readonly_inspect(self):
        self.transport.inspect.return_value = self.result(stdout="host test-node.example.invalid\n")
        with redirect_stdout(io.StringIO()) as stream:
            code = installed_main(["workbench", "remote", "--profile", str(self.profile), "inspect"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stream.getvalue())["stdout"], "host test-node.example.invalid\n")
        self.transport.inspect.assert_called_once_with()
        self.transport.dispatch.assert_not_called()
        self.transport.upload.assert_not_called()

    def test_ssh_failure_is_not_success(self):
        self.transport.inspect.return_value = self.result(255, "", "Permission denied")
        code, value = self.call("inspect")
        self.assertEqual(code, 255)
        self.assertEqual(value["status"], "FAILED")
        self.assertEqual(value["stderr"], "Permission denied")

    def test_start_passes_exact_request_without_inventing_authorization(self):
        self.transport.dispatch.return_value = self.result(stdout='{"state":"RUNNING","run_id":"demo-1"}')
        code, value = self.call("start", "--request", str(self.request))
        self.assertEqual(code, 0)
        self.assertEqual(value["remote_result"]["run_id"], "demo-1")
        self.transport.dispatch.assert_called_once_with("start", {"run_id": "demo-1"})

    def test_request_array_is_rejected_before_dispatch(self):
        self.request.write_text("[]")
        code, value = self.call("status", "--request", str(self.request))
        self.assertEqual(code, 1)
        self.assertEqual(value["status"], "FAILED")
        self.transport.dispatch.assert_not_called()

    def test_non_json_dispatch_success_is_rejected_with_raw_evidence(self):
        for stdout in ("Python startup failed", ""):
            with self.subTest(stdout=stdout):
                self.transport.dispatch.return_value = self.result(stdout=stdout)
                code, value = self.call("status", "--request", str(self.request))
                self.assertEqual(code, 1)
                self.assertEqual(value["stdout"], stdout)

    def test_upload_collect_use_only_explicit_manifest(self):
        manifest = self.root / "files.json"
        item = {"path": "project/input.pdb", "sha256": "a" * 64, "size_bytes": 3}
        manifest.write_text(json.dumps({"files": [item]}))
        for action, operation in (("upload", self.transport.upload), ("collect", self.transport.download)):
            operation.side_effect = lambda root, files: files
            code, value = self.call(action, "--manifest", str(manifest), "--local-root", str(self.root))
            self.assertEqual(code, 0)
            self.assertEqual(value["files"], [item])
            self.assertEqual(operation.call_args.args[0], self.root.resolve())
            self.assertNotIn("base64", json.dumps(value))

    def test_transfer_failure_is_reported(self):
        manifest = self.root / "files.json"
        manifest.write_text('{"files":[]}')
        self.transport.upload.side_effect = RuntimeError("remote output hash mismatch")
        code, value = self.call("upload", "--manifest", str(manifest), "--local-root", str(self.root))
        self.assertEqual(code, 1)
        self.assertIn("hash mismatch", value["error"])


class WorkbenchResourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "study").mkdir()
        programs = self.root / "programs.json"
        programs.write_text("{}")
        self.args = argparse.Namespace(command="run", project=self.root, study_dir=self.root / "study",
            work_dir=self.root / "work", prepared_json=None, output=None, programs_json=programs,
            authorization=self.root / "authorization.json", walltime_seconds=120)
        self.result = {"status": "pipeline_completed", "validation_basis": "scientific_review", "prepared": {
            "amber_topology": "a.prmtop", "amber_coordinates": "a.inpcrd", "gromacs_topology": "g.top",
            "gromacs_coordinates": "g.gro", "conversion_evidence": "mapping.json"}}
        self.load = patch("md_agent.interfaces.workbench.load_study", return_value=object())
        self.analysis = patch("md_agent.interfaces.workbench.analyze", return_value={"status": "ANALYSIS_COMPLETED"})
        self.load.start()
        self.analyze_mock = self.analysis.start()

    def tearDown(self):
        self.load.stop()
        self.analysis.stop()
        self.temp.cleanup()

    def test_existing_default_call_remains_single_cpu_without_gpu(self):
        with patch("md_agent.workflow.single_engine.run_gromacs_demo", return_value=self.result) as run:
            execute(self.args)
        resources = run.call_args.kwargs["resources"]
        self.assertTrue(all(r.cpus == 1 and r.gpus == 0 and r.memory_gb == 4 for r in resources.values()))

    def test_explicit_gpu_resources_and_environment_are_scoped_to_run(self):
        self.args.cpus, self.args.memory_gb, self.args.gpu_device = 4, 8.0, GPU
        seen = {}
        def run(**kwargs):
            seen.update(kwargs)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], GPU)
            return self.result
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "original"}):
            with patch("md_agent.workflow.single_engine.run_gromacs_demo", side_effect=run):
                execute(self.args)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "original")
        resources = seen["resources"]
        self.assertEqual((resources["gromacs"].cpus, resources["gromacs"].gpus, resources["gromacs"].memory_gb), (4, 1, 8.0))
        self.assertEqual((resources["grompp"].cpus, resources["grompp"].gpus), (1, 0))
        self.assertEqual((resources["dump"].cpus, resources["dump"].gpus), (1, 0))
        self.assertEqual(seen["authorization_file"], self.args.authorization.resolve())

    def test_failed_engine_restores_device_environment(self):
        self.args.gpu_device = GPU
        with patch.dict(os.environ, {}, clear=True):
            with patch("md_agent.workflow.single_engine.run_gromacs_demo", side_effect=RuntimeError("failed")):
                with self.assertRaises(RuntimeError):
                    execute(self.args)
            self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)

    def test_invalid_resources_never_reach_engine(self):
        for name, value in (("cpus", 5), ("cpus", True), ("memory_gb", float("inf")),
                            ("memory_gb", 0), ("gpu_device", "0; touch /tmp/x")):
            args = argparse.Namespace(**dict(vars(self.args), **{name: value}))
            with self.subTest(name=name, value=value):
                with patch("md_agent.workflow.single_engine.run_gromacs_demo") as run:
                    with self.assertRaises(ValueError):
                        execute(args)
                    run.assert_not_called()

    def test_checkpoint_saves_separate_record_and_skips_production_analysis(self):
        self.args.stop_after_first_nvt = True
        checkpoint = {"status": "pipeline_checkpoint", "validation_basis": "scientific_review"}
        with patch("md_agent.workflow.single_engine.run_gromacs_demo", return_value=checkpoint) as run:
            result = execute(self.args)
        self.assertTrue(run.call_args.kwargs["stop_after_first_nvt"])
        self.assertEqual(result["status"], "WORKBENCH_CHECKPOINT")
        self.assertTrue((self.root / "study/checkpoint-execution-result.json").is_file())
        self.assertFalse((self.root / "study/execution-result.json").exists())
        self.analyze_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
