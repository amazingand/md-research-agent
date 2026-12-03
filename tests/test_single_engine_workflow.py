"""单引擎入口与只读dump绑定测试；不运行科学引擎。"""
from pathlib import Path
from contextlib import closing
from datetime import datetime, timedelta, timezone
import sqlite3
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from md_agent.schemas.job import ResourceRequest
from md_agent.compute import TrustedProgram
from md_agent.workflow.cli import prepare
from md_agent.workflow.contracts import DemoAuthorization, digest
from md_agent.workflow.pipeline import bind_files
from md_agent.workflow.single_engine import budgeted_dump_provider, run_gromacs_demo
from md_agent.workflow.stages import registry
from tests.demo_project_fixture import build_test_project


class SingleEngineTests(unittest.TestCase):
    def test_preparation_without_amber_executable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = build_test_project(root / "project")
            script = root / "synthetic.py"
            script.write_text("from pathlib import Path\nimport json\n"
                "names=('system.prmtop','system.inpcrd','system.pdb') if Path('prepare.in').exists() else ('system.top','system.gro')\n"
                "for name in names: Path(name).write_text('SYNTHETIC ONLY')\n"
                "if not Path('prepare.in').exists(): Path('conversion.json').write_text(json.dumps({'synthetic':True}))\n")
            now = datetime.now(timezone.utc)
            protocol = project / "examples/peptide_demo/protocol"
            auth = DemoAuthorization(authorization_id="synthetic-gromacs-only",approver="unittest",decision_evidence="synthetic only",
                workspace_absolute=str(root / "work"),scope="short_demo",manifest_sha256=digest(protocol/"manifest.json"),
                candidate_sha256=digest(protocol/"candidate_parameters.json"),approved_at=now-timedelta(seconds=1),
                expires_at=now+timedelta(hours=1),max_cpu_core_seconds=120.0,max_gpu_seconds=1.0,max_elapsed_seconds=120,
                max_cpus=1,max_gpus=0,max_memory_gb=1.0,max_output_bytes=10000000,cost_usd=0)
            auth_file = root / "auth.json"
            auth_file.write_text(auth.model_dump_json())
            trusted = TrustedProgram(sys.executable,(str(script),),lambda args:args==())
            with patch("md_agent.workflow.cli.registry",return_value={"tleap":trusted,"convert":trusted}) as registered:
                result = prepare(project,root/"work",auth_file,{key:sys.executable for key in ("tleap","gromacs","python")},5,
                                 selected_engine="gromacs")
            self.assertIsNone(registered.call_args.args[1])
            self.assertEqual(result["production_gate"],"READY_FOR_SELECTED_SYSTEM_VALIDATION")
            self.assertNotIn("parameter_energy_evidence",result["prepared"])
            self.assertTrue((root/"work"/result["prepared"]["gromacs_topology"]).is_file())
            original_result_hash = digest(root/"work/preparation-result.json")
            initial_approval_hash = digest(root/"work/authorization.json")
            renewed = auth.model_copy(update={"authorization_id":"synthetic-renewed", "previous_authorization_id":auth.authorization_id})
            auth_file.write_text(renewed.model_dump_json())
            with patch("md_agent.workflow.cli.registry",return_value={"tleap":trusted,"convert":trusted}):
                resumed = prepare(project,root/"work",auth_file,{key:sys.executable for key in ("tleap","gromacs","python")},5,
                                  selected_engine="gromacs")
            self.assertEqual(result,resumed)
            self.assertEqual(original_result_hash,digest(root/"work/preparation-result.json"))
            self.assertEqual(initial_approval_hash,digest(root/"work/authorization.json"))
            self.assertEqual(len(list((root/"work/preparation-authorizations").glob("*.json"))),2)
            with closing(sqlite3.connect(root/"work/jobs.sqlite")) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0],2)

    def test_registration_omits_unselected_amber(self):
        path = Path(sys.executable)
        registered = registry(path, None, path, path, threads=1, gpu=False)
        self.assertNotIn("amber", registered)
        self.assertEqual(set(registered), {"tleap", "convert", "grompp", "gromacs"})

    def test_dump_binds_actual_copied_binary_and_stable_stage_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "input.tpr").write_bytes(b"synthetic TPR fixture")
            bound = bind_files(root, ("input.tpr",))[0]
            calls = []
            def run(stage, plan, *, production):
                calls.append(stage)
                self.assertTrue(production)
                directory = root / "jobs" / "synthetic"
                directory.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / plan.inputs[0].source, directory / plan.inputs[0].destination)
                (directory / "diagnostic.txt").write_text("synthetic dump")
                return SimpleNamespace(job_id="synthetic"), ()
            executor = SimpleNamespace(backend=SimpleNamespace(root=root), authorization=SimpleNamespace(candidate_sha256="a"*64), run=run)
            provider = budgeted_dump_provider(executor, ResourceRequest(cpus=1,gpus=0,memory_gb=1.0,walltime_seconds=2))
            result, identity = provider("tpr", bound)
            self.assertEqual(identity, bound.sha256)
            self.assertEqual(result.read_text(), "synthetic dump")
            provider("tpr", bound)
            self.assertEqual(calls[0], calls[1])
            (root / "input.tpr").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "已变化"):
                provider("tpr", bound)
            with self.assertRaisesRegex(ValueError, "TPR/CPT"):
                provider("edr", bound)

    def test_missing_authorization_does_not_create_backend(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch("md_agent.workflow.single_engine.LocalBackend", side_effect=AssertionError("must not start")):
                with self.assertRaises(FileNotFoundError):
                    run_gromacs_demo(project=root, work=root / "work", authorization_file=root / "absent.json",
                                     programs={}, resources={})
            self.assertFalse((root / "work").exists())


if __name__ == "__main__":
    unittest.main()
