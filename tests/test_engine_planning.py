"""只使用合成能力与文件引用；不执行引擎或调度器。"""

import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from pydantic import TypeAdapter, ValidationError

from md_agent.engines import AmberAdapter, GromacsAdapter, PlanningError
from md_agent.schemas.engine import (
    AmberCapability, AmberNativeInputs, Capability, GromacsCapability,
    GromacsNativeInputs, NativeInputPlan,
)
from md_agent.schemas.simulation import SimulationSpecification


def setup(engine="amber"):
    data = json.loads((Path(__file__).parent / "fixtures/synthetic_spec.json").read_text(encoding="utf-8"))
    data["compute"]["gpus"] = 1
    if engine == "gromacs":
        data["engine_options"] = {"engine": "gromacs", "integrator": "md", "rlist_nm": 1.2}
    spec = SimulationSpecification.model_validate_json(json.dumps(data))
    ref = spec.system.structure
    common = dict(snapshot_id="synthetic-capability", environment_id="test",
                  executable_path="/synthetic/never-execute", version="synthetic-1",
                  build_features=("cuda",), observed_at=datetime(2000, 1, 2, tzinfo=timezone.utc),
                  source="mock", verification_level="version_probed", evidence=(ref,),
                  supported_ensembles=("NVT", "NPT"), supported_boundaries=("periodic", "nonperiodic"))
    def native_ref(kind):
        return ref.model_copy(update={"artifact_id": kind, "uri": f"synthetic://{kind}"})
    if engine == "amber":
        cap = AmberCapability(engine=engine, program="pmemd.cuda", **common)
        inputs = AmberNativeInputs(engine=engine, source_structure=ref,
                                   prmtop=native_ref("prmtop"), inpcrd=native_ref("inpcrd"))
        adapter = AmberAdapter(Mock(return_value=cap))
    else:
        cap = GromacsCapability(engine=engine, program="gmx", supported_integrators=("md", "sd", "bd"), **common)
        inputs = GromacsNativeInputs(engine=engine, source_structure=ref,
                                     topology=native_ref("top"), coordinates=native_ref("gro"), includes=())
        adapter = GromacsAdapter(Mock(return_value=cap))
    return adapter, spec, cap, inputs


def prepare(adapter, spec, cap, inputs):
    return adapter.prepare(spec, cap, spec.replicas[0].replica_id, inputs)


class EnginePlanningTests(unittest.TestCase):
    def test_probe_calls_injected_provider(self):
        adapter, _, cap, _ = setup()
        self.assertEqual(adapter.probe("test"), cap)
        adapter._provider.assert_called_once_with("amber", "test")

    def test_probe_rejects_wrong_engine_environment_and_tampering(self):
        _, _, cap, _ = setup()
        for altered in (setup("gromacs")[2], cap.model_copy(update={"environment_id": "elsewhere"}),
                        cap.model_copy(update={"version": None})):
            with self.subTest(cap=altered), self.assertRaises(PlanningError):
                AmberAdapter(Mock(return_value=altered)).probe("test")

    def test_provider_failure_is_not_success(self):
        with self.assertRaisesRegex(RuntimeError, "offline"):
            AmberAdapter(Mock(side_effect=RuntimeError("offline"))).probe("test")

    def test_native_parameter_semantics_and_outputs(self):
        for engine in ("amber", "gromacs"):
            args = setup(engine)
            plan = prepare(*args)
            expected = ({"engine": engine, "dt": 0.002, "nstlim": 500, "cut": 8.0} if engine == "amber"
                        else {"engine": engine, "dt": 0.002, "nsteps": 500, "rlist": 1.2, "integrator": "md"})
            self.assertEqual(plan.parameters.model_dump(), expected)
            self.assertEqual(plan.readiness, "not_executable")
            self.assertEqual(plan.capability.source, "mock")
            self.assertEqual(plan.specification.replicas[0].seed, args[1].replicas[0].seed)
            self.assertTrue(any("ig" in key if engine == "amber" else "gen-seed" in key
                                for key in plan.unresolved_settings))
            self.assertEqual(plan.outputs[0].native_kind, "mdout" if engine == "amber" else "tpr")
            self.assertNotIn("sha256", plan.outputs[0].model_dump())

    def test_json_and_python_roundtrip_and_schema(self):
        for engine in ("amber", "gromacs"):
            plan = prepare(*setup(engine))
            self.assertEqual(NativeInputPlan.model_validate_json(plan.model_dump_json()), plan)
            self.assertEqual(NativeInputPlan.model_validate(plan.model_dump()), plan)
            self.assertEqual(plan.content_sha256(), NativeInputPlan.model_validate_json(plan.model_dump_json()).content_sha256())
        schema = NativeInputPlan.model_json_schema()
        for field in ("capability", "inputs", "parameters"):
            self.assertEqual(schema["properties"][field]["discriminator"]["propertyName"], "engine")

    def test_capability_requires_version_timezone_evidence(self):
        _, _, cap, _ = setup()
        for update in ({"version": None}, {"observed_at": datetime(2000, 1, 1)}, {"evidence": ()},
                       {"verification_level": "scientifically_validated"}, {"source": "certified"}):
            with self.subTest(update=update), self.assertRaises(ValidationError):
                AmberCapability.model_validate(cap.model_copy(update=update))

    def test_capability_json_discriminator(self):
        for engine in ("amber", "gromacs"):
            cap = setup(engine)[2]
            self.assertEqual(TypeAdapter(Capability).validate_json(cap.model_dump_json()), cap)

    def test_discovery_is_not_version_support(self):
        adapter, spec, cap, inputs = setup()
        cap = cap.model_copy(update={"verification_level": "discovered", "version": None})
        self.assertFalse(adapter.validate(spec, cap).ok)
        with self.assertRaises(PlanningError):
            prepare(adapter, spec, cap, inputs)

    def test_unsupported_capabilities(self):
        for engine in ("amber", "gromacs"):
            adapter, spec, cap, inputs = setup(engine)
            updates = [{"supported_ensembles": ()}, {"supported_boundaries": ()}, {"environment_id": "elsewhere"}]
            updates += ([{"program": "sander"}, {"build_features": ()}] if engine == "amber"
                        else [{"supported_integrators": ()}])
            for update in updates:
                with self.subTest(engine=engine, update=update), self.assertRaises(PlanningError):
                    prepare(adapter, spec, cap.model_copy(update=update), inputs)

    def test_cuda_requires_gpu_request(self):
        adapter, spec, cap, inputs = setup()
        spec = spec.model_copy(update={"compute": spec.compute.model_copy(update={"gpus": 0})})
        with self.assertRaises(PlanningError):
            prepare(adapter, spec, cap, inputs)

    def test_cross_engine_adapter_capability_and_inputs_rejected(self):
        amber, spec, cap, inputs = setup()
        gmx, gspec, gcap, ginputs = setup("gromacs")
        for args in ((amber, gspec, gcap, ginputs), (gmx, spec, cap, inputs),
                     (amber, spec, gcap, inputs), (amber, spec, cap, ginputs)):
            with self.subTest(args=args), self.assertRaises(PlanningError):
                prepare(*args)

    def test_nonintegral_steps_rejected_without_rounding(self):
        adapter, spec, cap, inputs = setup()
        data = json.loads(spec.model_dump_json())
        data["protocol"]["duration"]["value"] = 1.001
        spec = SimulationSpecification.model_validate_json(json.dumps(data))
        self.assertEqual(adapter.validate(spec, cap).issues[0].code, "INVALID_TIME_GRID")
        with self.assertRaises(PlanningError):
            prepare(adapter, spec, cap, inputs)

    def test_decimal_step_count(self):
        adapter, spec, cap, inputs = setup()
        data = json.loads(spec.model_dump_json())
        data["protocol"]["duration"]["value"] = 0.3
        data["protocol"]["timestep"]["value"] = 0.1
        plan = prepare(adapter, SimulationSpecification.model_validate_json(json.dumps(data)), cap, inputs)
        self.assertEqual(plan.parameters.nstlim, 3)

    def test_native_inputs_lineage_replica_and_environment(self):
        for engine in ("amber", "gromacs"):
            adapter, spec, cap, inputs = setup(engine)
            field = "prmtop" if engine == "amber" else "topology"
            changed = getattr(inputs, field).model_copy(update={"environment_id": "other"})
            for update in ({field: changed}, {"source_structure": inputs.source_structure.model_copy(update={"sha256": "f" * 64})}):
                with self.subTest(engine=engine, update=update), self.assertRaises(PlanningError):
                    prepare(adapter, spec, cap, inputs.model_copy(update=update))
            with self.assertRaises(PlanningError):
                adapter.prepare(spec, cap, "absent", inputs)

    def test_gromacs_include_environment(self):
        adapter, spec, cap, inputs = setup("gromacs")
        include = inputs.topology.model_copy(update={"environment_id": "other"})
        with self.assertRaises(PlanningError):
            prepare(adapter, spec, cap, inputs.model_copy(update={"includes": (include,)}))

    def test_validation_rechecks_constructed_models(self):
        adapter, spec, cap, inputs = setup()
        spec = spec.model_copy(update={"revision": "bad"})
        self.assertEqual(adapter.validate(spec, cap).issues[0].code, "INVALID_SPEC")
        with self.assertRaises(PlanningError):
            prepare(adapter, spec, cap, inputs)

    def test_plan_tampering_rejected(self):
        plan = prepare(*setup())
        for update in ({"readiness": "ready"}, {"spec_sha256": "0" * 64}, {"unresolved_settings": ()},
                       {"outputs": ()}, {"parameters": plan.parameters.model_copy(update={"cut": 9.0})}):
            with self.subTest(update=update), self.assertRaises(ValidationError):
                plan.model_copy(update=update).content_sha256()

    def test_hash_binds_version_inputs_and_scientific_intent(self):
        adapter, spec, cap, inputs = setup()
        base = prepare(adapter, spec, cap, inputs).content_sha256()
        variants = [(spec, cap.model_copy(update={"version": "synthetic-2"}), inputs),
                    (spec, cap, inputs.model_copy(update={"prmtop": inputs.prmtop.model_copy(update={"sha256": "c" * 64})})),
                    (spec.model_copy(update={"objective": "changed synthetic objective"}), cap, inputs)]
        for other_spec, other_cap, other_inputs in variants:
            self.assertNotEqual(base, prepare(adapter, other_spec, other_cap, other_inputs).content_sha256())

    def test_unknown_fields_types_and_cross_native_parameters(self):
        plan = prepare(*setup())
        for key, value in (("rlist", 0.8), ("cut", "8.0"), ("dt", float("inf")), ("nstlim", True)):
            data = json.loads(plan.model_dump_json())
            data["parameters"][key] = value
            with self.subTest(key=key), self.assertRaises(ValidationError):
                NativeInputPlan.model_validate_json(json.dumps(data))

    def test_prepare_has_no_process_or_file_io_or_submission(self):
        args = setup()
        with patch("subprocess.run", side_effect=AssertionError("process")), \
             patch("subprocess.Popen", side_effect=AssertionError("process")), \
             patch("os.system", side_effect=AssertionError("shell")), \
             patch("builtins.open", side_effect=AssertionError("file")), \
             patch("pathlib.Path.open", side_effect=AssertionError("file")):
            plan = prepare(*args)
        args[0]._provider.assert_not_called()
        self.assertFalse(hasattr(args[0], "submit"))
        self.assertNotIn("argv", plan.model_dump())

    def test_npt_targets_preserved_but_not_resolved(self):
        for engine in ("amber", "gromacs"):
            adapter, spec, cap, inputs = setup(engine)
            data = json.loads(spec.model_dump_json())
            data["protocol"].update(ensemble="NPT", pressure={"value": 1.2, "unit": "bar"})
            plan = prepare(adapter, SimulationSpecification.model_validate_json(json.dumps(data)), cap, inputs)
            self.assertEqual(plan.specification.protocol.pressure.value, 1.2)
            self.assertEqual(plan.readiness, "not_executable")


if __name__ == "__main__":
    unittest.main()
