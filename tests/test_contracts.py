"""合成正反例：仅验证结构、交叉引用与哈希，不调用科学引擎。"""

import copy
import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from md_agent.schemas import ArtifactRef, ProtocolApprovalBinding, SimulationDraft, SimulationSpecification

FIXTURE = Path(__file__).parent / "fixtures/synthetic_spec.json"


def payload():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def validate(data):
    return SimulationSpecification.model_validate_json(json.dumps(data))


def binding_payload():
    data = payload()
    return {
        "specification": data,
        "approval": {
            "approval_id": "synthetic-approval", "scope": "protocol", "approver": "synthetic-reviewer",
            "approved_at": "2000-01-02T00:00:00+00:00", "expires_at": "2000-01-03T00:00:00+00:00",
            "spec_sha256": validate(data).content_sha256(), "evidence": data["system"]["atom_mapping"],
        },
    }


class ContractTests(unittest.TestCase):
    def assert_invalid(self, data):
        with self.assertRaises(ValidationError):
            validate(data)

    def test_amber_round_trip_json_and_python(self):
        model = validate(payload())
        self.assertEqual(model, SimulationSpecification.model_validate_json(model.model_dump_json()))
        self.assertEqual(model, SimulationSpecification.model_validate(model.model_dump()))
        self.assertEqual(model.engine_options.cut_angstrom, 8.0)

    def test_gromacs_npt_preserves_native_units(self):
        data = payload()
        data["engine_options"] = {"engine": "gromacs", "integrator": "md", "rlist_nm": 0.8}
        data["protocol"].update(ensemble="NPT", pressure={"value": 1.0, "unit": "bar"})
        model = validate(data)
        self.assertEqual(model.engine_options.rlist_nm, 0.8)
        self.assertEqual(model.protocol.pressure.unit, "bar")

    def test_unknown_fields_rejected_at_each_boundary(self):
        for path in ((), ("system",), ("protocol",), ("compute",), ("force_field",), ("analysis",)):
            with self.subTest(path=path):
                data = payload()
                target = data
                for key in path:
                    target = target[key]
                target["unexpected"] = True
                self.assert_invalid(data)

    def test_no_numeric_string_or_boolean_coercion(self):
        for value in ("1", True, 1.5):
            with self.subTest(value=value):
                data = payload()
                data["compute"]["cpus"] = value
                self.assert_invalid(data)

    def test_finite_positive_quantities(self):
        for value in (0, -1, float("nan"), float("inf"), -float("inf"), True, "300"):
            with self.subTest(value=value):
                data = payload()
                data["protocol"]["temperature"]["value"] = value
                self.assert_invalid(data)

    def test_wrong_or_missing_units(self):
        for unit in ("fs", "ns", None):
            with self.subTest(unit=unit):
                data = payload()
                data["protocol"]["timestep"]["unit"] = unit
                self.assert_invalid(data)
        data = payload()
        del data["protocol"]["temperature"]["unit"]
        self.assert_invalid(data)

    def test_duration_and_sampling_bounds(self):
        for duration in (-1.0, 0.0, 0.001, 0.05):
            with self.subTest(duration=duration):
                data = payload()
                data["protocol"]["duration"]["value"] = duration
                self.assert_invalid(data)

    def test_no_scientific_defaults(self):
        for key in ("force_field", "solvent", "protocol", "replicas", "analysis", "engine_options"):
            with self.subTest(key=key):
                data = payload()
                del data[key]
                self.assert_invalid(data)

    def test_ensemble_pressure_consistency(self):
        data = payload()
        data["protocol"]["ensemble"] = "NPT"
        self.assert_invalid(data)
        data = payload()
        data["protocol"]["pressure"] = {"value": 1.0, "unit": "bar"}
        self.assert_invalid(data)

    def test_unsupported_method_and_engine(self):
        data = payload()
        data["protocol"]["method"] = "metadynamics"
        self.assert_invalid(data)
        data = payload()
        data["engine_options"]["engine"] = "openmm"
        self.assert_invalid(data)

    def test_engine_parameters_cannot_be_mixed(self):
        data = payload()
        data["engine_options"]["rlist_nm"] = 0.8
        self.assert_invalid(data)

    def test_empty_collections_rejected(self):
        for key in ("selections", "replicas"):
            data = payload()
            data[key] = []
            self.assert_invalid(data)

    def test_replica_ids_and_seeds_unique(self):
        for duplicate_id in (True, False):
            data = payload()
            replica = copy.deepcopy(data["replicas"][0])
            if duplicate_id:
                replica["seed"] += 1
            else:
                replica["replica_id"] = "replica-2"
            data["replicas"].append(replica)
            self.assert_invalid(data)

    def test_two_replicas_accepted(self):
        data = payload()
        second = copy.deepcopy(data["replicas"][0])
        second.update(replica_id="replica-2", seed=124)
        data["replicas"].append(second)
        self.assertEqual(len(validate(data).replicas), 2)

    def test_insertion_codes_disambiguate_residues(self):
        model = validate(payload())
        self.assertEqual(len(model.system.residues), 2)
        self.assertEqual(model.selections[0].residues[0].insertion_code, "B")

    def test_duplicate_residue_mapping_rejected(self):
        data = payload()
        data["system"]["residues"].append(data["system"]["residues"][0])
        self.assert_invalid(data)

    def test_unknown_residue_or_insertion_code_rejected(self):
        for key, value in (("chain_id", "Z"), ("model_id", 2), ("residue_number", 30), ("insertion_code", "C")):
            with self.subTest(key=key):
                data = payload()
                data["selections"][0]["residues"][0][key] = value
                self.assert_invalid(data)

    def test_selection_and_analysis_references(self):
        data = payload()
        data["selections"].append(copy.deepcopy(data["selections"][0]))
        self.assert_invalid(data)
        data = payload()
        data["analysis"]["alignment_selection_id"] = "unknown"
        self.assert_invalid(data)

    def test_artifact_metadata_rejects_bad_hash_or_size(self):
        for key, value in (("sha256", "abc"), ("size_bytes", -1), ("environment_id", "   ")):
            data = payload()["system"]["structure"]
            data[key] = value
            with self.assertRaises(ValidationError):
                ArtifactRef.model_validate(data)

    def test_draft_cannot_be_used_as_complete_spec(self):
        draft = SimulationDraft.model_validate_json(json.dumps({
            "study_id": "draft", "objective": "待设计", "unresolved_choices": ["force field"],
        }))
        self.assertEqual(draft.stage, "draft")
        with self.assertRaises(ValidationError):
            SimulationSpecification.model_validate_json(draft.model_dump_json())

    def test_complete_spec_rejects_unresolved_choices(self):
        data = payload()
        data["unresolved_choices"] = ["force field"]
        self.assert_invalid(data)

    def test_hash_stable_across_roundtrip_and_key_order(self):
        data = payload()
        original = validate(data)
        reordered = dict(reversed(list(data.items())))
        self.assertEqual(original.content_sha256(), validate(reordered).content_sha256())
        self.assertEqual(original.content_sha256(), SimulationSpecification.model_validate_json(original.model_dump_json()).content_sha256())

    def test_hash_changes_with_science_inputs(self):
        data = payload()
        original = validate(data).content_sha256()
        data["protocol"]["temperature"]["value"] = 301.0
        self.assertNotEqual(original, validate(data).content_sha256())

    def test_approval_binding_roundtrip(self):
        model = ProtocolApprovalBinding.model_validate_json(json.dumps(binding_payload()))
        self.assertEqual(model, ProtocolApprovalBinding.model_validate_json(model.model_dump_json()))

    def test_changed_protocol_invalidates_approval(self):
        data = binding_payload()
        data["specification"]["revision"] += 1
        with self.assertRaises(ValidationError):
            ProtocolApprovalBinding.model_validate_json(json.dumps(data))

    def test_naive_or_reversed_approval_times_rejected(self):
        for key, value in (("approved_at", "2000-01-02T00:00:00"), ("expires_at", "2000-01-01T00:00:00+00:00")):
            data = binding_payload()
            data["approval"][key] = value
            with self.assertRaises(ValidationError):
                ProtocolApprovalBinding.model_validate_json(json.dumps(data))

    def test_unvalidated_copy_is_rechecked(self):
        model = validate(payload()).model_copy(update={"revision": "invalid"})
        with self.assertRaises(ValidationError):
            model.content_sha256()

    def test_frozen_model_and_nested_tuple(self):
        model = validate(payload())
        with self.assertRaises(ValidationError):
            model.revision = 2
        self.assertIsInstance(model.replicas, tuple)

    def test_json_schema_has_discriminator_and_forbids_extras(self):
        schema = SimulationSpecification.model_json_schema()
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["engine_options"]["discriminator"]["propertyName"], "engine")


if __name__ == "__main__":
    unittest.main()
