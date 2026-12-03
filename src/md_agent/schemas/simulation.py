"""首个经典 MD 意图契约。所有科学数值由调用方明确提供，不调度计算。"""

import hashlib
import json
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .core import (
    ApprovalRecord, ArtifactRef, ContractModel, NonNegativeFloat,
    NonNegativeInt, PositiveFloat, PositiveInt, PressureBar, TemperatureK, Text, TimePs,
)


class ResidueAddress(ContractModel):
    model_id: PositiveInt
    chain_id: str
    residue_number: int
    insertion_code: Annotated[str, Field(pattern=r"^[A-Za-z0-9]?$", max_length=1)]


class MolecularSystem(ContractModel):
    structure: ArtifactRef
    atom_mapping: ArtifactRef
    residues: Annotated[tuple[ResidueAddress, ...], Field(min_length=1)]
    chemistry_description: Text
    context_rationale: Text
    boundary: Literal["periodic", "nonperiodic"]

    @model_validator(mode="after")
    def unique_residues(self) -> Self:
        if len(set(self.residues)) != len(self.residues):
            raise ValueError("残基地址重复，无法唯一映射")
        return self


class ResidueSelection(ContractModel):
    selection_id: Text
    residues: Annotated[tuple[ResidueAddress, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_residues(self) -> Self:
        if len(set(self.residues)) != len(self.residues):
            raise ValueError("选择包含重复残基")
        return self


class ForceFieldChoice(ContractModel):
    family: Text
    name: Text
    version: Text
    source: Text
    parameter_artifacts: tuple[ArtifactRef, ...] = ()


class SolventChoice(ContractModel):
    model: Text
    source: Text
    ion_description: Text


class ProtocolSettings(ContractModel):
    method: Literal["classical_md"]
    ensemble: Literal["NVT", "NPT"]
    temperature: TemperatureK
    pressure: PressureBar | None
    timestep: TimePs
    duration: TimePs
    restraint_description: Text

    @model_validator(mode="after")
    def consistent_settings(self) -> Self:
        if self.ensemble == "NPT" and self.pressure is None:
            raise ValueError("NPT 必须显式指定压力")
        if self.ensemble == "NVT" and self.pressure is not None:
            raise ValueError("NVT 不接受压力控制设置")
        if self.duration.value < self.timestep.value:
            raise ValueError("时长不能小于时间步长")
        return self


class AmberOptions(ContractModel):
    engine: Literal["amber"]
    executable: Literal["sander", "pmemd", "pmemd.cuda"]
    cut_angstrom: PositiveFloat


class GromacsOptions(ContractModel):
    engine: Literal["gromacs"]
    integrator: Literal["md", "sd", "bd"]
    rlist_nm: PositiveFloat


EngineOptions = Annotated[AmberOptions | GromacsOptions, Field(discriminator="engine")]


class Replica(ContractModel):
    replica_id: Text
    seed: Annotated[int, Field(ge=0, le=2147483647)]
    initial_structure: ArtifactRef
    independence_rationale: Text


class AnalysisPlan(ContractModel):
    observables: Annotated[tuple[Literal["rmsd", "rmsf", "rg"], ...], Field(min_length=1)]
    selection_id: Text
    alignment_selection_id: Text
    pbc_treatment: Literal["none", "make_whole", "unwrap"]
    sampling_interval: TimePs
    uncertainty_method: Text
    decision_criteria: Text


class ComputeRequirements(ContractModel):
    backend: Literal["local", "slurm", "cloud"]
    environment_id: Text
    cpus: PositiveInt
    gpus: NonNegativeInt
    memory_gb: PositiveFloat
    walltime_seconds: PositiveInt
    cost_ceiling: NonNegativeFloat
    currency: Literal["USD"]


class SimulationDraft(ContractModel):
    schema_version: Literal["0.1"] = "0.1"
    stage: Literal["draft"] = "draft"
    study_id: Text
    objective: Text
    system: MolecularSystem | None = None
    unresolved_choices: Annotated[tuple[Text, ...], Field(min_length=1)]


class SimulationSpecification(ContractModel):
    schema_version: Literal["0.1"] = "0.1"
    stage: Literal["specified"] = "specified"
    study_id: Text
    spec_id: Text
    revision: PositiveInt
    objective: Text
    hypothesis: Text
    system: MolecularSystem
    selections: Annotated[tuple[ResidueSelection, ...], Field(min_length=1)]
    force_field: ForceFieldChoice
    solvent: SolventChoice
    protocol: ProtocolSettings
    engine_options: EngineOptions
    replicas: Annotated[tuple[Replica, ...], Field(min_length=1)]
    analysis: AnalysisPlan
    compute: ComputeRequirements

    @model_validator(mode="after")
    def check_references(self) -> Self:
        ids = [selection.selection_id for selection in self.selections]
        if len(set(ids)) != len(ids):
            raise ValueError("selection_id 必须唯一")
        for selection in self.selections:
            if not set(selection.residues).issubset(set(self.system.residues)):
                raise ValueError("选择包含体系中不存在的完整残基地址")
        if not {self.analysis.selection_id, self.analysis.alignment_selection_id}.issubset(ids):
            raise ValueError("分析引用了未知 selection_id")
        if len({r.replica_id for r in self.replicas}) != len(self.replicas):
            raise ValueError("replica_id 必须唯一")
        if len({r.seed for r in self.replicas}) != len(self.replicas):
            raise ValueError("本契约的独立 replica 必须使用不同种子")
        if self.analysis.sampling_interval.value > self.protocol.duration.value:
            raise ValueError("分析采样间隔不能超过模拟时长")
        return self

    def content_sha256(self) -> str:
        """v0.1 使用排序紧凑 JSON；重新校验以拒绝未校验的 model_copy 更新。"""
        validated = type(self).model_validate(self)
        payload = json.dumps(validated.model_dump(mode="json"), sort_keys=True,
                             ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ProtocolApprovalBinding(ContractModel):
    """只校验完整意图与批准哈希相符；不提供执行授权或签名认证。"""

    specification: SimulationSpecification
    approval: ApprovalRecord

    @model_validator(mode="after")
    def matches_specification(self) -> Self:
        if self.specification.content_sha256() != self.approval.spec_sha256:
            raise ValueError("批准哈希与当前协议不一致，须重新审批")
        return self
