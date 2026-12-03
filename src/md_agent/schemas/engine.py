"""引擎能力与不可执行的部分输入计划；不读取文件或运行程序。"""

import hashlib
import json
from datetime import datetime
from fractions import Fraction
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .core import ArtifactRef, ContractModel, PositiveFloat, PositiveInt, Sha256, Text
from .simulation import SimulationSpecification


class CapabilityBase(ContractModel):
    snapshot_id: Text
    environment_id: Text
    executable_path: Text
    version: Text | None
    build_features: tuple[Text, ...]
    observed_at: datetime
    source: Literal["mock", "imported_probe"]
    verification_level: Literal["discovered", "version_probed"]
    evidence: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]
    supported_ensembles: tuple[Literal["NVT", "NPT"], ...]
    supported_boundaries: tuple[Literal["periodic", "nonperiodic"], ...]

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        if self.observed_at.utcoffset() is None:
            raise ValueError("能力观察时间必须含时区")
        if self.verification_level == "version_probed" and self.version is None:
            raise ValueError("版本探测记录必须包含版本")
        return self


class AmberCapability(CapabilityBase):
    engine: Literal["amber"]
    program: Literal["sander", "pmemd", "pmemd.cuda"]


class GromacsCapability(CapabilityBase):
    engine: Literal["gromacs"]
    program: Literal["gmx"]
    supported_integrators: tuple[Literal["md", "sd", "bd"], ...]


Capability = Annotated[AmberCapability | GromacsCapability, Field(discriminator="engine")]


class AmberNativeInputs(ContractModel):
    engine: Literal["amber"]
    source_structure: ArtifactRef
    prmtop: ArtifactRef
    inpcrd: ArtifactRef


class GromacsNativeInputs(ContractModel):
    engine: Literal["gromacs"]
    source_structure: ArtifactRef
    topology: ArtifactRef
    coordinates: ArtifactRef
    includes: tuple[ArtifactRef, ...]


NativeInputs = Annotated[AmberNativeInputs | GromacsNativeInputs, Field(discriminator="engine")]


class AmberParameters(ContractModel):
    engine: Literal["amber"]
    dt: PositiveFloat = Field(description="AMBER dt，单位 ps")
    nstlim: PositiveInt
    cut: PositiveFloat = Field(description="AMBER cut，单位 Angstrom")


class GromacsParameters(ContractModel):
    engine: Literal["gromacs"]
    integrator: Literal["md", "sd", "bd"]
    dt: PositiveFloat = Field(description="GROMACS dt，单位 ps")
    nsteps: PositiveInt
    rlist: PositiveFloat = Field(description="邻居表半径，单位 nm；有效值还取决于 buffer 策略")


NativeParameters = Annotated[AmberParameters | GromacsParameters, Field(discriminator="engine")]


class ValidationIssue(ContractModel):
    code: Literal["INVALID_SPEC", "INVALID_CAPABILITY", "ENGINE_MISMATCH", "ENVIRONMENT_MISMATCH",
                  "UNSUPPORTED_CAPABILITY", "INVALID_TIME_GRID", "INVALID_INPUT"]
    message: Text


class ValidationReport(ContractModel):
    issues: tuple[ValidationIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues


def step_count(spec: SimulationSpecification) -> int:
    """按输入十进制表示精确求步数；禁止静默取整。"""
    ratio = Fraction(str(spec.protocol.duration.value)) / Fraction(str(spec.protocol.timestep.value))
    if ratio.denominator != 1:
        raise ValueError("duration 必须为 timestep 的整数倍")
    return ratio.numerator


def compatibility_issues(spec: SimulationSpecification, capability: Capability) -> tuple[ValidationIssue, ...]:
    issues = []

    def add(code: str, message: str) -> None:
        issues.append(ValidationIssue(code=code, message=message))

    if spec.engine_options.engine != capability.engine:
        add("ENGINE_MISMATCH", "意图与能力引擎不同")
    if spec.compute.environment_id != capability.environment_id:
        add("ENVIRONMENT_MISMATCH", "计算环境与能力记录不同")
    if capability.verification_level == "discovered":
        add("UNSUPPORTED_CAPABILITY", "仅发现路径不足以生成原生输入计划")
    if spec.protocol.ensemble not in capability.supported_ensembles:
        add("UNSUPPORTED_CAPABILITY", "能力记录未声明支持该 ensemble")
    if spec.system.boundary not in capability.supported_boundaries:
        add("UNSUPPORTED_CAPABILITY", "能力记录未声明支持该 boundary")
    if isinstance(capability, AmberCapability) and spec.engine_options.engine == "amber":
        if spec.engine_options.executable != capability.program:
            add("UNSUPPORTED_CAPABILITY", "AMBER 可执行程序不匹配")
        if capability.program == "pmemd.cuda" and (
            "cuda" not in capability.build_features or spec.compute.gpus < 1
        ):
            add("UNSUPPORTED_CAPABILITY", "pmemd.cuda 计划需要 CUDA 能力声明和 GPU 资源")
    if isinstance(capability, GromacsCapability) and spec.engine_options.engine == "gromacs":
        if spec.engine_options.integrator not in capability.supported_integrators:
            add("UNSUPPORTED_CAPABILITY", "能力记录未声明支持该 integrator")
    try:
        step_count(spec)
    except ValueError as error:
        add("INVALID_TIME_GRID", str(error))
    return tuple(issues)


# 这些不是已选参数；必须由后续原生协议解析和审批确定。
UNRESOLVED = {
    "amber": ("ntt/temp0/tempi", "ntp/pres0/barostat", "ntb/igb/long_range",
              "irest/ntx/ig", "ntc/ntf", "restraints", "ntpr/ntwx/ntwr", "native_file_validation"),
    "gromacs": ("tcoupl/tc-grps/ref-t", "pcoupl/ref-p", "gen-vel/gen-seed/ld-seed",
                "pbc/coulombtype/rcoulomb/rvdw", "cutoff-scheme/verlet-buffer-tolerance",
                "constraints", "restraints", "output_intervals", "grompp/native_file_validation"),
}


class OutputDeclaration(ContractModel):
    """未来原生阶段的产物角色；没有路径、内容哈希或存在性声明。"""

    role: Literal["run_log", "restart", "preprocessed_run_input", "checkpoint"]
    native_kind: Literal["mdout", "restrt", "tpr", "log", "cpt"]


OUTPUTS = {
    "amber": (OutputDeclaration(role="run_log", native_kind="mdout"),
              OutputDeclaration(role="restart", native_kind="restrt")),
    "gromacs": (OutputDeclaration(role="preprocessed_run_input", native_kind="tpr"),
                OutputDeclaration(role="run_log", native_kind="log"),
                OutputDeclaration(role="checkpoint", native_kind="cpt")),
}


class NativeInputPlan(ContractModel):
    """可序列化草案，不是 ResolvedExecutionPlan 或执行授权。"""

    schema_version: Literal["0.1"] = "0.1"
    adapter_version: Literal["0.1"] = "0.1"
    readiness: Literal["not_executable"] = "not_executable"
    specification: SimulationSpecification
    spec_sha256: Sha256
    capability: Capability
    replica_id: Text
    inputs: NativeInputs
    parameters: NativeParameters
    outputs: tuple[OutputDeclaration, ...]
    unresolved_settings: Annotated[tuple[Text, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        spec = self.specification
        if self.spec_sha256 != spec.content_sha256():
            raise ValueError("spec 哈希不匹配")
        issues = compatibility_issues(spec, self.capability)
        if issues:
            raise ValueError("; ".join(issue.message for issue in issues))
        engine = spec.engine_options.engine
        if self.inputs.engine != engine or self.parameters.engine != engine:
            raise ValueError("原生输入/参数引擎不匹配")
        replica = next((r for r in spec.replicas if r.replica_id == self.replica_id), None)
        if replica is None or replica.initial_structure != self.inputs.source_structure:
            raise ValueError("replica 或来源结构不匹配")
        refs = ((self.inputs.prmtop, self.inputs.inpcrd) if isinstance(self.inputs, AmberNativeInputs)
                else (self.inputs.topology, self.inputs.coordinates, *self.inputs.includes))
        if any(ref.environment_id != self.capability.environment_id for ref in refs):
            raise ValueError("原生输入必须属于目标环境；不隐式搬运文件")
        expected = {"engine": engine, "dt": spec.protocol.timestep.value}
        if engine == "amber":
            expected.update(nstlim=step_count(spec), cut=spec.engine_options.cut_angstrom)
        else:
            expected.update(nsteps=step_count(spec), rlist=spec.engine_options.rlist_nm,
                            integrator=spec.engine_options.integrator)
        if self.parameters.model_dump() != expected:
            raise ValueError("原生参数与意图不一致")
        if self.unresolved_settings != UNRESOLVED[engine]:
            raise ValueError("v0.1 计划必须保留全部待决设置")
        if self.outputs != OUTPUTS[engine]:
            raise ValueError("原生产物角色声明不匹配")
        return self

    def content_sha256(self) -> str:
        validated = type(self).model_validate(self)
        payload = json.dumps(validated.model_dump(mode="json"), sort_keys=True,
                             separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
