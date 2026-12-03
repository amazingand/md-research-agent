"""注入式能力探测、严格校验和纯计划生成；没有提交或原生进程实现。"""

from typing import Protocol

from pydantic import TypeAdapter, ValidationError

from md_agent.schemas.engine import (
    OUTPUTS, UNRESOLVED, AmberParameters, Capability, GromacsParameters, NativeInputPlan,
    NativeInputs, ValidationIssue, ValidationReport, compatibility_issues, step_count,
)
from md_agent.schemas.simulation import SimulationSpecification

CAPABILITY = TypeAdapter(Capability)


class CapabilityProvider(Protocol):
    """受信集成边界；本任务只注入 mock，不提供 shell 型 provider。"""

    def __call__(self, engine: str, environment_id: str) -> Capability: ...


class EngineAdapter(Protocol):
    def probe(self, environment_id: str) -> Capability: ...
    def validate(self, spec: SimulationSpecification, capability: Capability) -> ValidationReport: ...
    def prepare(self, spec: SimulationSpecification, capability: Capability,
                replica_id: str, inputs: NativeInputs) -> NativeInputPlan: ...


class PlanningError(ValueError):
    def __init__(self, report: ValidationReport):
        self.report = report
        super().__init__("; ".join(issue.message for issue in report.issues))


def error_report(code: str, message: str) -> ValidationReport:
    return ValidationReport(issues=(ValidationIssue(code=code, message=message),))


class _PlanningAdapter:
    engine: str

    def __init__(self, provider: CapabilityProvider):
        self._provider = provider

    def probe(self, environment_id: str) -> Capability:
        try:
            capability = CAPABILITY.validate_python(self._provider(self.engine, environment_id))
        except ValidationError as error:
            raise PlanningError(error_report("INVALID_CAPABILITY", str(error))) from error
        if capability.engine != self.engine:
            raise PlanningError(error_report("ENGINE_MISMATCH", "provider 返回错误引擎"))
        if capability.environment_id != environment_id:
            raise PlanningError(error_report("ENVIRONMENT_MISMATCH", "provider 返回错误环境"))
        return capability

    def validate(self, spec: SimulationSpecification, capability: Capability) -> ValidationReport:
        try:
            spec = SimulationSpecification.model_validate(spec)
        except ValidationError as error:
            return error_report("INVALID_SPEC", str(error))
        try:
            capability = CAPABILITY.validate_python(capability)
        except ValidationError as error:
            return error_report("INVALID_CAPABILITY", str(error))
        if spec.engine_options.engine != self.engine or capability.engine != self.engine:
            return error_report("ENGINE_MISMATCH", "adapter、意图与能力必须属于同一引擎")
        return ValidationReport(issues=compatibility_issues(spec, capability))

    def prepare(self, spec: SimulationSpecification, capability: Capability,
                replica_id: str, inputs: NativeInputs) -> NativeInputPlan:
        report = self.validate(spec, capability)
        if not report.ok:
            raise PlanningError(report)
        # 使用重校验得到的对象，避免 model_copy 绕过或字典输入产生不一致。
        spec = SimulationSpecification.model_validate(spec)
        capability = CAPABILITY.validate_python(capability)
        if self.engine == "amber":
            parameters = AmberParameters(engine="amber", dt=spec.protocol.timestep.value,
                                         nstlim=step_count(spec), cut=spec.engine_options.cut_angstrom)
        else:
            parameters = GromacsParameters(engine="gromacs", dt=spec.protocol.timestep.value,
                                           nsteps=step_count(spec), rlist=spec.engine_options.rlist_nm,
                                           integrator=spec.engine_options.integrator)
        try:
            return NativeInputPlan(specification=spec, spec_sha256=spec.content_sha256(),
                                   capability=capability, replica_id=replica_id, inputs=inputs,
                                   parameters=parameters, outputs=OUTPUTS[self.engine],
                                   unresolved_settings=UNRESOLVED[self.engine])
        except ValidationError as error:
            raise PlanningError(error_report("INVALID_INPUT", str(error))) from error


class AmberAdapter(_PlanningAdapter):
    engine = "amber"


class GromacsAdapter(_PlanningAdapter):
    engine = "gromacs"
