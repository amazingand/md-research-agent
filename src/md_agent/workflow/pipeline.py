"""固定候选的双引擎依赖串联；科学门禁必须由受信调用者显式提供。"""
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import field_validator, model_validator

from md_agent.engines.native import (AmberDynamics, AmberMinimization, GromacsDynamics,
                                    GromacsMinimization, render_amber, render_gromacs)
from md_agent.schemas.core import ContractModel, PositiveInt, Sha256, Text
from md_agent.schemas.job import ExecutionPlan, ResourceRequest, relative_path
from .cli import materialize
from .contracts import DemoAuthorization, digest, inside, preflight
from .execution import BudgetedExecutor
from .stages import amber_stage_plan, gromacs_stage_plan, grompp_stage_plan


class BoundFile(ContractModel):
    """工作区内实际非空文件的内容身份。"""
    path: Text
    sha256: Sha256
    size_bytes: PositiveInt

    _path = field_validator("path")(relative_path)


class PreparedArtifacts(ContractModel):
    amber_topology: Text
    amber_coordinates: Text
    gromacs_topology: Text
    gromacs_coordinates: Text
    conversion_evidence: Text
    parameter_energy_evidence: Text | None = None

    _paths = field_validator("amber_topology", "amber_coordinates", "gromacs_topology", "gromacs_coordinates",
                            "conversion_evidence")(relative_path)

    @field_validator("parameter_energy_evidence")
    @classmethod
    def optional_path(cls, value):
        return relative_path(value) if value is not None else None

    @model_validator(mode="after")
    def distinct_paths(self):
        paths = [value.casefold() for value in self.model_dump().values() if value is not None]
        if len(paths) != len(set(paths)):
            raise ValueError("准备产物与审查证据必须使用不同路径")
        return self


class ValidationRequest(ContractModel):
    stage_id: Text
    gate: Literal["initial_parameter_energy", "initial_system", "stage_artifacts"]
    engine: Literal["both", "amber", "gromacs"]
    phase: Literal["initial", "minimize", "nvt_adapt", "npt_adapt", "nvt_production"]
    operation: Literal["initial", "grompp", "simulation"]
    replica: Literal[0, 1, 2, 3]
    candidate_sha256: Sha256
    manifest_sha256: Sha256
    parameters_json: Text
    plan_sha256: Sha256 | None
    artifacts: tuple[BoundFile, ...]

    def content_sha256(self) -> str:
        valid = type(self).model_validate(self)
        encoded = json.dumps(valid.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class ValidationReceipt(ContractModel):
    validator: Text
    request_sha256: Sha256
    accepted: bool
    basis: Literal["scientific_review", "engineering_test"]
    source_kind: Literal["native_engine_artifacts", "synthetic_artifacts"]
    artifacts: tuple[BoundFile, ...]
    notes: Text


ValidationCallback = Callable[[ValidationRequest], ValidationReceipt]
MODELS = {model.__name__: model for model in (AmberMinimization, AmberDynamics, GromacsMinimization, GromacsDynamics)}
PHASES = ("nvt_adapt", "npt_adapt", "nvt_production")


def bind_files(root: Path, paths: tuple[str, ...]) -> tuple[BoundFile, ...]:
    """重新读取文件，不能接受调用者仅声称的摘要。"""
    if len({path.casefold() for path in paths}) != len(paths):
        raise ValueError("绑定文件路径重复")
    return tuple(BoundFile(path=path, sha256=digest(inside(root, path)), size_bytes=inside(root, path).stat().st_size)
                 for path in sorted(paths))


def _unchanged(root: Path, artifacts: tuple[BoundFile, ...]) -> None:
    if bind_files(root, tuple(item.path for item in artifacts)) != artifacts:
        raise ValueError("已通过门禁的产物发生变化")


def _candidate(project: Path, root: Path, selected_engine: str = "both") -> tuple[dict, dict]:
    """按实际候选字段载入并重渲染核对20个原生输入，不默改参数。"""
    protocol = project / "examples/peptide_demo/protocol"
    data = json.loads((protocol / "candidate_parameters.json").read_text(encoding="utf-8"))
    expected = {f"{engine}/minimize.{extension}" for engine, extension in (("amber", "in"), ("gromacs", "mdp"))}
    expected.update(f"{engine}/replica-{replica}/{phase}.{extension}"
                    for engine, extension in (("amber", "in"), ("gromacs", "mdp"))
                    for replica in (1, 2, 3) for phase in PHASES)
    settings = {}
    for item in data["settings"]:
        name = item["path"]
        if name not in expected or name in settings:
            raise ValueError("固定候选出现非预期或重复阶段")
        engine = name.split("/")[0]
        model_name = ("Amber" if engine == "amber" else "Gromacs") + ("Minimization" if "/minimize." in name else "Dynamics")
        if item["model"] != model_name:
            raise ValueError("候选模型与阶段/引擎不匹配")
        model = MODELS[model_name].model_validate_json(json.dumps(item["parameters"]))
        rendered = (render_amber(model) if engine == "amber" else render_gromacs(model)).encode("utf-8")
        original = inside(protocol, name).read_bytes()
        if original != rendered:
            raise ValueError("候选参数与原生输入内容不匹配")
        if isinstance(model, AmberDynamics):
            initial = name.endswith("/nvt_adapt.in")
            if (model.irest, model.ntx) != ((0, 1) if initial else (1, 5)):
                raise ValueError("AMBER初始/续跑语义与固定阶段图不匹配")
        if isinstance(model, GromacsDynamics):
            if model.continuation != ("no" if name.endswith("/nvt_adapt.mdp") else "yes"):
                raise ValueError("GROMACS continuation与固定阶段图不匹配")
        if selected_engine == "both" or selected_engine == engine:
            materialize(inside(root, f"pipeline/native/{name}"), original)
        settings[name] = model.model_dump(mode="json")
    if set(settings) != expected:
        raise ValueError("固定候选阶段不完整")
    return data, {name: value for name, value in settings.items()
                  if selected_engine == "both" or name.startswith(selected_engine + "/")}


def run_pipeline(*, project: Path, executor: BudgetedExecutor, prepared: PreparedArtifacts,
                 resources: dict[str, ResourceRequest], initial_validator: ValidationCallback,
                 stage_validator: ValidationCallback,
                 validation_basis: Literal["scientific_review", "engineering_test"] = "scientific_review",
                 selected_engine: Literal["both", "gromacs", "amber"] = "both",
                 stop_after_first_nvt: bool = False) -> dict:
    """串行运行20个科学阶段/30个后端job；无默认验证器，无直接CLI。

    engineering_test只接收测试替身executor，禁止送入真实BudgetedExecutor。
    验证器必须负责科学审查；本模块核对证据身份与依赖，不自行认定等价。
    """
    if not callable(initial_validator) or not callable(stage_validator):
        raise ValueError("初始参数/能量与逐阶段验证回调均为必需")
    if validation_basis not in {"scientific_review", "engineering_test"}:
        raise ValueError("验证依据类型无效")
    if validation_basis == "engineering_test" and isinstance(executor, BudgetedExecutor):
        raise ValueError("工程测试门禁不得放行真实BudgetedExecutor")
    root = executor.backend.root.resolve()
    auth = DemoAuthorization.model_validate(executor.authorization)
    if auth.scope != "short_demo":
        raise ValueError("完整阶段串联必须有short_demo批准")
    if Path(auth.workspace_absolute).resolve() != root:
        raise ValueError("批准工作目录不匹配")
    if selected_engine not in {"both", "gromacs", "amber"}:
        raise ValueError("引擎选择无效")
    if type(stop_after_first_nvt) is not bool or (stop_after_first_nvt and selected_engine != "gromacs"):
        raise ValueError("分段检查仅支持单GROMACS流程的布尔选项")
    required_resources = ({"amber", "grompp", "gromacs"} if selected_engine == "both" else
                          {"grompp", "gromacs"} if selected_engine == "gromacs" else {"amber"})
    if set(resources) != required_resources:
        raise ValueError("必须显式提供所选程序各自的资源计划")
    resources = {name: ResourceRequest.model_validate(value) for name, value in resources.items()}
    prepared = PreparedArtifacts.model_validate(prepared)
    project = project.resolve()
    protocol = project / "examples/peptide_demo/protocol"
    auth.validate_current(protocol / "manifest.json", protocol / "candidate_parameters.json")
    preflight(project)
    data, settings = _candidate(project, root, selected_engine)
    native_files = bind_files(root, tuple(f"pipeline/native/{name}" for name in settings))
    if selected_engine == "both" and prepared.parameter_energy_evidence is None:
        raise ValueError("旧双引擎流程要求显式初始审查证据")
    prepared_paths = prepared.model_dump(exclude_none=True)
    if selected_engine != "both":
        prepared_paths.pop("parameter_energy_evidence", None)
    initial_files = bind_files(root, tuple(prepared_paths.values()))
    binding = {"selected_engine": selected_engine, "manifest_sha256": auth.manifest_sha256,
               "candidate_sha256": auth.candidate_sha256, "validation_basis": validation_basis,
               "prepared": [item.model_dump() for item in initial_files],
               "native_inputs": [item.model_dump() for item in native_files],
               "resources": {name: value.model_dump(mode="json") for name, value in resources.items()}}
    materialize(root / "pipeline/binding.json", json.dumps(binding, sort_keys=True, indent=2).encode("utf-8"))
    receipts = []
    jobs = []

    def validate(request: ValidationRequest, callback: ValidationCallback) -> None:
        _unchanged(root, request.artifacts)
        materialize(inside(root, f"pipeline/validation/{request.stage_id}/request-{request.content_sha256()}.json"),
                    request.model_dump_json(indent=2).encode("utf-8"))
        receipt = ValidationReceipt.model_validate(callback(request))
        _unchanged(root, request.artifacts)
        if (receipt.request_sha256 != request.content_sha256() or receipt.artifacts != request.artifacts
                or receipt.basis != validation_basis
                or receipt.source_kind != ("synthetic_artifacts" if validation_basis == "engineering_test" else "native_engine_artifacts")):
            raise ValueError("验证回执没有绑定当前请求/实际产物/验证类型")
        encoded = receipt.model_dump_json(indent=2).encode("utf-8")
        receipt_hash = hashlib.sha256(encoded).hexdigest()
        location = f"pipeline/validation/{request.stage_id}/{receipt_hash}.json"
        materialize(inside(root, location), encoded)
        receipts.append(location)
        if not receipt.accepted:
            raise ValueError(f"门禁拒绝后继阶段：{request.stage_id}；{receipt.notes}")

    initial_request = ValidationRequest(stage_id="initial", gate="initial_parameter_energy" if selected_engine == "both" else "initial_system",
                                        engine=selected_engine, phase="initial",
                                        operation="initial", replica=0, candidate_sha256=auth.candidate_sha256,
                                        manifest_sha256=auth.manifest_sha256, plan_sha256=None,
                                        parameters_json=json.dumps(data, sort_keys=True), artifacts=initial_files)
    validate(initial_request, initial_validator)

    def execute(stage_id: str, plan: ExecutionPlan, *, engine: str, phase: str, replica: int,
                operation: str, parameters: dict, parent: ValidationRequest) -> tuple[dict[str, str], ValidationRequest]:
        _unchanged(root, initial_files)
        _unchanged(root, native_files)
        _unchanged(root, parent.artifacts)
        for item in plan.inputs:
            if digest(inside(root, item.source)) != item.sha256:
                raise ValueError("计划输入在提交前发生变化")
        snapshot, artifacts = executor.run(stage_id, plan, production=True)
        for item in plan.inputs:
            if digest(inside(root, item.source)) != item.sha256:
                raise ValueError("计划输入在执行期间发生变化")
        if snapshot.state != "SUCCEEDED" or snapshot.plan_sha256 != plan.content_sha256():
            raise ValueError("后端返回非成功状态或非当前计划")
        outputs = {item.path: f"jobs/{snapshot.job_id}/{item.path}" for item in plan.outputs}
        bound_outputs = bind_files(root, tuple(outputs.values()))
        recorded = {(item.uri, item.sha256, item.size_bytes) for item in artifacts}
        expected = {(inside(root, item.path).as_uri(), item.sha256, item.size_bytes) for item in bound_outputs}
        if recorded != expected:
            raise ValueError("后端收集记录与实际产物摘要不一致")
        paths = tuple({*(item.source for item in plan.inputs), *outputs.values()})
        request = ValidationRequest(stage_id=stage_id, gate="stage_artifacts", engine=engine, phase=phase,
                                    operation=operation, replica=replica, candidate_sha256=auth.candidate_sha256,
                                    manifest_sha256=auth.manifest_sha256, parameters_json=json.dumps(parameters, sort_keys=True),
                                    plan_sha256=plan.content_sha256(), artifacts=bind_files(root, paths))
        validate(request, stage_validator)
        jobs.append({"stage_id": stage_id, "job_id": snapshot.job_id, "plan_sha256": snapshot.plan_sha256,
                     "outputs": outputs, "validation_request_sha256": request.content_sha256()})
        return outputs, request

    def amber(phase: str, replica: int, restart: str, parent: ValidationRequest):
        stem = "amber/minimize" if replica == 0 else f"amber/replica-{replica}/{phase}"
        name = f"{stem}.in"
        plan = amber_stage_plan(root, auth.candidate_sha256, f"pipeline/native/{name}", prepared.amber_topology,
                                restart, resources["amber"], dynamics=replica != 0)
        return execute(stem, plan, engine="amber", phase=phase, replica=replica, operation="simulation",
                       parameters=settings[name], parent=parent)

    def gromacs(phase: str, replica: int, coordinates: str, checkpoint: str | None, parent: ValidationRequest):
        # -t用于新阶段坐标/速度初始化，不声称mdrun -cpi精确恢复耦合器状态。
        stem = "gromacs/minimize" if replica == 0 else f"gromacs/replica-{replica}/{phase}"
        name = f"{stem}.mdp"
        continuation = settings[name].get("continuation", "no") == "yes"
        compiled = grompp_stage_plan(root, auth.candidate_sha256, f"pipeline/native/{name}", prepared.gromacs_topology,
                                     coordinates, resources["grompp"], continuation=continuation, checkpoint=checkpoint)
        tpr, compile_request = execute(f"{stem}/grompp", compiled, engine="gromacs", phase=phase, replica=replica,
                                       operation="grompp", parameters=settings[name], parent=parent)
        dynamics = gromacs_stage_plan(root, auth.candidate_sha256, tpr["run.tpr"], resources["gromacs"], dynamics=replica != 0)
        return execute(stem, dynamics, engine="gromacs", phase=phase, replica=replica, operation="simulation",
                       parameters=settings[name], parent=compile_request)

    def finish(checkpoint: bool = False):
        result = {"status": "pipeline_checkpoint" if checkpoint else "pipeline_completed",
                  "selected_engine": selected_engine, "validation_basis": validation_basis,
                  "candidate_sha256": auth.candidate_sha256, "manifest_sha256": auth.manifest_sha256,
                  "jobs": jobs, "validation_receipts": receipts, "scientific_conclusion": "NOT_EVALUATED"}
        name = "checkpoint-result.json" if checkpoint else "result.json"
        materialize(root / "pipeline" / name, json.dumps(result, indent=2, sort_keys=True).encode("utf-8"))
        return result

    if selected_engine in {"both", "amber"}:
        amber_minimum, amber_min_request = amber("minimize", 0, prepared.amber_coordinates, initial_request)
    if selected_engine in {"both", "gromacs"}:
        gromacs_minimum, gromacs_min_request = gromacs("minimize", 0, prepared.gromacs_coordinates, None, initial_request)
    for replica in (1, 2, 3):
        if selected_engine in {"both", "amber"}:
            amber_previous, amber_parent = amber_minimum, amber_min_request
            for phase in PHASES:
                amber_previous, amber_parent = amber(phase, replica, amber_previous["final.rst7"], amber_parent)
        if selected_engine in {"both", "gromacs"}:
            gromacs_previous, gromacs_parent = gromacs_minimum, gromacs_min_request
            for phase in PHASES:
                gromacs_previous, gromacs_parent = gromacs(phase, replica, gromacs_previous["md.gro"],
                                                          gromacs_previous.get("md.cpt"), gromacs_parent)
                if stop_after_first_nvt and replica == 1 and phase == "nvt_adapt":
                    return finish(checkpoint=True)
    return finish()
