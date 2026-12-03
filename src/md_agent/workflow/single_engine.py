"""固定1L2Y候选的GROMACS完整链；研究入口负责明确选择和批准对象。"""
from hashlib import sha256
import json
from pathlib import Path

from md_agent.compute import LocalBackend, TrustedProgram
from md_agent.schemas.job import ResourceBudget, ResourceRequest
from .cli import materialize, prepare
from .contracts import DemoAuthorization, digest, inside, preflight
from .convert import compare_structures, validate_prepared_candidate
from .execution import BudgetedExecutor
from .pipeline import BoundFile, PreparedArtifacts, ValidationReceipt, ValidationRequest, bind_files, run_pipeline
from .scientific import DumpProvider, NativeStageValidator
from .stages import plan_stage, registry


class GromacsInitialValidator:
    """重读体系与转换参数来源；不要求AMBER执行或跨引擎能量比较。"""

    def __init__(self, root: Path, project: Path, prepared: PreparedArtifacts):
        self.root, self.project = root.resolve(), project.resolve()
        self.prepared = PreparedArtifacts.model_validate(prepared)

    def __call__(self, request: ValidationRequest) -> ValidationReceipt:
        report = {"accepted": False, "scope": "selected_gromacs_system_and_conversion_parameters"}
        try:
            if request.engine != "gromacs" or request.gate != "initial_system":
                raise ValueError("只接受GROMACS初始体系请求")
            expected = self.prepared.model_dump(exclude_none=True)
            expected.pop("parameter_energy_evidence", None)
            if bind_files(self.root, tuple(expected.values())) != request.artifacts:
                raise ValueError("初始请求未绑定当前体系")
            import parmed
            from md_agent.engines.parameter_validation import validate_parameter_files
            if parmed.__version__ != "4.3.0":
                raise ValueError("准备参数读取要求ParmEd4.3.0")
            paths = {name: inside(self.root, value) for name, value in expected.items()}
            original = parmed.load_file(str(paths["amber_topology"]), xyz=str(paths["amber_coordinates"]))
            converted = parmed.load_file(str(paths["gromacs_topology"]), xyz=str(paths["gromacs_coordinates"]))
            source = self.project / "examples/peptide_demo/input/1L2Y.model1.pdb"
            report["composition"] = validate_prepared_candidate(original, parmed.load_file(str(source)))
            report["mapping"] = compare_structures(original, converted)
            parameters = validate_parameter_files(paths["amber_topology"], paths["gromacs_topology"])
            report["parameter_preservation"] = {key: parameters[key] for key in
                                                ("status", "parameter_tables_match", "counts", "differences", "provenance")}
            if not parameters["parameter_tables_match"]:
                raise ValueError("准备到GROMACS格式转换未保留指定参数")
            conversion = json.loads(paths["conversion_evidence"].read_text(encoding="utf-8"))
            if conversion.get("mapping_check") != "passed" or conversion.get("parmed_version") != "4.3.0":
                raise ValueError("缺少已完成的转换来源记录")
            if conversion.get("atom_count") != report["mapping"]["atom_count"]:
                raise ValueError("转换记录原子数与实际产物不符")
            report["input_structure_sha256"] = digest(source)
            report["accepted"] = True
        except (ValueError, OSError, RuntimeError, ImportError) as error:
            report["error"] = f"{type(error).__name__}: {error}"
        encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
        location = f"scientific-validation/initial-gromacs-{sha256(encoded).hexdigest()}.json"
        materialize(inside(self.root, location), encoded)
        return ValidationReceipt(validator="gromacs-prepared-system-v1", request_sha256=request.content_sha256(),
                                 accepted=report["accepted"], basis="scientific_review",
                                 source_kind="native_engine_artifacts", artifacts=request.artifacts,
                                 notes=json.dumps({"report": location, "sha256": digest(inside(self.root, location)),
                                                   "error": report.get("error")}, ensure_ascii=False))


def budgeted_dump_provider(executor: BudgetedExecutor, resources: ResourceRequest) -> DumpProvider:
    """内容寻址阶段复用已完成dump，并核对复制输入身份。"""
    def dump(kind: str, bound: BoundFile) -> tuple[Path, str]:
        if kind not in {"tpr", "cpt"}:
            raise ValueError("只允许TPR/CPT读取")
        root = executor.backend.root
        if bind_files(root, (bound.path,))[0] != bound:
            raise ValueError("dump输入已变化")
        name = "run.tpr" if kind == "tpr" else "md.cpt"
        plan = plan_stage(root, f"dump-{kind}", executor.authorization.candidate_sha256,
                          {name: bound.path}, ("diagnostic.txt",), resources)
        snapshot, _ = executor.run(f"gromacs-dump/{kind}/{bound.sha256}", plan, production=True)
        directory = root / "jobs" / snapshot.job_id
        if digest(directory / name) != bound.sha256:
            raise ValueError("dump工作输入未对应当前产物")
        return directory / "diagnostic.txt", bound.sha256
    return dump


def run_gromacs_demo(*, project: Path, work: Path, authorization_file: Path, programs: dict[str, str],
                     resources: dict[str, ResourceRequest], prepared: PreparedArtifacts | None = None,
                     stop_after_first_nvt: bool = False) -> dict:
    """获批后准备或复用实际体系，再执行三个重复，返回可分析的生产轨迹索引。"""
    project, work = project.resolve(), work.resolve()
    authorization = DemoAuthorization.model_validate_json(authorization_file.read_text(encoding="utf-8-sig"))
    protocol = project / "examples/peptide_demo/protocol"
    authorization.validate_current(protocol / "manifest.json", protocol / "candidate_parameters.json")
    if authorization.scope != "short_demo":
        raise ValueError("完整GROMACS流程需要short_demo批准")
    if set(resources) != {"grompp", "gromacs", "dump"}:
        raise ValueError("需显式grompp/gromacs/dump资源")
    resources = {name: ResourceRequest.model_validate(value) for name, value in resources.items()}
    required = {"gromacs", "python"} | ({"tleap"} if prepared is None else set())
    if not required.issubset(programs):
        raise ValueError("缺少所选引擎程序路径")
    report = preflight(project, programs={name: programs[name] for name in required})
    if not all(item["found"] for item in report["programs"].values()):
        raise ValueError("所需程序不存在")
    if prepared is None:
        result = prepare(project, work, authorization_file, programs, resources["grompp"].walltime_seconds,
                         selected_engine="gromacs")
        prepared = PreparedArtifacts.model_validate(result["prepared"])
    else:
        prepared = PreparedArtifacts.model_validate(prepared)
    programs_registry = registry(Path(programs.get("tleap", programs["python"])), None, Path(programs["gromacs"]),
                                 Path(programs["python"]), threads=resources["gromacs"].cpus,
                                 gpu=resources["gromacs"].gpus > 0)
    if "tleap" not in programs:
        programs_registry.pop("tleap")
    worker = Path(__file__).with_name("native_dump.py")
    for kind in ("tpr", "cpt"):
        programs_registry[f"dump-{kind}"] = TrustedProgram(str(Path(programs["python"]).absolute()),
            (str(worker), str(Path(programs["gromacs"]).resolve()), kind), lambda args: args == ())
    backend = LocalBackend(work, work / "jobs.sqlite", programs_registry,
                           ResourceBudget(max_cpus=authorization.max_cpus, max_gpus=authorization.max_gpus,
                                          max_memory_gb=authorization.max_memory_gb,
                                          max_walltime_seconds=authorization.max_elapsed_seconds, max_cost_usd=0),
                           environment_id="demo-local")
    executor = BudgetedExecutor(backend, authorization)
    topology = bind_files(work, (prepared.amber_topology,))[0]
    validator = NativeStageValidator(root=work, amber_topology=topology,
                                    binary_dump_provider=budgeted_dump_provider(executor, resources["dump"]))
    try:
        result = run_pipeline(project=project, executor=executor, prepared=prepared,
                              resources={key: resources[key] for key in ("grompp", "gromacs")},
                              initial_validator=GromacsInitialValidator(work, project, prepared), stage_validator=validator,
                              selected_engine="gromacs", stop_after_first_nvt=stop_after_first_nvt)
        result["prepared"] = prepared.model_dump(exclude_none=True)
        result["production_outputs"] = [item for item in result["jobs"] if item["stage_id"].endswith("/nvt_production")]
        return result
    finally:
        executor.save_usage(work / "budget-usage.json")
