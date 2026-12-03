"""固定公开输入的预检，以及获批后的准备/转换入口。"""
import argparse
import json
from pathlib import Path
import sys
from shutil import which

from md_agent.compute import LocalBackend
from md_agent.schemas.job import ResourceBudget, ResourceRequest
from .contracts import DemoAuthorization, digest, preflight
from .execution import BudgetedExecutor
from .stages import plan_stage, registry, render_tleap


def materialize(path: Path, content: bytes) -> None:
    """可恢复相同输入，但不覆盖不同内容。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"已有输入不同，拒绝覆盖：{path}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def _materialize_preflight(path: Path, report: dict) -> None:
    """忽略JSON对象键序恢复预检，保留已有证据的原始字节。"""
    content = json.dumps(report, indent=2, sort_keys=True).encode("utf-8")
    if path.exists():
        existing = json.loads(path.read_bytes())
        if json.dumps(existing, indent=2, sort_keys=True).encode("utf-8") != content:
            raise ValueError(f"已有预检不同，拒绝覆盖：{path}")
        return
    materialize(path, content)


def prepare(project: Path, work: Path, authorization_file: Path, programs: dict[str, str], walltime: int,
            *, selected_engine: str = "both") -> dict:
    if selected_engine not in {"both", "gromacs"}:
        raise ValueError("准备入口仅支持both或gromacs")
    required = {"tleap", "gromacs", "python"} | ({"amber"} if selected_engine == "both" else set())
    if not required.issubset(programs):
        raise ValueError("缺少所选准备程序路径")
    programs = {key: programs[key] for key in sorted(required)}
    report = preflight(project, programs=programs)
    authorization = DemoAuthorization.model_validate_json(authorization_file.read_text(encoding="utf-8"))
    protocol = project / "examples/peptide_demo/protocol"
    authorization.validate_current(protocol / "manifest.json", protocol / "candidate_parameters.json")
    if not all(item["found"] for item in report["programs"].values()):
        raise ValueError("已配置程序不存在，不能开始准备")
    work = work.resolve()
    # 预算账本必须位于一个独立工作目录；不允许混入项目源码/协议。
    if work == project.resolve() or project.resolve().is_relative_to(work):
        raise ValueError("工作目录不能覆盖项目根或其上级")
    if work.is_relative_to(protocol.resolve()) or work.is_relative_to((project / "src").resolve()):
        raise ValueError("工作目录不能位于源码或协议内")
    programs_registry = registry(Path(programs["tleap"]), Path(programs["amber"]) if "amber" in programs else None,
                                 Path(programs["gromacs"]), Path(programs["python"]), threads=1, gpu=False)
    backend = LocalBackend(work, work / "jobs.sqlite", programs_registry,
                           ResourceBudget(max_cpus=authorization.max_cpus, max_gpus=authorization.max_gpus,
                                          max_memory_gb=authorization.max_memory_gb,
                                          max_walltime_seconds=authorization.max_elapsed_seconds, max_cost_usd=0),
                           environment_id="demo-local")
    executor = BudgetedExecutor(backend, authorization)
    resources = ResourceRequest(cpus=1, gpus=0, memory_gb=min(2.0, authorization.max_memory_gb),
                                walltime_seconds=walltime, estimated_cost_usd=0)
    materialize(work / "inputs/input.pdb", (project / "examples/peptide_demo/input/1L2Y.model1.pdb").read_bytes())
    materialize(work / "inputs/prepare.in", render_tleap().encode("ascii"))
    materialize(work / "authorizations" / f"{digest(authorization_file)}.json",
                authorization.model_dump_json(indent=2).encode("utf-8"))
    # Keep the initial authorization separate from renewals.
    if not (work / "authorization.json").exists():
        materialize(work / "authorization.json", authorization.model_dump_json(indent=2).encode("utf-8"))
    _materialize_preflight(work / "preflight.json", report)
    preparation = plan_stage(work, "tleap", authorization.candidate_sha256,
                             {"input.pdb": "inputs/input.pdb", "prepare.in": "inputs/prepare.in"},
                             ("system.prmtop", "system.inpcrd", "system.pdb"), resources)
    try:
        prepared, _ = executor.run("preparation", preparation)
        prepared_dir = f"jobs/{prepared.job_id}"
        conversion = plan_stage(work, "convert", authorization.candidate_sha256,
                                {**{name: f"{prepared_dir}/{name}" for name in ("system.prmtop", "system.inpcrd")},
                                 "input.pdb": "inputs/input.pdb"},
                                ("system.top", "system.gro", "conversion.json"), resources)
        converted, _ = executor.run("conversion", conversion)
        check = json.loads((work / "jobs" / converted.job_id / "conversion.json").read_text(encoding="utf-8"))
        result = {"status": "preparation_conversion_completed", "preparation_job": prepared.job_id,
                  "conversion_job": converted.job_id, "conversion_checks": check,
                  "candidate_sha256": authorization.candidate_sha256,
                  "manifest_sha256": authorization.manifest_sha256,
                  "prepared": {"amber_topology": f"{prepared_dir}/system.prmtop",
                               "amber_coordinates": f"{prepared_dir}/system.inpcrd",
                               "gromacs_topology": f"jobs/{converted.job_id}/system.top",
                               "gromacs_coordinates": f"jobs/{converted.job_id}/system.gro",
                               "conversion_evidence": f"jobs/{converted.job_id}/conversion.json"},
                  "production_gate": ("BLOCKED_PARAMETER_ENERGY_VALIDATION_NOT_INTEGRATED" if selected_engine == "both"
                                      else "READY_FOR_SELECTED_SYSTEM_VALIDATION"),
                  "scientific_validation": "NOT_RUN"}
        materialize(work / "preparation-result.json", json.dumps(result, indent=2).encode("utf-8"))
        approval_hash = digest(authorization_file)
        materialize(work / "preparation-authorizations" / f"{approval_hash}.json",
                    json.dumps({"authorization_sha256": approval_hash,
                                "preparation_result_sha256": digest(work / "preparation-result.json")},
                               indent=2).encode("utf-8"))
        return result
    finally:
        executor.save_usage(work / "budget-usage.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="固定1L2Y Demo；预检无需批准，准备必须读取本地批准文件")
    parser.add_argument("command", choices=("preflight", "prepare"))
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--tleap", default=which("tleap") or "tleap")
    parser.add_argument("--amber", default=which("sander") or "sander")
    parser.add_argument("--gromacs", default=which("gmx") or "gmx")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--walltime-seconds", type=int, default=120)
    args = parser.parse_args(argv)
    programs = {key: getattr(args, key) for key in ("tleap", "amber", "gromacs", "python")}
    try:
        if args.command == "preflight":
            result = preflight(args.project, programs=programs)
        else:
            if args.authorization is None or args.work_dir is None:
                parser.error("prepare要求--authorization和--work-dir；本入口不生成批准")
            result = prepare(args.project.resolve(), args.work_dir, args.authorization, programs, args.walltime_seconds)
    except (ValueError, OSError, RuntimeError) as error:
        print(json.dumps({"status": "FAILED", "error": str(error), "scientific_validation": "NOT_RUN"}, ensure_ascii=False))
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0
