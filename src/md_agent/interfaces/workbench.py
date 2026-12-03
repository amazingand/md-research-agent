"""公开1L2Y案例的GROMACS工作台。"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Literal

from pydantic import Field
from md_agent.preparation import inspect_pdb
from md_agent.research import build_research_draft
from md_agent.schemas.core import ContractModel, Sha256, Text
from md_agent.schemas.job import ResourceRequest
from md_agent.workflow.cli import materialize
from md_agent.workflow.contracts import digest, inside, preflight
from md_agent.workflow.pipeline import PreparedArtifacts, ValidationReceipt, ValidationRequest, bind_files


class Study(ContractModel):
    study_id: Text
    engine: Literal["gromacs"] = "gromacs"
    question: Text
    candidate_sha256: Sha256
    manifest_sha256: Sha256
    research_sha256: Sha256
    selected_settings_sha256: Sha256
    pdb_sha256: Sha256
    target_start: int = Field(ge=1, le=20)
    target_end: int = Field(ge=1, le=20)


def write_json(path: Path, value: dict) -> None:
    materialize(path, (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def plan(project: Path, output: Path, question: str, study_id: str) -> dict:
    check = preflight(project, archived_protocol=True)
    inspection = inspect_pdb(project / "examples/peptide_demo/input/1L2Y.model1.pdb")
    research = build_research_draft(question, study_id, inspection)
    region = research.request.requested_region
    if (research.method_candidate != "classical_md" or not region or not research.target_residues
            or research.request.unresolved_choices or region.start < 1 or region.end > 20
            or region.chain_id not in {None, "A"} or region.model_id not in {None, 1}):
        raise ValueError("首条Demo支持1L2Y model1、A链1–20内明确的肽局部稳定性范围；请先解决需求歧义")
    candidate = json.loads((project / "examples/peptide_demo/protocol/candidate_parameters.json").read_text())
    settings = [item for item in candidate["settings"] if item["path"].startswith("gromacs/")]
    if len(settings) != 10:
        raise ValueError("GROMACS候选必须含最小化及3重复的9个动力学阶段")
    write_json(output / "research.json", research.model_dump(mode="json"))
    write_json(output / "inspection.json", inspection.model_dump(mode="json"))
    write_json(output / "selected-settings.json", {"engine": "gromacs", "settings": settings,
        "source_candidate_sha256": check["candidate_sha256"], "approval": "REQUIRED",
        "preparation": "ff14SB/TIP3P; charged termini; fixed protonation; one Cl-; 12 Angstrom padding",
        "execution_scope": "minimization + 3 replicas * (100ps NVT + 200ps NPT + 200ps production)",
        "cross_engine_comparison": "OUT_OF_SCOPE"})
    study = Study(study_id=study_id, question=question, target_start=region.start, target_end=region.end,
        candidate_sha256=check["candidate_sha256"], manifest_sha256=check["manifest_sha256"],
        pdb_sha256=check["structure_sha256"], research_sha256=digest(output / "research.json"),
        selected_settings_sha256=digest(output / "selected-settings.json"))
    write_json(output / "study.json", study.model_dump(mode="json"))
    text = (f"# {study_id}：GROMACS协议审批摘要\n\n研究问题：{question}\n\n"
        f"对象：1L2Y model1，完整A链1–20；目标A:{region.start}–{region.end}。\n\n"
        "已有ff14SB/TIP3P候选：282 K、1 fs、带电末端、固定质子化、一个Cl-、12Å水盒padding。"
        "AmberTools/ParmEd准备，GROMACS执行。最小化后3重复，每个100ps NVT、200ps NPT、200ps NVT生产，"
        "累计1.5ns。原生参数见selected-settings.json。\n\n"
        f"候选SHA256：{study.candidate_sha256}\n\n"
        "分析：make-whole；准备坐标共同参考；全肽backbone对齐，目标backbone全局/局部对齐；"
        "Cα残基RMSF/contact、质量加权全肽Rg、DSSP、氢键。contact为Cα距离<0.8nm；"
        "氢键H–A<0.25nm、D–H–A>120°，统计块20帧。短窗口只支持观察及不确定性描述。\n\n"
        "待批准：研究范围、科学设置与分析定义、预算和执行时间窗口。"
        "本命令不生成执行授权。\n")
    materialize(output / "protocol.md", text.encode("utf-8"))
    return {"status": "PLANNED", "engine": "gromacs", "study": str(output / "study.json"),
            "protocol": str(output / "protocol.md"), "scientific_stages": 10, "total_dynamics_ns": 1.5}


def load_study(project: Path, directory: Path) -> Study:
    study = Study.model_validate_json((directory / "study.json").read_text(encoding="utf-8"))
    check = preflight(project, archived_protocol=True)
    expected = {"candidate_sha256": check["candidate_sha256"], "manifest_sha256": check["manifest_sha256"],
        "pdb_sha256": check["structure_sha256"], "research_sha256": digest(directory / "research.json"),
        "selected_settings_sha256": digest(directory / "selected-settings.json")}
    research = json.loads((directory / "research.json").read_text(encoding="utf-8"))
    region = research["request"]["requested_region"]
    if (any(getattr(study, key) != value for key, value in expected.items())
            or study.question != research["request"]["original_text"]
            or (study.target_start, study.target_end) != (region["start"], region["end"])):
        raise ValueError("研究/协议来源已改变，需重新生成并审查")
    return study


def status(work: Path) -> dict:
    database = work / "jobs.sqlite"
    if not database.is_file():
        return {"status": "NOT_STARTED", "jobs": [], "observation": "stored_snapshot"}
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute("SELECT id,state,created_at,updated_at,exit_code,reason FROM jobs ORDER BY created_at")]
    result = {"status": "RECORDED", "jobs": rows, "observation": "stored_snapshot",
        "counts": {s: sum(r["state"] == s for r in rows) for s in {r["state"] for r in rows}}}
    if (work / "demo-budget.sqlite").is_file():
        with closing(sqlite3.connect((work / "demo-budget.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
            cpu, gpu = db.execute("SELECT COALESCE(SUM(cpu),0),COALESCE(SUM(gpu),0) FROM stages").fetchone()
            started = datetime.fromisoformat(db.execute("SELECT value FROM meta WHERE key='started'").fetchone()[0])
        result["usage"] = {"cpu_core_seconds": cpu, "gpu_seconds": gpu,
            "elapsed_seconds": (datetime.now(timezone.utc) - started).total_seconds()}
    return result


def checked_receipt(work: Path, request: ValidationRequest, receipt: ValidationReceipt) -> dict:
    if (request.engine != "gromacs" or request.operation != "simulation" or not receipt.accepted
            or receipt.basis != "scientific_review" or receipt.source_kind != "native_engine_artifacts"
            or receipt.request_sha256 != request.content_sha256() or receipt.artifacts != request.artifacts):
        raise ValueError("实际GROMACS回执不一致或未通过")
    actual = bind_files(work, tuple(i.path for i in request.artifacts))
    for bound, expected in zip(actual, sorted(request.artifacts, key=lambda x: x.path), strict=True):
        if bound != expected:
            raise ValueError(f"已验阶段产物发生变化：{expected.path}")
    note = json.loads(receipt.notes)
    report = inside(work, note["report"])
    data = json.loads(report.read_text(encoding="utf-8"))
    if digest(report) != note["sha256"] or not data["accepted"]:
        raise ValueError("科学文件检查记录已改变或未通过")
    matches = [i for i in request.artifacts if i.path.endswith("/md.xtc")]
    if len(matches) != 1:
        raise ValueError("阶段必须绑定唯一实际轨迹")
    trajectory = matches[0]
    parts = Path(trajectory.path).parts
    if len(parts) != 3 or parts[0] != "jobs":
        raise ValueError("轨迹未关联本地任务")
    with closing(sqlite3.connect((work / "jobs.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT state,plan_hash FROM jobs WHERE id=?", (parts[1],)).fetchone()
    if row != ("SUCCEEDED", request.plan_sha256):
        raise ValueError("原生回执与实际成功任务不一致")
    return {"trajectory": trajectory, "report": data}


def analysis_inputs(work: Path, record_path: Path, scope: str, study: Study) -> tuple[list, list, Path, list]:
    data = json.loads(record_path.read_text(encoding="utf-8"))
    trajectories, sources, reports = [], [("execution_record", record_path)], []
    if scope == "diagnostic":
        request = ValidationRequest.model_validate_json(json.dumps(data["request"]))
        receipt = ValidationReceipt.model_validate_json(json.dumps(data["receipt"]))
        checked = checked_receipt(work, request, receipt)
        if request.phase != "nvt_adapt" or request.replica != 1:
            raise ValueError("诊断导入仅接受已有replica1 nvt_adapt记录")
        protocol = work / "short-engineering/gromacs/replica-1-2ps/result.json"
        if digest(protocol) != data["source_result_sha256"]:
            raise ValueError("诊断协议来源摘要不一致")
        if json.loads(protocol.read_text())["status"] != "DIAGNOSTIC_NOT_PRODUCTION":
            raise ValueError("该记录不是已有诊断")
        entries = [(request, receipt, record_path, checked)]
    elif scope == "production":
        if data.get("status") != "pipeline_completed" or data.get("validation_basis") != "scientific_review":
            raise ValueError("生产分析要求完整成功的原生pipeline记录")
        jobs = [j for j in data["jobs"] if j["stage_id"].startswith("gromacs/") and j["stage_id"].endswith("/nvt_production")]
        if len(jobs) != 3:
            raise ValueError("生产记录必须包含3个GROMACS重复")
        entries = []
        for job in jobs:
            requests = [ValidationRequest.model_validate_json(p.read_text()) for p in
                        inside(work, f"pipeline/validation/{job['stage_id']}").glob("request-*.json")]
            request = next((r for r in requests if r.content_sha256() == job["validation_request_sha256"]), None)
            if request is None or request.phase != "nvt_production":
                raise ValueError("缺少匹配生产验证请求")
            paths = [inside(work, p) for p in data["validation_receipts"] if p.startswith(f"pipeline/validation/{job['stage_id']}/")]
            receipts = [(p, ValidationReceipt.model_validate_json(p.read_text())) for p in paths]
            matched = [(p, r) for p, r in receipts if r.request_sha256 == request.content_sha256()]
            if len(matched) != 1:
                raise ValueError("缺少唯一生产验证回执")
            checked = checked_receipt(work, request, matched[0][1])
            if checked["trajectory"].path != job["outputs"]["md.xtc"]:
                raise ValueError("生产轨迹不属于该验证阶段")
            entries.append((request, matched[0][1], matched[0][0], checked))
        if {request.replica for request, _, _, _ in entries} != {1, 2, 3}:
            raise ValueError("生产重复编号必须唯一且为1/2/3")
        protocol = work / "pipeline/binding.json"
    else:
        raise ValueError("必须明确diagnostic或production范围")
    for request, _, path, checked in entries:
        if (request.candidate_sha256, request.manifest_sha256) != (study.candidate_sha256, study.manifest_sha256):
            raise ValueError("轨迹协议与研究候选不同")
        trajectories.append((f"gromacs_{scope}_{request.replica}", inside(work, checked["trajectory"].path)))
        sources.append(("validation_receipt", path))
        reports.append(checked["report"])
    return trajectories, sources, protocol, reports


def prepared_reference(work: Path, prepared: PreparedArtifacts, output: Path, topology) -> Path:
    import mdtraj as md
    import numpy as np
    from parmed.amber import Rst7
    path = inside(work, prepared.amber_coordinates)
    restart = Rst7.open(str(path))
    xyz = np.asarray(restart.coordinates).reshape(1, topology.n_atoms, 3) / 10
    box = np.asarray(restart.box, dtype=float)
    if not np.isfinite(xyz).all() or box.shape != (6,) or not np.isfinite(box).all() or np.any(box[:3] <= 0):
        raise ValueError("准备参考坐标或周期盒无效")
    reference = md.Trajectory(xyz, topology, time=[0.], unitcell_lengths=box[:3].reshape(1, 3) / 10,
                             unitcell_angles=box[3:].reshape(1, 3))
    destination = output / "prepared-reference.nc"
    reference.save_netcdf(str(destination), force_overwrite=False)
    reread = md.load(str(destination), top=topology)
    if reread.xyz.shape != xyz.shape or not np.isfinite(reread.xyz).all():
        raise ValueError("参考NetCDF读回失败")
    write_json(output / "reference-provenance.json", {
        "kind": "prepared_coordinate_conversion_not_simulation", "source": str(path),
        "source_sha256": digest(path), "output_sha256": digest(destination), "frames": 1,
        "input_length_unit": "angstrom", "analysis_length_unit": "nm",
        "max_roundtrip_difference_nm": float(np.max(np.abs(reread.xyz - xyz)))})
    return destination


def check_prepared_origin(work: Path, prepared: PreparedArtifacts) -> None:
    """参考与拓扑必须来自同一次成功转换的已绑定输入。"""
    conversion = Path(prepared.conversion_evidence)
    if len(conversion.parts) != 3 or conversion.parts[0] != "jobs":
        raise ValueError("准备证据必须来自实际转换任务")
    with closing(sqlite3.connect((work / "jobs.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT state,plan_json FROM jobs WHERE id=?", (conversion.parts[1],)).fetchone()
    if row is None or row[0] != "SUCCEEDED":
        raise ValueError("准备转换任务未成功")
    source_plan = json.loads(row[1])
    for field, name in (("amber_topology", "system.prmtop"), ("amber_coordinates", "system.inpcrd")):
        inputs = [item for item in source_plan["inputs"] if item["destination"] == name]
        if len(inputs) != 1 or inputs[0]["sha256"] != digest(inside(work, getattr(prepared, field))):
            raise ValueError("准备拓扑/参考未对应原转换输入")
    for field in ("gromacs_topology", "gromacs_coordinates"):
        if Path(getattr(prepared, field)).parent != conversion.parent:
            raise ValueError("GROMACS准备文件来自不同转换任务")
    evidence = json.loads(inside(work, prepared.conversion_evidence).read_text())
    if evidence.get("mapping_check") != "passed":
        raise ValueError("准备映射检查未通过")


def residue_mapping(inspection, topology, study: Study, topology_sha256: str) -> dict:
    """固定案例的PDB编号与分析拓扑顺序对应，供图表标签解释。"""
    observed = [r for r in topology.residues if r.is_protein]
    original = list(inspection.residues)
    if len(observed) != 20 or len(original) != 20:
        raise ValueError("固定案例残基映射要求完整20残基")
    rows = []
    for index, (pdb, residue) in enumerate(zip(original, observed, strict=True)):
        address = pdb.address
        if (pdb.name != residue.name or residue.index != index or address.model_id != 1
                or address.chain_id != "A" or address.residue_number != index + 1 or address.insertion_code):
            raise ValueError("PDB与分析拓扑的残基身份/顺序不一致")
        rows.append({"pdb_model": 1, "pdb_chain": "A", "pdb_residue_number": address.residue_number,
                     "residue_name": residue.name, "topology_index": residue.index,
                     "topology_resSeq": residue.resSeq, "topology_chain_index": residue.chain.index,
                     "target": study.target_start <= address.residue_number <= study.target_end})
    return {"input_pdb_sha256": inspection.source_sha256, "topology_sha256": topology_sha256, "rows": rows}


def analyze(project: Path, study_dir: Path, work: Path, record: Path, prepared: PreparedArtifacts,
            output: Path, scope: str, figures: bool = True) -> dict:
    import mdtraj as md
    from .analyze import run as analyze_trajectory
    study = load_study(project, study_dir)
    trajectories, sources, protocol, reports = analysis_inputs(work, record, scope, study)
    check_prepared_origin(work, prepared)
    if scope == "production":
        binding = json.loads(protocol.read_text(encoding="utf-8"))
        if binding.get("selected_engine") != "gromacs":
            raise ValueError("生产记录未绑定单GROMACS工作流")
        originals = {(item["path"], item["sha256"]) for item in binding["prepared"]}
        for name, relative in prepared.model_dump(exclude_none=True).items():
            if name != "parameter_energy_evidence" and (relative, digest(inside(work, relative))) not in originals:
                raise ValueError("分析准备文件与实际执行绑定不同")
    topology_path = inside(work, prepared.amber_topology)
    topology_hash = digest(topology_path)
    topology = md.load_topology(str(topology_path))
    mapping = residue_mapping(inspect_pdb(project / "examples/peptide_demo/input/1L2Y.model1.pdb"),
                              topology, study, topology_hash)
    for report in reports:
        topologies = [x for x in report.get("supplementary", []) if x.get("path", "").endswith(".prmtop")]
        if len(topologies) != 1 or topologies[0]["sha256"] != topology_hash:
            raise ValueError("分析拓扑未对应执行文件检查时的拓扑")
    if output.exists():
        raise ValueError("报告输出目录已存在，请使用新目录")
    output.mkdir(parents=True)
    reference = prepared_reference(work, prepared, output, topology)
    write_json(output / "residue-map.json", mapping)
    sources.extend([("research_request", study_dir / "research.json"),
        ("atom_mapping", inside(work, prepared.conversion_evidence)),
        ("atom_mapping", output / "residue-map.json"),
        ("analysis_input", output / "reference-provenance.json"),
        ("analysis_input", inside(work, prepared.amber_coordinates))])
    whole = "protein and backbone"
    target = f"protein and backbone and resid {study.target_start - 1} to {study.target_end - 1}"
    views = [("global_backbone", whole, whole), ("target_global_fit", target, whole),
        ("target_local_fit", target, target), ("residue_ca", "protein and name CA", whole),
        ("whole_peptide", "protein", whole)]
    archives = []
    for name, selection, alignment in views:
        args = argparse.Namespace(trajectory=trajectories, topology=topology_path, reference=reference,
            output=output, selection=selection, alignment_selection=alignment, feature_selection="protein",
            report_id=name, title=f"GROMACS {scope}: {name}", question=study.question, source_kind="real_md",
            trajectory_scope=scope, engine="gromacs", protocol=protocol, pbc="make_whole", contact_cutoff_nm=0.8,
            hbond_distance_nm=0.25, hbond_angle_deg=120., block_size_frames=20, no_figures=not figures,
            additional_source=sources,
            independence_rationale="Separate SD seeds; independence remains an assumption" if len(trajectories) > 1 else None)
        archives.append(analyze_trajectory(args))
    result = {"status": "ANALYSIS_COMPLETED", "trajectory_scope": scope, "engine": "gromacs",
        "execution_records_checked": True, "scientific_conclusion": "NOT_ESTABLISHED", "archives": archives,
        "study_sha256": digest(study_dir / "study.json"), "execution_record_sha256": digest(record)}
    write_json(output / "workbench-result.json", result)
    links = "\n".join(f"- [{name}]({name}/report.md)" for name, _, _ in views)
    mapping_table = ["| PDB残基 | 名称 | 拓扑index | 拓扑resSeq | 目标 |", "|---|---|---:|---:|---|"]
    mapping_table.extend(f"| A:{r['pdb_residue_number']} | {r['residue_name']} | {r['topology_index']} | "
                         f"{r['topology_resSeq']} | {'是' if r['target'] else ''} |" for r in mapping["rows"])
    materialize(output / "README.md", (f"# GROMACS工作台报告\n\n{study.question}\n\n数据范围：{scope}。"
        "实际轨迹与回执已核对；采样结论见报告统计。\n\n" + links
        + "\n\n## 残基编号映射\n\nDSSP使用拓扑标签；目标选择通过下表对应PDB编号。"
        "完整映射及来源摘要见residue-map.json。\n\n" + "\n".join(mapping_table) + "\n").encode("utf-8"))
    write_json(output / "manifest.json", {"trajectory_scope": scope, "files": [
        {"path": p.relative_to(output).as_posix(), "sha256": digest(p), "size_bytes": p.stat().st_size}
        for p in sorted(output.rglob("*")) if p.is_file()]})
    return result


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "serve":
        from .workbench_web import main as web_main
        return web_main(arguments[1:])
    if arguments and arguments[0] == "remote":
        from .remote_workbench import main as remote_main
        return remote_main(arguments[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("remote", help="SSH工作台：只读检测、显式传输与持久运行")
    sub.add_parser("serve", help="启动本机Demo网页，不提交模拟")
    p = sub.add_parser("plan")
    for name in ("project", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    for name in ("question", "study-id"):
        p.add_argument(f"--{name}", required=True)
    sub.add_parser("status").add_argument("--work-dir", type=Path, required=True)
    for command in ("run", "analyze"):
        p = sub.add_parser(command)
        for name in ("project", "study-dir", "work-dir"):
            p.add_argument(f"--{name}", type=Path, required=True)
        p.add_argument("--prepared-json", type=Path, required=command == "analyze")
        if command == "run":
            p.add_argument("--authorization", type=Path, required=True)
            p.add_argument("--programs-json", type=Path, required=True)
            p.add_argument("--walltime-seconds", type=int, default=1200)
            p.add_argument("--cpus", type=int, choices=range(1, 5), default=1)
            p.add_argument("--memory-gb", type=float, default=4.0)
            p.add_argument("--gpu-device", help="显式GPU UUID；省略则使用CPU执行")
            p.add_argument("--stop-after-first-nvt", action="store_true", help="原协议首重复NVT后暂停，保留账本供恢复")
            p.add_argument("--output", type=Path, help="成功后自动生成生产报告；默认study-dir/production-report")
        else:
            p.add_argument("--record", type=Path, required=True)
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--scope", choices=("diagnostic", "production"), required=True)
            p.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(arguments)
    try:
        result = execute(args)
    except (ValueError, OSError, RuntimeError, KeyError, ImportError, sqlite3.Error) as error:
        result = {"status": "FAILED", "command": args.command, "error": str(error)}
        print(json.dumps(result, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def execute(args) -> dict:
    if args.command == "plan":
        return plan(args.project.resolve(), args.output.resolve(), args.question, args.study_id)
    if args.command == "status":
        return status(args.work_dir.resolve())
    study = load_study(args.project.resolve(), args.study_dir.resolve())
    prepared = (PreparedArtifacts.model_validate_json(args.prepared_json.read_text(encoding="utf-8-sig"))
                if args.prepared_json else None)
    if args.command == "analyze":
        return analyze(args.project.resolve(), args.study_dir.resolve(), args.work_dir.resolve(),
            args.record.resolve(), prepared, args.output.resolve(), args.scope, not args.no_figures)
    from md_agent.workflow.single_engine import run_gromacs_demo
    output = args.output.resolve() if args.output else args.study_dir.resolve() / "production-report"
    record = args.study_dir / "execution-result.json"
    if output.exists():
        analysis_inputs(args.work_dir.resolve(), record.resolve(), "production", study)
        result = json.loads((output / "workbench-result.json").read_text(encoding="utf-8"))
        if (result["execution_record_sha256"] != digest(record)
                or result["study_sha256"] != digest(args.study_dir / "study.json")
                or result["trajectory_scope"] != "production"):
            raise ValueError("已有报告不属于当前研究/执行记录")
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        for item in manifest["files"]:
            path = inside(output, item["path"])
            if digest(path) != item["sha256"] or path.stat().st_size != item["size_bytes"]:
                raise ValueError("已有报告文件已改变")
        return {"status": "WORKBENCH_COMPLETED", "reused_report": True, "report": str(output)}
    cpus = getattr(args, "cpus", 1)
    memory_gb = getattr(args, "memory_gb", 4.0)
    gpu_device = getattr(args, "gpu_device", None)
    if type(cpus) is not int or not 1 <= cpus <= 4:
        raise ValueError("本工作台支持1至4个CPU线程，仍须满足执行授权")
    if isinstance(memory_gb, bool) or not isinstance(memory_gb, (float, int)) or not math.isfinite(memory_gb) or memory_gb <= 0:
        raise ValueError("内存请求必须是有限正数GiB")
    if gpu_device is not None and (not isinstance(gpu_device, str) or not re.fullmatch(
            r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu_device)):
        raise ValueError("GPU设备必须是完整的GPU UUID")
    resources = {name: ResourceRequest(cpus=cpus if name == "gromacs" else 1,
        gpus=int(gpu_device is not None) if name == "gromacs" else 0, memory_gb=float(memory_gb),
        walltime_seconds=args.walltime_seconds if name == "gromacs" else 120, estimated_cost_usd=0)
        for name in ("gromacs", "grompp", "dump")}
    previous_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        if gpu_device is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_device
        result = run_gromacs_demo(project=args.project.resolve(), work=args.work_dir.resolve(),
            authorization_file=args.authorization.resolve(),
            programs=json.loads(args.programs_json.read_text(encoding="utf-8-sig")), resources=resources, prepared=prepared,
            stop_after_first_nvt=getattr(args, "stop_after_first_nvt", False))
    finally:
        if gpu_device is not None:
            if previous_gpu is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous_gpu
    if result.get("status") == "pipeline_checkpoint" and result.get("validation_basis") == "scientific_review":
        checkpoint = args.study_dir / "checkpoint-execution-result.json"
        write_json(checkpoint, result)
        return {"status": "WORKBENCH_CHECKPOINT", "engine": "gromacs", "execution_record": str(checkpoint),
                "production_analysis": "NOT_RUN"}
    if result.get("status") != "pipeline_completed" or result.get("validation_basis") != "scientific_review":
        raise ValueError("执行阶段未完成原生验证，不生成生产报告")
    write_json(record, result)
    analysis = analyze(args.project.resolve(), args.study_dir.resolve(), args.work_dir.resolve(), record.resolve(),
        PreparedArtifacts.model_validate(result["prepared"]), output, "production")
    return {"status": "WORKBENCH_COMPLETED", "engine": "gromacs", "execution_record": str(record),
            "report": str(output), "analysis": analysis}


if __name__ == "__main__":
    raise SystemExit(main())
