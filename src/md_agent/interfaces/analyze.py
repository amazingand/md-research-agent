"""将已有轨迹串联到确定性分析与归档；不执行模拟或签发科学结论。"""

import argparse
import hashlib
import json
from pathlib import Path

from md_agent.analysis import analyze_coordinates, compare_replicas, load_trajectory, trajectory_features
from md_agent.reporting import ReportContext, SourceArtifact, write_report


def source(path: Path, role: str, description: str) -> SourceArtifact:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return SourceArtifact(path=str(path.resolve()), sha256=digest, role=role, description=description)


def topology_identity(topology) -> tuple:
    """核对有序原子化学身份和无向键，拒绝内嵌拓扑静默覆盖声明拓扑。"""
    atoms = tuple((atom.name, atom.element.symbol if atom.element else None,
                   atom.residue.name, atom.residue.index, atom.residue.resSeq,
                   atom.residue.chain.index) for atom in topology.atoms)
    bonds = tuple(sorted(tuple(sorted((bond[0].index, bond[1].index))) for bond in topology.bonds))
    return atoms, bonds


def check_embedded_topology(path: Path, identity: tuple) -> None:
    """先独立读取自含拓扑文件；MDTraj 的 top 参数可能覆盖内嵌信息。"""
    import mdtraj as md
    name = path.name.lower()
    if name.endswith((".pdb", ".pdb.gz", ".h5")):
        if topology_identity(md.load_topology(str(path))) != identity:
            raise ValueError("文件内嵌拓扑与声明拓扑的原子身份或键不一致")
    elif path.suffix.lower() not in {".xtc", ".trr", ".nc", ".netcdf", ".dcd"}:
        raise ValueError("当前入口仅验收 XTC/TRR/NetCDF/DCD/PDB/H5；其他格式拓扑行为未验证")


def run(args: argparse.Namespace) -> dict:
    """选择语法由 MDTraj 解析；相同拓扑和共同参考用于所有重复轨迹。"""
    names = [item[0] for item in args.trajectory]
    if len(set(names)) != len(names):
        raise ValueError("replica 标识必须唯一")
    trajectories = [Path(item[1]).resolve(strict=True) for item in args.trajectory]
    if len(set(trajectories)) != len(trajectories):
        raise ValueError("同一轨迹不能重复声明为多个 replica")
    if args.source_kind == "real_md" and (args.engine is None or args.protocol is None):
        raise ValueError("real_md 必须声明引擎并提供实际协议文件")
    import mdtraj as md
    top = md.load_topology(str(args.topology))
    identity = topology_identity(top)
    check_embedded_topology(args.reference, identity)
    reference, reference_provenance = load_trajectory(args.reference, args.topology, pbc_treatment=args.pbc)
    if topology_identity(reference.topology) != identity:
        raise ValueError("参考内嵌拓扑与声明拓扑的原子身份或键不一致")
    selected = top.select(args.selection).tolist()
    alignment = top.select(args.alignment_selection).tolist()
    features = top.select(args.feature_selection).tolist()
    if not selected or not alignment or not features:
        raise ValueError("目标、拟合和结构特征选择均不得为空")
    if any(atom.element is None for atom in top.atoms):
        raise ValueError("拓扑元素不完整，不能推断质量")
    masses = [atom.element.mass for atom in top.atoms]
    sources = [source(args.topology, "topology", "所有 replica 共用的原子拓扑"),
               source(args.reference, "analysis_input", "共同参考文件，显式使用第 0 帧")]
    protocol = source(args.protocol, "protocol", "调用方提供的模拟协议") if args.protocol else None
    if protocol:
        sources.append(protocol)
    for role, path in getattr(args, "additional_source", ()) or ():
        sources.append(source(Path(path), role, f"工作台附加来源：{role}；文件摘要核验，语义由上游审查"))
    analyses = {}
    for name, path in zip(names, trajectories, strict=True):
        check_embedded_topology(path, identity)
        trajectory, provenance = load_trajectory(path, args.topology, pbc_treatment=args.pbc)
        if topology_identity(trajectory.topology) != identity:
            raise ValueError("轨迹内嵌拓扑与声明拓扑的原子身份或键不一致")
        result = analyze_coordinates(
            trajectory.xyz, trajectory.time, atom_indices=selected, alignment_indices=alignment,
            masses_dalton=masses, contact_cutoff_nm=args.contact_cutoff_nm,
            block_size_frames=args.block_size_frames, pbc_treatment=provenance["pbc_treatment"],
            reference_nm=reference.xyz[0],
        )
        feature_result = trajectory_features(
            trajectory.atom_slice(features), hydrogen_distance_cutoff_nm=args.hbond_distance_nm,
            hydrogen_angle_cutoff_deg=args.hbond_angle_deg, periodic=args.pbc == "make_whole",
        )
        result.update(feature_result)
        result["provenance"] = provenance
        result["reference"] = {**reference_provenance, "frame_index": 0}
        result["selections"] = {"target": args.selection, "alignment": args.alignment_selection,
                                "features": args.feature_selection, "feature_atom_indices": features,
                                "hbond_triplet_index_space": "feature_atom_indices 的局部索引"}
        analyses[name] = result
        sources.append(source(path, "trajectory", f"{args.source_kind}: replica {name}，身份由调用方声明"))
    hashes = [item.sha256 for item in sources if item.role == "trajectory"]
    if len(set(hashes)) != len(hashes):
        raise ValueError("相同字节的轨迹不能作为多个重复轨迹比较")
    if len(analyses) > 1:
        comparison = {metric: compare_replicas({name: data[metric] for name, data in analyses.items()},
                                               independence_rationale=args.independence_rationale)
                      for metric in ("rmsd_nm", "rg_nm")}
        for result in analyses.values():
            result["replica_comparison"] = comparison
    context = ReportContext(
        report_id=args.report_id, title=args.title, research_question=args.question,
        source_kind=args.source_kind, protocol_sha256=protocol.sha256 if protocol else None,
        engines=(args.engine,) if args.engine else (),
        trajectory_scope=getattr(args, "trajectory_scope", "unspecified"),
        limitations=("CLI 核验来源文件和数值，不验证 MD 执行历史或独立采样假设。",
                     "共同参考为指定文件第 0 帧；原子身份依赖调用方提供的同一拓扑。"),
    )
    return write_report(args.output, context, analyses, sources, render_figures=not args.no_figures)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", nargs=2, metavar=("ID", "PATH"), action="append", required=True)
    for name in ("topology", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("selection", "alignment-selection", "feature-selection", "report-id", "title", "question"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--source-kind", choices=("synthetic_fixture", "real_md"), required=True)
    parser.add_argument("--engine", choices=("amber", "gromacs"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--trajectory-scope", choices=("unspecified", "diagnostic", "production"), default="unspecified")
    parser.add_argument("--additional-source", nargs=2, metavar=("ROLE", "PATH"), action="append", default=[],
                        help="附加来源角色及本地文件；例如 execution_record、validation_receipt、research_request、atom_mapping")
    parser.add_argument("--pbc", choices=("nonperiodic", "make_whole"), required=True)
    parser.add_argument("--contact-cutoff-nm", type=float, required=True)
    parser.add_argument("--hbond-distance-nm", type=float, required=True)
    parser.add_argument("--hbond-angle-deg", type=float, required=True)
    parser.add_argument("--block-size-frames", type=int, required=True)
    parser.add_argument("--independence-rationale", default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    try:
        manifest = run(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(json.dumps({"status": "FAILED", "error": str(error), "scientific_validation": "NOT_RUN"}, ensure_ascii=False))
        return 1
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
