"""可选 MDTraj 文件与结构特征接口；核心分析导入时不要求安装 MDTraj。"""

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np


def _mdtraj():
    try:
        import mdtraj
    except ImportError as error:
        raise RuntimeError("此功能需要 MDTraj；当前环境未安装，不返回假结果") from error
    return mdtraj


def _digest(path: str | Path) -> dict:
    source = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(source), "sha256": digest.hexdigest(), "size_bytes": source.stat().st_size}


def _make_whole(trajectory):
    if trajectory.unitcell_vectors is None or trajectory.topology.n_bonds == 0:
        raise ValueError("make_whole 需要周期盒和拓扑键")
    if not np.all(np.isfinite(trajectory.unitcell_vectors)) or np.any(trajectory.unitcell_volumes <= 0):
        raise ValueError("周期盒包含非有限值或非正体积")
    return trajectory.make_molecules_whole(inplace=False)


def load_trajectory(path: str | Path, topology: str | Path, *,
                    pbc_treatment: Literal["nonperiodic", "make_whole"]) -> tuple[object, dict]:
    """读取真实文件及 SHA256；make_whole 使用拓扑键连接，不能修复错误拓扑。"""
    if pbc_treatment not in ("nonperiodic", "make_whole"):
        raise ValueError("pbc_treatment 必须为 nonperiodic 或 make_whole")
    md = _mdtraj()
    provenance = {"trajectory": _digest(path), "topology": _digest(topology), "mdtraj_version": md.__version__}
    trajectory = md.load(str(path), top=str(topology))
    if not np.all(np.isfinite(trajectory.xyz)) or not trajectory.n_frames or not trajectory.n_atoms:
        raise ValueError("轨迹为空或包含非有限坐标")
    has_cell = trajectory.unitcell_vectors is not None
    if pbc_treatment == "make_whole":
        trajectory = _make_whole(trajectory)
    elif has_cell:
        raise ValueError("轨迹带周期盒，不能按 nonperiodic 静默忽略")
    provenance.update(pbc_treatment="made_whole" if has_cell else "nonperiodic",
                      n_frames=trajectory.n_frames, n_atoms=trajectory.n_atoms,
                      units={"length": "nm", "time": "ps"})
    return trajectory, provenance


def trajectory_features(trajectory, *, hydrogen_distance_cutoff_nm: float,
                        hydrogen_angle_cutoff_deg: float, periodic: bool) -> dict:
    """DSSP 与逐帧 Baker–Hubbard 氢键；缺少必要信息时明确 unavailable。"""
    md = _mdtraj()
    if not isinstance(periodic, bool):
        raise ValueError("periodic 必须为 bool")
    if (isinstance(hydrogen_distance_cutoff_nm, bool) or not np.isfinite(hydrogen_distance_cutoff_nm)
            or hydrogen_distance_cutoff_nm <= 0):
        raise ValueError("氢键距离阈值必须为有限正数 nm")
    if (isinstance(hydrogen_angle_cutoff_deg, bool) or not np.isfinite(hydrogen_angle_cutoff_deg)
            or not 0 < hydrogen_angle_cutoff_deg < 180):
        raise ValueError("氢键角阈值必须在 0 与 180 度之间")
    if periodic and trajectory.unitcell_vectors is None:
        raise ValueError("周期氢键计算需要周期盒")
    if not trajectory.n_frames or not np.all(np.isfinite(trajectory.xyz)):
        raise ValueError("轨迹为空或包含非有限坐标")
    # DSSP 本身不使用 minimum-image；周期坐标必须先使每个键连接分子完整。
    # 使用副本，原始周期轨迹仍用于下面的 periodic 氢键几何。
    dssp_trajectory = _make_whole(trajectory) if periodic else trajectory
    assignments = md.compute_dssp(dssp_trajectory, simplified=True)
    valid = assignments != "NA"
    dssp = {"status": "available" if np.any(valid) else "unavailable", "assignments": assignments.tolist(),
            "residue_labels": [f"chain_index={r.chain.index}:{r.name}{r.resSeq}" for r in trajectory.topology.residues],
            "scheme": "DSSP_simplified_H_E_C", "unassigned_code": "NA",
            "pbc_treatment": "made_whole" if periodic else "caller_nonperiodic_coordinates",
            "limitations": "逐键连接分子 make-whole 不决定多个独立分子的相对周期像。",
            "valid_assignment_fraction": float(np.mean(valid)),
            "implementation": f"mdtraj {md.__version__} internal DSSP; not external mkdssp"}
    hydrogens = [a for a in trajectory.topology.atoms if a.element is not None and a.element.symbol == "H"]
    hbonds = {"status": "unavailable", "reason": "需要显式氢原子和拓扑键，不将缺氢解释为零氢键"}
    if hydrogens and trajectory.topology.n_bonds:
        frames = [md.baker_hubbard(frame, freq=0.0, exclude_water=True, periodic=periodic,
                                  distance_cutoff=hydrogen_distance_cutoff_nm,
                                  angle_cutoff=hydrogen_angle_cutoff_deg).tolist() for frame in trajectory]
        hbonds = {"status": "available", "per_frame_atom_triplets": frames,
                  "count_per_frame": [len(frame) for frame in frames], "triplet_order": "donor,hydrogen,acceptor",
                  "distance_cutoff_nm": hydrogen_distance_cutoff_nm, "angle_cutoff_deg": hydrogen_angle_cutoff_deg,
                  "periodic": periodic, "exclude_water": True, "method": "Baker-Hubbard",
                  "limitations": "NH/OH donors、N/O acceptors；不同氢按独立 triplet 计数。"}
    return {"dssp": dssp, "hydrogen_bonds": hbonds, "mdtraj_version": md.__version__,
            "convergence": "not_established"}
