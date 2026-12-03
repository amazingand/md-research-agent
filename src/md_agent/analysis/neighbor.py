"""同 TPR、同逐帧状态的 TRR 力差描述；不设置科学验收阈值。"""
from hashlib import sha256
import math
from pathlib import Path
import sys
import numpy as np


def _identity(path: str | Path) -> dict:
    source = Path(path).resolve(strict=True)
    size = source.stat().st_size
    if not source.is_file() or size == 0:
        raise ValueError("输入必须是非空实际文件")
    hashed = sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hashed.update(chunk)
    return {"path": str(source), "sha256": hashed.hexdigest(), "size_bytes": size}


def _frame(reader, size: int, index: int, atoms: int):
    # MDAnalysis 2.9.0将部分整数读取错误解释成EOF；用字节位置拒绝残缺尾部。
    start = reader._bytes_tell()
    if start >= size:
        raise ValueError(f"第 {index} 帧缺失")
    try:
        frame = reader.read()
    except (StopIteration, EOFError, OSError) as error:
        raise ValueError(f"第 {index} 帧损坏或被截断") from error
    if not start < reader._bytes_tell() <= size:
        raise ValueError("TRR 帧字节边界不合法")
    if not frame.hasx or not frame.hasf:
        raise ValueError(f"第 {index} 帧缺少坐标或力")
    arrays = {"coordinates_nm": frame.x, "forces_kJ_mol_nm": frame.f, "box_nm": frame.box}
    if frame.hasv:
        arrays["velocities_nm_ps"] = frame.v
    for name, value in arrays.items():
        expected = (3, 3) if name == "box_nm" else (atoms, 3)
        if np.shape(value) != expected or not np.isfinite(value).all():
            raise ValueError(f"第 {index} 帧 {name} 维数或有限性不合法")
    with np.errstate(over="ignore", invalid="ignore"):
        volume = float(np.linalg.det(np.asarray(frame.box, dtype=np.float64)))
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError(f"第 {index} 帧周期盒体积不合法")
    if not math.isfinite(frame.time) or not math.isfinite(frame.lmbda) or frame.step < 0:
        raise ValueError(f"第 {index} 帧 step/time/lambda 不合法")
    return frame


def _metrics(delta_squared: float, reference_squared: float, components: int,
             max_component: float, max_vector: float) -> dict:
    if not all(math.isfinite(value) for value in (delta_squared, reference_squared, max_component, max_vector)):
        raise ValueError("力差统计发生数值溢出")
    return {"rms_component_kJ_mol_nm": math.sqrt(delta_squared / components),
            "max_abs_component_kJ_mol_nm": max_component,
            "max_atom_vector_kJ_mol_nm": max_vector,
            "relative_l2": math.sqrt(delta_squared / reference_squared) if reference_squared else None,
            "relative_l2_status": "defined" if reference_squared else "undefined_zero_reference_norm",
            "reference_force_l2_kJ_mol_nm": math.sqrt(reference_squared)}


def _coordinates(left, right, box, mode: str) -> dict:
    exact = np.array_equal(left, right)
    empty = {"reimaged_atoms": 0, "lattice_shifts": [], "max_residual_nm": 0.0,
             "max_quantization_bound_nm": 0.0, "max_residual_over_bound": 0.0}
    if exact:
        return empty
    if mode == "exact":
        raise ValueError("坐标不完全相同；默认exact不接受周期重映射")
    delta = np.asarray(right, dtype=float) - np.asarray(left, dtype=float)
    cell = np.asarray(box, dtype=float)
    lattice = np.rint(delta @ np.linalg.inv(cell))
    if not np.isfinite(lattice).all() or np.any(np.abs(lattice) > 2**53):
        raise ValueError("周期整数位移超出可精确表示范围")
    translation = lattice @ cell
    residual = np.abs(delta - translation)
    # 仅允许三个已存float32量的量化区间叠加，不使用任意nm容差。
    bound = 0.5 * (np.abs(np.spacing(left)).astype(float) + np.abs(np.spacing(right)).astype(float)
                   + np.abs(lattice) @ np.abs(np.spacing(box)).astype(float))
    bound[translation == 0] = 0.0
    if not np.isfinite(bound).all() or np.any(residual > bound):
        raise ValueError("坐标改变不是量化范围内的整数周期平移；无平移分量必须exact")
    moved = np.any(lattice != 0, axis=1)
    shifts, counts = np.unique(lattice[moved].astype(np.int64), axis=0, return_counts=True)
    ratios = np.divide(residual, bound, out=np.zeros_like(residual), where=bound > 0)
    return {"reimaged_atoms": int(np.count_nonzero(moved)),
            "lattice_shifts": [{"integer_n": row.tolist(), "atom_count": int(count)}
                               for row, count in zip(shifts, counts, strict=True)],
            "max_residual_nm": float(np.max(residual)), "max_quantization_bound_nm": float(np.max(bound)),
            "max_residual_over_bound": float(np.max(ratios))}


def compare_trr_forces(original_trr: str | Path, rerun_trr: str | Path, *,
                       original_tpr: str | Path, rerun_tpr: str | Path,
                       expected_atoms: int, expected_frames: int, coordinate_mode: str = "exact") -> dict:
    """流式核对坐标/盒/时间/步数及同TPR；exact默认，周期整数等价须显式选择。

    TRRFile保持原始nm、ps、kJ/(mol nm)，不做默认Å转换、不生成offset缓存。
    周期模式仅检验表示等价，不旋转/拟合或改动原坐标/力；内存仅保存两帧和标量统计。
    """
    if type(expected_atoms) is not int or expected_atoms <= 0 or type(expected_frames) is not int or expected_frames <= 0:
        raise ValueError("必须显式指定正整数原子数与帧数")
    if coordinate_mode not in {"exact", "periodic_integer_translation"}:
        raise ValueError("不支持的坐标一致性模式")
    files = {role: _identity(path) for role, path in
             (("original_trr", original_trr), ("rerun_trr", rerun_trr),
              ("original_tpr", original_tpr), ("rerun_tpr", rerun_tpr))}
    if files["original_trr"]["path"] == files["rerun_trr"]["path"]:
        raise ValueError("原始与重算轨迹必须是不同文件")
    if files["original_tpr"]["sha256"] != files["rerun_tpr"]["sha256"]:
        raise ValueError("原始与重算未绑定同一TPR内容")
    import MDAnalysis
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile
    rows = []
    total_delta = total_reference = max_component = max_vector = 0.0
    previous_step = previous_time = None
    with TRRFile(files["original_trr"]["path"], "r") as original, TRRFile(files["rerun_trr"]["path"], "r") as rerun:
        if original.n_atoms != expected_atoms or rerun.n_atoms != expected_atoms:
            raise ValueError("原始/重算TRR原子数与计划不一致")
        for index in range(expected_frames):
            left = _frame(original, files["original_trr"]["size_bytes"], index, expected_atoms)
            right = _frame(rerun, files["rerun_trr"]["size_bytes"], index, expected_atoms)
            if left.step != right.step or left.time != right.time or left.lmbda != right.lmbda:
                raise ValueError(f"第 {index} 帧step/time/lambda不一致")
            if previous_step is not None and (left.step <= previous_step or left.time <= previous_time):
                raise ValueError("TRR步数与时间必须严格递增")
            if not np.array_equal(left.box, right.box):
                raise ValueError(f"第 {index} 帧周期盒不完全相同")
            state = _coordinates(left.x, right.x, left.box, coordinate_mode)
            previous_step, previous_time = left.step, left.time
            reference = np.asarray(left.f, dtype=np.float64)
            difference = np.asarray(right.f, dtype=np.float64) - reference
            with np.errstate(over="ignore", invalid="ignore"):
                squared = float(np.sum(difference * difference))
                reference_squared = float(np.sum(reference * reference))
                component = float(np.max(np.abs(difference)))
                vector = float(np.sqrt(np.max(np.sum(difference * difference, axis=1))))
            rows.append({"frame_index": index, "step": int(left.step), "time_ps": float(left.time),
                         "coordinate_comparison": state,
                         **_metrics(squared, reference_squared, expected_atoms * 3, component, vector)})
            total_delta += squared
            total_reference += reference_squared
            max_component, max_vector = max(max_component, component), max(max_vector, vector)
        if (original._bytes_tell() != files["original_trr"]["size_bytes"]
                or rerun._bytes_tell() != files["rerun_trr"]["size_bytes"]):
            raise ValueError("TRR含超出计划的帧或不完整尾部")
    for evidence in files.values():
        if _identity(evidence["path"]) != evidence:
            raise ValueError("比较期间输入文件发生变化")
    return {"schema_version": 1, "comparison": "same_state_trr_force_difference",
            "input_consistency": "verified", "force_agreement": "descriptive_only_no_threshold",
            "frames": expected_frames, "atoms": expected_atoms, "per_frame": rows,
            "coordinate_mode": coordinate_mode,
            "reimaging": {"frames": sum(row["coordinate_comparison"]["reimaged_atoms"] > 0 for row in rows),
                          "atom_frames": sum(row["coordinate_comparison"]["reimaged_atoms"] for row in rows),
                          "max_residual_nm": max(row["coordinate_comparison"]["max_residual_nm"] for row in rows),
                          "max_residual_over_bound": max(row["coordinate_comparison"]["max_residual_over_bound"] for row in rows)},
            "overall": _metrics(total_delta, total_reference, expected_atoms * 3 * expected_frames,
                                 max_component, max_vector),
            "definitions": {"difference": "rerun - original", "rms_component": "sqrt(sum(delta_F^2)/(frames*atoms*3))",
                            "max_atom_vector": "max(||delta_F_atom||_2)",
                            "relative_l2": "sqrt(sum(delta_F^2)/sum(original_F^2)); zero reference -> null",
                            "state_comparison": "exact box/step/time/lambda; coordinates use explicit coordinate_mode",
                            "periodic_bound": "0.5*(ULP32(xA)+ULP32(xB)+abs(n)@ULP32(box)); n@box=0 requires exact"},
            "units": {"position": "nm", "time": "ps", "force": "kJ/(mol*nm)", "relative_l2": "dimensionless"},
            "provenance": {"inputs": files, "reader": "MDAnalysis.lib.formats.libmdaxdr.TRRFile (native units)",
                           "software": {"MDAnalysis": MDAnalysis.__version__, "numpy": np.__version__,
                                        "python": sys.version.split()[0]}, "module_sha256": _identity(__file__)["sha256"]},
            "limitations": ["TPR身份一致；实际使用该TPR仍需调用者核对原任务计划和输入链",
                            "逐帧力差为描述数据，没有独立样本或统计置信区间",
                            "不从SD温控轨迹推断NVE能量漂移，不证明邻居表正确性、平衡或收敛",
                            "底层读取为float32数组；精度说明按实际MDAnalysis版本记录"],
            "scientific_acceptance": "NOT_ESTABLISHED", "convergence": "NOT_ESTABLISHED"}
