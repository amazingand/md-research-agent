"""NumPy 数值核心：坐标 nm，时间 ps，质量 Dalton；不隐式修复 PBC。"""

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _numeric(value: ArrayLike, name: str) -> NDArray[np.float64]:
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or raw.dtype.kind == "b":
        raise ValueError(f"{name} 必须是实数数组，不能使用字符串或布尔值")
    array = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 含非有限值")
    return array


def _coordinates(value: ArrayLike) -> NDArray[np.float64]:
    array = _numeric(value, "xyz_nm")
    if array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2]) < 1:
        raise ValueError("xyz_nm 必须为非空 frames×atoms×3")
    return array


def _indices(value: Sequence[int], count: int, name: str) -> NDArray[np.int64]:
    raw = np.asarray(value)
    if raw.ndim != 1 or raw.dtype.kind not in "iu" or not len(raw):
        raise ValueError(f"{name} 必须为非空整数索引")
    if np.any(raw < 0) or np.any(raw >= count) or len(set(raw.tolist())) != len(raw):
        raise ValueError(f"{name} 含越界或重复索引")
    return raw.astype(np.int64)


def _weights(masses: ArrayLike | None, count: int) -> NDArray[np.float64]:
    if masses is None:
        return np.full(count, 1.0 / count)
    weights = _numeric(masses, "masses_dalton")
    if weights.shape != (count,) or np.any(weights <= 0):
        raise ValueError("质量必须逐原子给出且严格大于 0")
    total = float(np.sum(weights))
    if not np.isfinite(total):
        raise ValueError("总质量溢出")
    return weights / total


def _time_grid(times_ps: ArrayLike, n_frames: int) -> tuple[NDArray[np.float64], dict]:
    """以存储精度的舍入误差界检查均匀网格，不使用固定宽容差。"""
    stored = np.asarray(times_ps)
    times = _numeric(times_ps, "times_ps")
    if times.shape != (n_frames,) or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("times_ps 必须逐帧提供、至少 2 帧且严格递增")
    # XTC 读回的时间是 float32。先保留 dtype，再用 float64 做网格运算。
    # 每个存储值的舍入误差最多半 ULP；端点插值另携带两个端点的加权误差。
    dtype = stored.dtype if stored.dtype.kind == "f" else np.dtype(np.float64)
    ulp = np.abs(np.spacing(np.abs(stored.astype(dtype)))).astype(np.float64)
    fraction = np.linspace(0., 1., len(times))
    expected = np.linspace(times[0], times[-1], len(times))
    rounding = 4 * np.finfo(np.float64).eps * np.maximum(np.abs(times), np.abs(expected))
    tolerance = 0.5 * (ulp + (1 - fraction) * ulp[0] + fraction * ulp[-1]) + rounding
    if not np.all(np.isfinite(tolerance)) or not np.all(np.isfinite(expected)):
        raise ValueError("时间网格或存储精度超出可处理的有限数值范围")
    residual = np.abs(times - expected)
    if np.any(residual > tolerance):
        raise ValueError("当前 block/时间均值要求存储精度内的等间隔采样")
    return times, {"method": "uniform_grid_with_storage_rounding_bound", "storage_dtype": str(dtype),
                   "nominal_interval_ps": float((times[-1] - times[0]) / (len(times) - 1)),
                   "max_grid_residual_ps": float(np.max(residual)),
                   "max_rounding_bound_ps": float(np.max(tolerance))}


def align_coordinates(xyz_nm: ArrayLike, reference_nm: ArrayLike, *,
                      alignment_indices: Sequence[int], masses_dalton: ArrayLike | None = None
                      ) -> NDArray[np.float64]:
    """对选定原子做保持手性的 Kabsch 拟合，再对全部坐标应用同一刚体变换。"""
    xyz = _coordinates(xyz_nm)
    ref = _numeric(reference_nm, "reference_nm")
    if ref.shape != xyz.shape[1:]:
        raise ValueError("参考坐标必须与全部原子一一对应")
    indices = _indices(alignment_indices, xyz.shape[1], "alignment_indices")
    if len(indices) < 3:
        raise ValueError("对齐至少需要 3 个非共线原子")
    all_weights = _weights(masses_dalton, xyz.shape[1])
    weights = all_weights[indices] / np.sum(all_weights[indices])
    target = ref[indices]
    target_center = np.sum(target * weights[:, None], axis=0)
    centered_target = target - target_center
    if np.linalg.matrix_rank(centered_target) < 2:
        raise ValueError("参考对齐原子共线或重合，旋转不唯一")
    aligned = np.empty_like(xyz)
    for frame_index, frame in enumerate(xyz):
        selected = frame[indices]
        center = np.sum(selected * weights[:, None], axis=0)
        centered = selected - center
        if np.linalg.matrix_rank(centered) < 2:
            raise ValueError("轨迹对齐原子共线或重合，旋转不唯一")
        u, _, vt = np.linalg.svd((centered * weights[:, None]).T @ centered_target)
        correction = np.diag([1.0, 1.0, 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0])
        rotation = u @ correction @ vt
        aligned[frame_index] = (frame - center) @ rotation + target_center
    return aligned


def rmsd(xyz_nm: ArrayLike, reference_nm: ArrayLike, *, masses_dalton: ArrayLike | None = None
         ) -> NDArray[np.float64]:
    """逐帧 RMSD（nm）；调用方须先按所需选择对齐，本函数不自动拟合。"""
    xyz = _coordinates(xyz_nm)
    ref = _numeric(reference_nm, "reference_nm")
    if ref.shape != xyz.shape[1:]:
        raise ValueError("reference_nm 形状不匹配")
    weights = _weights(masses_dalton, xyz.shape[1])
    return np.sqrt(np.sum(np.sum((xyz - ref) ** 2, axis=2) * weights, axis=1))


def rmsf(xyz_nm: ArrayLike) -> NDArray[np.float64]:
    """逐原子相对时间均值的 RMSF（nm），使用总体二阶矩（ddof=0）。"""
    xyz = _coordinates(xyz_nm)
    if len(xyz) < 2:
        raise ValueError("RMSF 至少需要 2 帧")
    return np.sqrt(np.mean(np.sum((xyz - np.mean(xyz, axis=0)) ** 2, axis=2), axis=0))


def radius_of_gyration(xyz_nm: ArrayLike, *, masses_dalton: ArrayLike) -> NDArray[np.float64]:
    """逐帧质量加权 Rg（nm），以选定原子的质量中心为原点。"""
    xyz = _coordinates(xyz_nm)
    if masses_dalton is None:
        raise ValueError("Rg 必须显式提供质量，不自动使用等质量")
    weights = _weights(masses_dalton, xyz.shape[1])
    center = np.sum(xyz * weights[None, :, None], axis=1)
    return np.sqrt(np.sum(np.sum((xyz - center[:, None, :]) ** 2, axis=2) * weights, axis=1))


def contact_frequencies(xyz_nm: ArrayLike, *, cutoff_nm: float) -> NDArray[np.float64]:
    """选定原子的距离 < cutoff 的帧比例；对角线固定为 0，不排除序列近邻。"""
    xyz = _coordinates(xyz_nm)
    if isinstance(cutoff_nm, bool) or not np.isfinite(cutoff_nm) or cutoff_nm <= 0:
        raise ValueError("cutoff_nm 必须为有限正数")
    # 按帧累积，避免分配 frames×atoms×atoms×3 数组。
    counts = np.zeros((xyz.shape[1], xyz.shape[1]), dtype=np.float64)
    for frame in xyz:
        distances = np.linalg.norm(frame[:, None, :] - frame[None, :, :], axis=2)
        counts += distances < cutoff_nm
    np.fill_diagonal(counts, 0.0)
    return counts / len(xyz)


def block_statistics(values: ArrayLike, *, block_size_frames: int) -> dict:
    """等长不重叠 block 的条件标准误；不自动选择平衡段或相关时间。"""
    series = _numeric(values, "values")
    if series.ndim != 1 or not len(series):
        raise ValueError("values 必须为非空一维序列")
    if type(block_size_frames) is not int or block_size_frames < 1:
        raise ValueError("block_size_frames 必须为正整数")
    blocks = len(series) // block_size_frames
    used = blocks * block_size_frames
    block_means = series[:used].reshape(blocks, block_size_frames).mean(axis=1) if blocks else np.array([])
    stderr = float(np.std(block_means, ddof=1) / np.sqrt(blocks)) if blocks >= 4 else None
    split = len(series) // 2
    first_half = float(np.mean(series[:split])) if split else None
    second_half = float(np.mean(series[split:])) if split else None
    block_lag1 = None
    if blocks >= 3 and np.std(block_means[:-1]) > 0 and np.std(block_means[1:]) > 0:
        block_lag1 = float(np.corrcoef(block_means[:-1], block_means[1:])[0, 1])
    return {
        "mean": float(np.mean(series)), "n_frames": len(series), "block_size_frames": block_size_frames,
        "n_blocks": blocks, "frames_used_for_stderr": used, "frames_dropped_for_stderr": len(series) - used,
        "block_means": block_means.tolist(), "block_mean_mean": float(np.mean(block_means)) if blocks else None,
        "standard_error": stderr, "status": "diagnostic_only" if blocks >= 4 else "insufficient_blocks",
        "first_half_mean": first_half, "second_half_mean": second_half,
        "half_mean_difference": second_half - first_half if split else None,
        "block_lag1_correlation": block_lag1,
        "convergence": "not_established",
        "assumptions": "标准误仅在保留段平稳且 block 均值近似独立时适用；未检验该前提。",
    }


def compare_replicas(observables: Mapping[str, ArrayLike], *, independence_rationale: str) -> dict:
    """以 replica 为统计单位，避免把相关轨迹帧当作独立重复。"""
    if not isinstance(independence_rationale, str) or not independence_rationale.strip():
        raise ValueError("必须记录 replica 独立性依据，程序不能仅凭不同 ID 证明独立")
    if not observables or any(not isinstance(key, str) or not key.strip() for key in observables):
        raise ValueError("需要非空 replica ID 和观测序列")
    means = {}
    counts = {}
    for name, values in observables.items():
        series = _numeric(values, name)
        if series.ndim != 1 or not len(series):
            raise ValueError("每个 replica 需要非空一维序列")
        means[name] = float(np.mean(series))
        counts[name] = len(series)
    mean_array = np.array(list(means.values()))
    stderr = float(np.std(mean_array, ddof=1) / np.sqrt(len(means))) if len(means) >= 2 else None
    return {"replica_means": means, "replica_frame_counts": counts, "n_replicas": len(means),
            "mean_of_replica_means": float(np.mean(mean_array)), "between_replica_standard_error": stderr,
            "weighting": "equal_replica", "independence_rationale": independence_rationale.strip(),
            "status": "diagnostic_only" if len(means) >= 2 else "insufficient_replicas",
            "convergence": "not_established",
            "limitations": "不同 ID/种子不能证明独立；短轨迹或少量重复的标准误不保证覆盖真实性。"}


def analyze_coordinates(xyz_nm: ArrayLike, times_ps: ArrayLike, *, atom_indices: Sequence[int],
                        alignment_indices: Sequence[int], masses_dalton: ArrayLike,
                        contact_cutoff_nm: float, block_size_frames: int,
                        pbc_treatment: Literal["nonperiodic", "made_whole"],
                        reference_nm: ArrayLike | None = None) -> dict:
    """返回 JSON 兼容摘要；选择及 PBC 处理必须由调用方明确提供。"""
    xyz = _coordinates(xyz_nm)
    times, time_grid = _time_grid(times_ps, len(xyz))
    if pbc_treatment not in ("nonperiodic", "made_whole"):
        raise ValueError("必须显式提供 nonperiodic 或 made_whole；不接受未经处理的周期坐标")
    indices = _indices(atom_indices, xyz.shape[1], "atom_indices")
    align_indices = _indices(alignment_indices, xyz.shape[1], "alignment_indices")
    _weights(masses_dalton, xyz.shape[1])
    masses = _numeric(masses_dalton, "masses_dalton")
    ref = xyz[0] if reference_nm is None else _numeric(reference_nm, "reference_nm")
    aligned = align_coordinates(xyz, ref, alignment_indices=align_indices)
    selected = aligned[:, indices]
    values_rmsd = rmsd(selected, ref[indices])
    values_rg = radius_of_gyration(selected, masses_dalton=masses[indices])
    result = {
        "units": {"length": "nm", "time": "ps", "mass": "dalton"},
        "n_frames": len(xyz), "n_atoms_total": xyz.shape[1], "atom_indices": indices.tolist(),
        "alignment_indices": align_indices.tolist(), "times_ps": times.tolist(),
        "time_grid_validation": time_grid,
        "rmsd_nm": values_rmsd.tolist(), "rmsf_nm": rmsf(selected).tolist(),
        "rg_nm": values_rg.tolist(), "contact_frequency": contact_frequencies(selected, cutoff_nm=contact_cutoff_nm).tolist(),
        "contact_cutoff_nm": float(contact_cutoff_nm),
        "statistics": {"rmsd_nm": block_statistics(values_rmsd, block_size_frames=block_size_frames),
                       "rg_nm": block_statistics(values_rg, block_size_frames=block_size_frames)},
        "pbc_treatment": pbc_treatment,
        "methods": {"alignment": "equal_atom_Kabsch_proper_rotation", "rmsd": "equal_atom",
                    "rmsf": "per_atom_about_aligned_time_mean_ddof_0", "rg": "mass_weighted_selected_atoms",
                    "contacts": "selected_atom_pairs_strict_less_than_cutoff_no_neighbor_exclusion"},
        "convergence": "not_established",
        "limitations": ["made_whole 是上游处理声明，此数组接口不核验周期边界来源。",
                        "原子选择不自动等同 CA 或全重原子；结果保留明确索引。",
                        "RMSD/RMSF/Rg 平稳不能证明整体收敛或生物学稳定性。",
                        "未自动删除平衡段；block 大小及分析窗口须按协议确定。"],
    }
    return result
