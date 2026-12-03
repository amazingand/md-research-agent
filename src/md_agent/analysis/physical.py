"""产物一致性与调用者指定范围检查；不推断科学阈值或收敛。"""

from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
import re
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike
from pydantic import model_validator

from md_agent.schemas.core import ContractModel, NonNegativeFloat, PositiveInt, Sha256, Text


class TrajectoryExpectations(ContractModel):
    expected_atoms: PositiveInt
    expected_frames: PositiveInt | None = None
    expected_duration_ps: NonNegativeFloat | None = None
    duration_tolerance_ps: NonNegativeFloat | None = None
    periodic: bool

    @model_validator(mode="after")
    def check_expectations(self) -> Self:
        if self.expected_frames is None and self.expected_duration_ps is None:
            raise ValueError("必须明确预期帧数或观测时间窗口")
        if (self.expected_duration_ps is None) != (self.duration_tolerance_ps is None):
            raise ValueError("时长和容差必须同时显式给出")
        return self


class PhysicalRange(ContractModel):
    field: Text
    unit: Text
    minimum: float
    maximum: float

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("范围下限不能大于上限")
        return self


class FileEvidence(ContractModel):
    path: Text
    sha256: Sha256
    size_bytes: PositiveInt


class NativeSeries(ContractModel):
    engine: Literal["amber", "gromacs"]
    columns: tuple[Text, ...]
    units: tuple[Text, ...]
    rows: tuple[tuple[float, ...], ...]
    time_column: Text
    line_numbers: tuple[PositiveInt, ...]
    headers: tuple[str, ...]
    source: FileEvidence

    @model_validator(mode="after")
    def check_table(self) -> Self:
        if not self.columns or len(set(self.columns)) != len(self.columns):
            raise ValueError("列必须非空且不重复")
        if len(self.units) != len(self.columns) or not self.rows:
            raise ValueError("单位必须逐列给出，数据不能为空")
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("数据行宽度与列声明不一致")
        if len(self.line_numbers) != len(self.rows):
            raise ValueError("必须逐记录保存源文件行号")
        if self.time_column not in self.columns or self.units[self.columns.index(self.time_column)] != "ps":
            raise ValueError("时间列必须存在且显式使用 ps")
        return self


class Check(ContractModel):
    name: Text
    passed: bool
    detail: Text


class ValidationReport(ContractModel):
    status: Literal["passed", "failed"]
    checks: tuple[Check, ...]
    observations: dict[str, int | float | str | bool]
    provenance: dict
    criteria: dict
    convergence: Literal["not_established"] = "not_established"
    scientific_conclusion: Literal["not_established"] = "not_established"


def _report(checks: list[Check], observations: dict, provenance: dict, criteria: dict) -> ValidationReport:
    return ValidationReport(status="passed" if all(c.passed for c in checks) else "failed",
                            checks=tuple(checks), observations=observations,
                            provenance=provenance, criteria=criteria)


def _check(checks: list[Check], name: str, passed: bool, detail: str) -> None:
    checks.append(Check(name=name, passed=bool(passed), detail=detail))


def _array(value: ArrayLike, name: str, checks: list[Check], provenance: dict) -> np.ndarray | None:
    try:
        raw = np.asarray(value)
    except (ValueError, TypeError):
        _check(checks, f"{name}.numeric", False, "输入不能表示为规则数值数组")
        return None
    numeric = raw.dtype.kind in "fiu"
    _check(checks, f"{name}.numeric", numeric, "要求实数数组，拒绝布尔、字符串和对象数组")
    if not numeric:
        return None
    contiguous = np.ascontiguousarray(raw)
    provenance[name] = {"sha256": sha256(contiguous.tobytes()).hexdigest(),
                        "dtype": raw.dtype.str, "shape": list(raw.shape), "unit": "ps" if name == "times_ps" else "nm"}
    with np.errstate(over="ignore", invalid="ignore"):
        result = raw.astype(np.float64)
    finite = bool(np.all(np.isfinite(result)))
    _check(checks, f"{name}.finite", finite, "要求全部值有限且可表示为 float64")
    return result if finite else None


def validate_trajectory(
    xyz_nm: ArrayLike, times_ps: ArrayLike, *, expectations: TrajectoryExpectations,
    box_vectors_nm: ArrayLike | None = None,
) -> ValidationReport:
    """检查已加载数组；时长指 last_time-first_time，不代表完整计划模拟时长。"""
    expectations = TrajectoryExpectations.model_validate(expectations)
    checks: list[Check] = []
    observations: dict = {}
    provenance: dict = {"kind": "array_fingerprints", "parser": "physical-v1"}
    xyz = _array(xyz_nm, "xyz_nm", checks, provenance)
    times = _array(times_ps, "times_ps", checks, provenance)
    criteria = expectations.model_dump(mode="json")
    if xyz is None or times is None:
        return _report(checks, observations, provenance, criteria)
    shape_ok = xyz.ndim == 3 and xyz.shape[-1] == 3 and min(xyz.shape[:2]) > 0
    _check(checks, "coordinate_shape", shape_ok, "要求非空 frames×atoms×3")
    if not shape_ok:
        return _report(checks, observations, provenance, criteria)
    frames, atoms = xyz.shape[:2]
    observations.update(frames=frames, atoms=atoms)
    _check(checks, "atom_count", atoms == expectations.expected_atoms, "原子数必须等于显式预期")
    if expectations.expected_frames is not None:
        _check(checks, "frame_count", frames == expectations.expected_frames, "帧数必须等于显式预期")
    time_shape_ok = times.shape == (frames,)
    _check(checks, "time_shape", time_shape_ok, "每帧必须有一个时间值")
    if time_shape_ok:
        _check(checks, "time_increasing", np.all(times[1:] > times[:-1]), "时间必须严格递增；单帧无相邻时间对")
        with np.errstate(over="ignore", invalid="ignore"):
            duration = float(times[-1] - times[0])
        _check(checks, "duration_finite", np.isfinite(duration), "观测时间差必须有限")
        if np.isfinite(duration):
            observations.update(first_time_ps=float(times[0]), last_time_ps=float(times[-1]), observed_duration_ps=duration)
        if expectations.expected_duration_ps is not None:
            _check(checks, "duration", np.isfinite(duration) and abs(duration - expectations.expected_duration_ps)
                   <= expectations.duration_tolerance_ps, "观测时间窗口与显式预期之差不得超过显式容差")
    if expectations.periodic:
        _check(checks, "box_present", box_vectors_nm is not None, "周期轨迹要求每帧提供盒向量")
        if box_vectors_nm is not None:
            boxes = _array(box_vectors_nm, "box_vectors_nm", checks, provenance)
            if boxes is not None:
                box_shape_ok = boxes.shape == (frames, 3, 3)
                _check(checks, "box_shape", box_shape_ok, "盒向量要求 frames×3×3")
                if box_shape_ok:
                    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                        volumes = np.linalg.det(boxes)
                    positive = bool(np.all(np.isfinite(volumes)) and np.all(volumes > 0))
                    _check(checks, "positive_box_volume", positive, "每帧盒行列式必须有限且严格为正 nm³")
                    if positive:
                        observations.update(min_volume_nm3=float(volumes.min()), max_volume_nm3=float(volumes.max()))
    else:
        _check(checks, "nonperiodic_box_absent", box_vectors_nm is None, "非周期声明不接受盒向量；请明确周期语义")
    return _report(checks, observations, provenance, criteria)


def _read_source(path: str | Path) -> tuple[list[str], FileEvidence]:
    file = Path(path).resolve(strict=True)
    data = file.read_bytes()
    if not data:
        raise ValueError("源文件为空")
    evidence = FileEvidence(path=str(file), sha256=sha256(data).hexdigest(), size_bytes=len(data))
    return data.decode("utf-8-sig", errors="strict").splitlines(), evidence


def _number(token: str, line: int) -> float:
    try:
        value = float(token.replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise ValueError(f"第 {line} 行包含无效数值 {token!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"第 {line} 行包含非有限数值")
    return value


_AMBER_UNITS = {"NSTEP": "step", "TIME(PS)": "ps", "TEMP(K)": "K", "PRESS": "bar",
                "Etot": "kcal/mol", "EKtot": "kcal/mol", "EPtot": "kcal/mol"}
_AMBER_REQUIRED = set(_AMBER_UNITS) - {"PRESS"}
_AMBER_FIELD = re.compile(r"(?<![\w])(" + "|".join(re.escape(k) for k in _AMBER_UNITS) + r")\s*=\s*(\S+)")


def read_amber_mdout(path: str | Path) -> NativeSeries:
    """读取单段 AMBER 动力学 RESULTS 记录；不读取最小化、汇总均值或波动。"""
    lines, evidence = _read_source(path)
    records: list[dict[str, float]] = []
    starts: list[int] = []
    headers: list[str] = []
    current: dict[str, float] | None = None
    in_results = False
    ended = False
    for line_no, line in enumerate(lines, 1):
        if re.match(r"\s*4\.\s+RESULTS\b", line):
            if in_results or ended:
                raise ValueError("不支持拼接多个 RESULTS 段")
            in_results = True
            continue
        compact = "".join(line.upper().split())
        if in_results and ("AVERAGESOVER" in compact or "RMSFLUCTUATIONS" in compact
                           or re.match(r"\s*5\.\s+TIMINGS\b", line)):
            in_results = False
            ended = True
            continue
        if not in_results:
            headers.append(line)
            continue
        if line.lstrip().startswith("|"):
            continue
        if re.match(r"\s*NSTEP\s*=", line):
            current = {}
            records.append(current)
            starts.append(line_no)
        if current is None:
            continue
        for match in _AMBER_FIELD.finditer(line):
            field, token = match.groups()
            if field in current:
                raise ValueError(f"第 {line_no} 行重复字段 {field}")
            current[field] = _number(token, line_no)
    if not records:
        raise ValueError("没有受支持的 AMBER 动力学 RESULTS 记录")
    fields = set(records[0])
    for record, line_no in zip(records, starts, strict=True):
        if not _AMBER_REQUIRED.issubset(record) or set(record) != fields:
            raise ValueError(f"第 {line_no} 行开始的记录缺少必要字段或记录间字段不一致")
        if record["NSTEP"] < 0 or not record["NSTEP"].is_integer():
            raise ValueError(f"第 {line_no} 行 NSTEP 必须是非负整数")
    columns = tuple(k for k in _AMBER_UNITS if k in fields)
    return NativeSeries(engine="amber", columns=columns, units=tuple(_AMBER_UNITS[k] for k in columns),
                        rows=tuple(tuple(record[k] for k in columns) for record in records),
                        time_column="TIME(PS)", line_numbers=tuple(starts), headers=tuple(headers), source=evidence)


def read_gromacs_xvg(path: str | Path, *, columns: tuple[str, ...], units: tuple[str, ...]) -> NativeSeries:
    """读取单数据集纯数值 XVG；第一列时间 ps，其他列与单位由调用者确认。"""
    lines, evidence = _read_source(path)
    if not columns or len(columns) < 2 or len(columns) != len(units) or units[0] != "ps":
        raise ValueError("XVG 必须显式声明至少时间和一项数据列，时间单位为 ps")
    rows: list[tuple[float, ...]] = []
    starts: list[int] = []
    headers: list[str] = []
    for line_no, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("#", "@")):
            headers.append(line)
            continue
        tokens = stripped.split()
        if len(tokens) != len(columns):
            raise ValueError(f"第 {line_no} 行宽度不等于声明列数；不支持多数据集或内联注释")
        rows.append(tuple(_number(token, line_no) for token in tokens))
        starts.append(line_no)
    return NativeSeries(engine="gromacs", columns=columns, units=units, rows=tuple(rows), time_column=columns[0],
                        line_numbers=tuple(starts), headers=tuple(headers), source=evidence)


def validate_native_series(series: NativeSeries, *, ranges: Sequence[PhysicalRange]) -> ValidationReport:
    """仅检查严格递增时间和全部显式范围；未声明的量不自动获得物理通过结论。"""
    series = NativeSeries.model_validate(series)
    rules = tuple(PhysicalRange.model_validate(rule) for rule in ranges)
    if not rules or len({r.field for r in rules}) != len(rules):
        raise ValueError("必须提供至少一个范围，且字段不重复")
    data = np.asarray(series.rows, dtype=np.float64)
    checks: list[Check] = []
    observations: dict = {"records": len(series.rows)}
    times = data[:, series.columns.index(series.time_column)]
    _check(checks, "time_increasing", np.all(times[1:] > times[:-1]), "原生日志时间必须严格递增")
    if series.engine == "amber" and "NSTEP" in series.columns:
        steps = data[:, series.columns.index("NSTEP")]
        _check(checks, "step_increasing", np.all(steps[1:] > steps[:-1]), "AMBER 步数必须严格递增")
    for rule in rules:
        present = rule.field in series.columns
        _check(checks, f"{rule.field}.present", present, "要求待检查字段存在")
        if not present:
            continue
        index = series.columns.index(rule.field)
        unit_ok = rule.unit == series.units[index]
        _check(checks, f"{rule.field}.unit", unit_ok, "范围单位必须与原生字段单位完全一致；不隐式转换")
        values = data[:, index]
        observations[f"{rule.field}.minimum"] = float(values.min())
        observations[f"{rule.field}.maximum"] = float(values.max())
        if unit_ok:
            _check(checks, f"{rule.field}.range", np.all((values >= rule.minimum) & (values <= rule.maximum)),
                   "每条记录必须落在调用者显式提供的闭区间内")
    provenance = {"parser": "physical-v1", "source": series.source.model_dump(mode="json"),
                  "engine": series.engine, "columns": list(series.columns), "units": list(series.units),
                  "line_numbers": list(series.line_numbers), "unit_source": "native_mdout" if series.engine == "amber"
                  else "caller_declaration"}
    return _report(checks, observations, provenance, {"ranges": [rule.model_dump(mode="json") for rule in rules]})
