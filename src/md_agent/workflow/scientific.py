"""固定 Demo 的文件科学门禁：不运行引擎，不签发协议批准，不证明收敛。"""

from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Literal

import numpy as np
from md_agent.engines.diagnostic import GromacsDiagnosticDynamics

from md_agent.analysis.physical import TrajectoryExpectations, read_amber_mdout, validate_trajectory
from md_agent.engines.native import (AmberDynamics, AmberMinimization, GromacsDynamics,
                                    GromacsMinimization, render_gromacs)
from .cli import materialize
from .contracts import digest, inside
from .pipeline import BoundFile, ValidationReceipt, ValidationRequest
from .stages import validate_native_log

DumpProvider = Callable[[str, BoundFile], tuple[Path, str]]
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"


def finite_number(value: str) -> float:
    result = float(value.replace("D", "E").replace("d", "e"))
    if not np.isfinite(result):
        raise ValueError("物理字段含非有限数值")
    return result


def reject_native_failures(text: str, engine: str) -> dict:
    """epsilon-rf=inf 是 GROMACS 参数哨兵；实际能量/力/状态仍须有限。"""
    ignored = []
    physical_lines = []
    for line in text.splitlines():
        if engine == "gromacs" and re.fullmatch(r"\s*epsilon-rf\s*=\s*inf\s*", line, flags=re.IGNORECASE):
            ignored.append(line.strip())
        else:
            physical_lines.append(line)
    physical = "\n".join(physical_lines)
    if re.search(r"(?i)(?:\b(?:nan|[+-]?inf(?:inity)?)\b|constraint.*(?:fail|error)|shake.*(?:fail|error)|lincs warning)", physical):
        raise ValueError("原生日志含非有限物理字段或约束失败")
    return {"allowed_parameter_sentinels": ignored,
            "rule": "仅允许完整 epsilon-rf=inf 参数回显；其余非有限值仍拒绝"}


def mdp_fields(text: str) -> dict[str, str]:
    result = {}
    for line in text.splitlines():
        line = line.split(";", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().lower().replace("_", "-")
        if key in result:
            raise ValueError(f"重复 MDP 字段：{key}")
        result[key] = value.strip()
    return result


def compare_processed_mdp(text: str, settings: GromacsDynamics | GromacsMinimization) -> dict:
    """逐项核对候选中实际声明的参数；只允许数字表示和枚举大小写变化。"""
    actual = mdp_fields(text)
    expected = mdp_fields(render_gromacs(settings))
    for key, expected_value in expected.items():
        left, right = actual.get(key, "").split(), expected_value.split()
        if len(left) != len(right):
            raise ValueError(f"processed.mdp 缺失或改变字段：{key}")
        for observed, wanted in zip(left, right, strict=True):
            try:
                matched = Decimal(observed) == Decimal(wanted)
            except InvalidOperation:
                matched = observed.casefold() == wanted.casefold()
            if not matched:
                raise ValueError(f"processed.mdp 改变候选字段：{key}: {observed} != {wanted}")
    # 当前固定候选未指定时间偏移。读取实际编译默认值，拒绝意外偏移。
    if isinstance(settings, GromacsDynamics):
        for key in ("tinit", "init-step"):
            if key not in actual or finite_number(actual[key]) != 0:
                raise ValueError(f"固定候选要求 processed.mdp 显式证明 {key}=0")
    return {"candidate_fields_checked": len(expected), "processed_fields": actual}


def _scalar(text: str, key: str) -> float:
    values = re.findall(rf"(?m)^\s*{re.escape(key)}\s*=\s*(\S+)\s*$", text)
    if len(values) != 1:
        raise ValueError(f"dump 字段缺失、重复或格式不支持：{key}")
    return finite_number(values[0])


def _vectors(text: str, key: str, count: int) -> np.ndarray:
    rows = re.findall(rf"(?m)^\s*{re.escape(key)}\[\s*(\d+)\s*\]\s*=\s*\{{([^}}]+)\}}\s*$", text)
    if len(rows) != count or [int(i) for i, _ in rows] != list(range(count)):
        raise ValueError(f"dump {key} 数组缺失、重复、截断或索引错误")
    array = np.asarray([[finite_number(v.strip()) for v in row.split(",")] for _, row in rows])
    if array.shape != (count, 3):
        raise ValueError(f"dump {key} 数组维数错误")
    return array


def _checkpoint_vectors(text: str, key: str, count: int) -> np.ndarray:
    """读取 GROMACS CPT 的扁平 3N 标量数组，核对头、长度和连续索引。"""
    headers = re.findall(rf"(?m)^\s*{re.escape(key)}\s*\((\d+)\):\s*$", text)
    if not headers:
        return _vectors(text, key, count)
    if len(headers) != 1 or int(headers[0]) != 3 * count:
        raise ValueError(f"CPT {key} 标量数组头长度不符")
    rows = re.findall(rf"(?m)^\s*{re.escape(key)}\[\s*(\d+)\s*\]\s*=\s*(\S+)\s*$", text)
    if len(rows) != 3 * count or [int(i) for i, _ in rows] != list(range(3 * count)):
        raise ValueError(f"CPT {key} 标量数组缺失、重复、截断或索引错误")
    return np.asarray([finite_number(value) for _, value in rows]).reshape(count, 3)


def parse_binary_dump(text: str, kind: Literal["tpr", "cpt"], *, expected_atoms: int,
                      require_velocities: bool) -> dict:
    """只解析物理状态白名单；不把参数表中的 inf 占位符当作坐标。"""
    if kind not in {"tpr", "cpt"}:
        raise ValueError("不支持的二进制 dump 类型")
    atoms = _scalar(text, "natoms" if kind == "tpr" else "#atoms")
    if atoms != expected_atoms:
        raise ValueError("dump 原子数与已绑定拓扑不一致")
    parse_vectors = _checkpoint_vectors if kind == "cpt" else _vectors
    coordinates = parse_vectors(text, "x", expected_atoms)
    box = _vectors(text, "box", 3)
    with np.errstate(over="ignore", invalid="ignore"):
        volume = np.linalg.det(box)
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("dump 周期盒体积不是有限正值")
    velocities = parse_vectors(text, "v", expected_atoms) if require_velocities else None
    result = {"atoms": int(atoms), "coordinates_nm": coordinates, "box_nm": box,
              "velocities_nm_ps": velocities}
    if kind == "tpr":
        result.update({key: _scalar(text, key) for key in ("nsteps", "init-step", "tinit", "dt")})
        if result["nsteps"] < 0 or result["nsteps"] % 1 or result["init-step"] % 1:
            raise ValueError("TPR 步数不是有效整数")
    else:
        result.update(step=_scalar(text, "step"), time_ps=_scalar(text, "t"))
        if result["step"] < 0 or result["step"] % 1:
            raise ValueError("CPT 步数不是有效整数")
    return result


def expected_frame_times(engine: str, *, steps: int, stride: int, dt_ps: float,
                         origin_ps: float) -> np.ndarray:
    """AMBER 按 ntwx 保存；GROMACS 还保存初帧和末帧。单位 ps。"""
    if engine not in {"amber", "gromacs"} or steps < 1 or stride < 1 or dt_ps <= 0:
        raise ValueError("帧窗口参数不合法")
    saved = list(range(stride, steps + 1, stride))
    if engine == "gromacs":
        saved = sorted({0, steps, *saved})
    if not saved:
        raise ValueError("候选没有可验证的保存帧")
    return origin_ps + np.asarray(saved, dtype=float) * dt_ps


def check_times(actual, expected) -> None:
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    # XTC/NetCDF 保存时间可能量化为 float32。四个 ULP 是格式容差，不是科学阈值。
    tolerance = np.maximum(np.abs(np.spacing(expected.astype(np.float32))).astype(float) * 4, 1e-10)
    if (actual.shape != expected.shape or not np.isfinite(actual).all()
            or not np.all(np.abs(actual - expected) <= tolerance)):
        raise ValueError("实际时间与候选保存窗口不一致（ps，容差 4 float32 ULP）")


def minimization_log(text: str, settings: AmberMinimization | GromacsMinimization) -> dict:
    """保留 RMS 梯度与最大力的不同停止准则；到达步数上限不等于达标。"""
    if isinstance(settings, AmberMinimization):
        rows = re.findall(r"NSTEP\s+ENERGY\s+RMS\s+GMAX\s+NAME\s+NUMBER\s*\n\s*"
                          r"(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+\S+\s+\d+", text)
        if not rows or len(rows) != len(re.findall(r"(?m)^\s*NSTEP\s+ENERGY\b", text)):
            raise ValueError("AMBER 最小化日志无完整梯度记录")
        step, energy, rms, maximum = rows[-1]
        values = [finite_number(v) for v in (energy, rms, maximum)]
        if not 0 <= int(step) <= settings.maxcyc or not 0 <= values[1] <= settings.drms:
            raise ValueError("AMBER 最小化未达到已批准 drms 条件")
        return {"last_step": int(step), "energy_kcal_mol": values[0],
                "rms_gradient_kcal_mol_A": values[1], "max_gradient_kcal_mol_A": values[2]}
    force = re.findall(r"Maximum force\s*=\s*(\S+)", text)
    energy = re.findall(r"Potential Energy\s*=\s*(\S+)", text)
    steps = re.findall(r"converged to Fmax\s*<.*?in\s+(\d+)\s+steps", text)
    if not force or not energy or not steps:
        raise ValueError("GROMACS 最小化无完整收敛/能量/最大力记录")
    fmax, epot = finite_number(force[-1]), finite_number(energy[-1])
    if not 0 <= fmax <= settings.emtol or not 0 <= int(steps[-1]) <= settings.nsteps:
        raise ValueError("GROMACS 最小化未达到已批准 emtol 条件")
    return {"last_step": int(steps[-1]), "potential_kJ_mol": epot, "maximum_force_kJ_mol_nm": fmax}


def gromacs_dynamics_log(text: str, *, steps: int, origin_ps: float, dt_ps: float) -> dict:
    # 汇总没有新Step/Time，不得覆盖最后一个瞬时记录。
    text = re.split(r"\bA\s*V\s*E\s*R\s*A\s*G\s*E\s*S\b", text, maxsplit=1)[0]
    """读取各 Step/Time 和能量表，不从进程退出码推断物理完成。"""
    records = list(re.finditer(r"(?m)^\s*Step\s+Time\s*\n\s*(\d+)\s+(\S+)\s*$", text))
    if not records or len(records) != len(re.findall(r"(?m)^\s*Step\s+Time\s*$", text)):
        raise ValueError("GROMACS 动力学日志无完整 Step/Time 记录")
    parsed = []
    for i, match in enumerate(records):
        step, time = int(match[1]), finite_number(match[2])
        block = text[match.end():records[i + 1].start() if i + 1 < len(records) else len(text)]
        lines = block.splitlines()
        values = {}
        for j, line in enumerate(lines[:-1]):
            fixed = [line[start:start + 15].strip() for start in range(0, len(line), 15)]
            labels = fixed if "Potential" in fixed or "Temperature" in fixed else re.split(r"\s{2,}", line.strip())
            if "Potential" in labels or "Temperature" in labels:
                row = lines[j + 1].split()
                if len(row) != len(labels):
                    raise ValueError("GROMACS 能量记录截断")
                values.update(zip(labels, [finite_number(v) for v in row], strict=True))
        if not {"Potential", "Temperature", "Kinetic En.", "Total Energy"}.issubset(values):
            raise ValueError("GROMACS 动力学能量记录缺失")
        check_times([time], [origin_ps + step * dt_ps])
        parsed.append({"step": step, "time_ps": time, "values": values})
    if parsed[-1]["step"] != steps or any(b["step"] <= a["step"] for a, b in zip(parsed, parsed[1:])):
        raise ValueError("GROMACS 动力学步数不完整或不递增")
    return {"records": parsed, "units": "GROMACS 原生日志：ps, K, bar, kJ/mol"}


def compare_coordinates(left, right, box, *, tolerance_nm: float) -> dict:
    """逐原子周期等价坐标核对。容差来自文件量化，不作为物理质量阈值。"""
    left, right, box = np.asarray(left), np.asarray(right), np.asarray(box)
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 3:
        raise ValueError("比较坐标维数不一致")
    if not all(np.isfinite(value).all() for value in (left, right, box)):
        raise ValueError("比较坐标或周期盒非有限")
    fractional = (left - right) @ np.linalg.inv(box)
    wrapped = (fractional - np.rint(fractional)) @ box
    error = float(np.max(np.abs(wrapped)))
    if error > tolerance_nm:
        raise ValueError(f"同阶段产物坐标不一致：{error} nm > 文件量化容差 {tolerance_nm} nm")
    return {"max_component_difference_nm": error, "format_tolerance_nm": tolerance_nm}


def box_vectors_nm(cell) -> np.ndarray:
    from parmed.geometry import box_lengths_and_angles_to_vectors
    from parmed import unit
    vectors = box_lengths_and_angles_to_vectors(*np.asarray(cell))
    return np.asarray(vectors.value_in_unit(unit.nanometers))


class NativeStageValidator:
    """受信调用者注入已绑定拓扑和只读 dump 提供器；初始科学门禁必须另行实现。"""

    def __init__(self, *, root: Path, amber_topology: BoundFile, binary_dump_provider: DumpProvider,
                 source_kind: Literal["native_engine_artifacts", "synthetic_artifacts"] = "native_engine_artifacts"):
        if source_kind not in {"native_engine_artifacts", "synthetic_artifacts"}:
            raise ValueError("无效来源类型")
        self.root = root.resolve()
        self.topology = BoundFile.model_validate(amber_topology)
        self.dump_provider = binary_dump_provider
        self.source_kind = source_kind

    def _path(self, bound: BoundFile) -> Path:
        path = inside(self.root, bound.path)
        if digest(path) != bound.sha256 or path.stat().st_size != bound.size_bytes:
            raise ValueError(f"已绑定产物发生变化：{bound.path}")
        return path

    def _dump(self, bound: BoundFile, kind: str, atoms: int, velocities: bool, report: dict) -> dict:
        self._path(bound)
        path, source_sha256 = self.dump_provider(kind, bound)
        if source_sha256 != bound.sha256:
            raise ValueError("二进制 dump 未绑定原始产物身份")
        path = Path(path).resolve()
        path.relative_to(self.root)
        parsed = parse_binary_dump(path.read_text(encoding="utf-8"), kind,
                                   expected_atoms=atoms, require_velocities=velocities)
        self._path(bound)
        report["supplementary"].append({"kind": kind, "source_sha256": source_sha256,
                                        "path": path.relative_to(self.root).as_posix(), "sha256": digest(path)})
        return parsed

    def __call__(self, request: ValidationRequest) -> ValidationReceipt:
        request = ValidationRequest.model_validate(request)
        report = {"request_sha256": request.content_sha256(), "source_kind": self.source_kind,
                  "accepted": False, "observations": {}, "supplementary": [],
                  "convergence": "not_established", "scientific_conclusion": "not_established",
                  "limitations": ["无温压范围阈值或平衡判据；仅检查候选与产物一致性和有限值",
                                  "EDR 仅由流水线绑定身份；动力学能量从实际原生日志读取",
                                  "GROMACS grompp -t 是新阶段初始化，不是 mdrun -cpi 精确续跑"]}
        try:
            self._validate(request, report)
            for artifact in request.artifacts:
                self._path(artifact)
            self._path(self.topology)
            report["accepted"] = True
        except (ValueError, OSError, ImportError, RuntimeError) as error:
            report["error"] = f"{type(error).__name__}: {error}"
        encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        location = f"scientific-validation/{request.content_sha256()}-{sha256(encoded).hexdigest()}.json"
        materialize(inside(self.root, location), encoded)
        return ValidationReceipt(validator="native-stage-validator-v1", request_sha256=request.content_sha256(),
                                 accepted=report["accepted"], source_kind=self.source_kind,
                                 basis="scientific_review" if self.source_kind == "native_engine_artifacts" else "engineering_test",
                                 artifacts=request.artifacts,
                                 notes=json.dumps({"report": location, "sha256": digest(inside(self.root, location)),
                                                   "error": report.get("error"), "convergence": "not_established"},
                                                  ensure_ascii=False))

    def _validate(self, request: ValidationRequest, report: dict) -> None:
        if request.gate != "stage_artifacts" or request.engine not in {"amber", "gromacs"}:
            raise ValueError("本回调不签发初始参数/能量门禁")
        if request.operation not in {"simulation", "grompp"} or request.phase == "initial":
            raise ValueError("不支持的阶段请求")
        paths = {item.path: self._path(item) for item in request.artifacts}
        topology_path = self._path(self.topology)
        import parmed as pmd
        topology = pmd.amber.AmberParm(str(topology_path))
        atoms = len(topology.atoms)
        if atoms < 1:
            raise ValueError("拓扑没有原子")
        report["supplementary"].append(self.topology.model_dump())

        def unique(name: str) -> BoundFile:
            found = [item for item in request.artifacts if Path(item.path).name == name]
            if len(found) != 1:
                raise ValueError(f"必须有唯一产物：{name}")
            return found[0]

        def sibling(reference: BoundFile, name: str) -> BoundFile:
            path = str(Path(reference.path).with_name(name)).replace("\\", "/")
            found = [item for item in request.artifacts if item.path == path]
            if len(found) != 1:
                raise ValueError(f"缺少同阶段产物：{name}")
            return found[0]

        models = {( "amber", True): AmberMinimization, ("amber", False): AmberDynamics,
                  ("gromacs", True): GromacsMinimization, ("gromacs", False): GromacsDiagnosticDynamics}
        minimize = request.phase == "minimize"
        settings = models[request.engine, minimize].model_validate_json(request.parameters_json)
        observed = report["observations"]
        observed["expected_atoms"] = atoms
        if request.engine == "gromacs":
            tpr = self._dump(unique("run.tpr"), "tpr", atoms, not minimize, report)
            if tpr["nsteps"] != settings.nsteps:
                raise ValueError("TPR 步数与候选不一致")
            if not minimize and (tpr["dt"] != settings.dt or tpr["tinit"] != 0 or tpr["init-step"] != 0):
                raise ValueError("TPR 时间设置与当前固定候选不一致")
            if request.operation == "grompp":
                processed = unique("processed.mdp")
                observed["processed_mdp"] = compare_processed_mdp(paths[processed.path].read_text(), settings)
                observed["compiled_state"] = {"atoms": atoms, "box_nm": tpr["box_nm"].tolist(),
                                               "nsteps": tpr["nsteps"], "delta_t_ps": tpr["dt"]}
                checkpoints = [item for item in request.artifacts if Path(item.path).suffix == ".cpt"]
                if checkpoints:
                    if len(checkpoints) != 1 or minimize or settings.continuation != "yes":
                        raise ValueError("grompp checkpoint 与候选 continuation 不一致")
                    source = self._dump(checkpoints[0], "cpt", atoms, True, report)
                else:
                    if not minimize and settings.continuation != "no":
                        raise ValueError("continuation 阶段缺少 checkpoint")
                    coordinates = [item for item in request.artifacts if Path(item.path).suffix == ".gro"]
                    if len(coordinates) != 1:
                        raise ValueError("grompp 输入 GRO 不唯一")
                    gro = pmd.gromacs.GromacsGroFile.parse(str(paths[coordinates[0].path]), skip_bonds=True)
                    self._structure(gro.coordinates, gro.box, atoms, gro.velocities, False)
                    source = {"coordinates_nm": np.asarray(gro.coordinates).reshape(atoms, 3) / 10,
                              "box_nm": box_vectors_nm(gro.box),
                              "velocities_nm_ps": (np.asarray(gro.velocities).reshape(atoms, 3) / 10
                                                   if gro.velocities is not None else np.zeros((atoms, 3)))}
                # gmx dump 的默认科学计数法保留六位有效数字；两个 dump 相减叠加量化误差。
                tolerance = max(1e-10, float(np.max(np.abs(source["coordinates_nm"]))) * 1e-5)
                observed["compiled_coordinates"] = compare_coordinates(tpr["coordinates_nm"], source["coordinates_nm"],
                                                                          source["box_nm"], tolerance_nm=tolerance)
                if not np.allclose(tpr["box_nm"], source["box_nm"], rtol=1e-5, atol=1e-10):
                    raise ValueError("TPR 周期盒与输入不一致")
                if not minimize and not np.allclose(tpr["velocities_nm_ps"], source["velocities_nm_ps"],
                                                    rtol=1e-5, atol=1e-10):
                    raise ValueError("TPR 速度与输入状态不一致")
                return
            log = unique("md.log")
        else:
            if request.operation != "simulation":
                raise ValueError("AMBER 不支持 grompp 阶段")
            log = unique("md.out")
        logpath = paths[log.path]
        observed["completion"] = validate_native_log(request.engine, logpath,
                                                     expected_steps=settings.nstlim if isinstance(settings, AmberDynamics) else None)
        text = logpath.read_text(encoding="utf-8", errors="strict")
        observed["log_finite_scan"] = reject_native_failures(text, request.engine)
        if request.engine == "amber":
            restart = pmd.amber.Rst7.open(str(paths[sibling(log, "final.rst7").path]))
            self._structure(restart.coordinates, restart.box, atoms,
                            restart.velocities if restart.hasvels else None, not minimize)
            if minimize:
                observed["minimization"] = minimization_log(text, settings)
                return
            inputs = [item for item in request.artifacts if item.path != sibling(log, "final.rst7").path
                      and Path(item.path).suffix in {".rst7", ".inpcrd"}]
            if len(inputs) != 1:
                raise ValueError("AMBER 起始 restart 不唯一")
            start = pmd.amber.Rst7.open(str(paths[inputs[0].path]))
            self._structure(start.coordinates, start.box, atoms,
                            start.velocities if start.hasvels else None, settings.irest == 1)
            origin = finite_number(str(start.time)) if settings.irest else 0.0
            final_time = origin + settings.nstlim * settings.dt
            check_times([restart.time], [final_time])
            final_coordinates = np.asarray(restart.coordinates).reshape(atoms, 3) / 10
            final_box = box_vectors_nm(restart.box)
            series = read_amber_mdout(logpath)
            rows = np.asarray(series.rows)
            step_column = series.columns.index("NSTEP")
            time_column = series.columns.index("TIME(PS)")
            steps = rows[:, step_column]
            if not np.isfinite(rows).all() or steps[-1] != settings.nstlim or np.any(np.diff(steps) <= 0):
                raise ValueError("AMBER 动力学日志非有限、步数不完整或不递增")
            check_times(rows[:, time_column], origin + steps * settings.dt)
            observed["native_series"] = series.model_dump(mode="json")
            trajectory = sibling(log, "trajectory.nc")
            expected = expected_frame_times("amber", steps=settings.nstlim, stride=settings.ntwx,
                                            dt_ps=settings.dt, origin_ps=origin)
        else:
            gro = pmd.gromacs.GromacsGroFile.parse(str(paths[sibling(log, "md.gro").path]), skip_bonds=True)
            self._structure(gro.coordinates, gro.box, atoms, gro.velocities, not minimize)
            if minimize:
                observed["minimization"] = minimization_log(text, settings)
                return
            origin = tpr["tinit"] + tpr["init-step"] * settings.dt
            final_time = origin + settings.nsteps * settings.dt
            cpt = self._dump(sibling(log, "md.cpt"), "cpt", atoms, True, report)
            if cpt["step"] != settings.nsteps:
                raise ValueError("CPT 步数与候选不一致")
            check_times([cpt["time_ps"]], [final_time])
            final_coordinates = cpt["coordinates_nm"]
            final_box = cpt["box_nm"]
            observed["gro_checkpoint_coordinates"] = compare_coordinates(
                np.asarray(gro.coordinates).reshape(atoms, 3) / 10, final_coordinates, final_box,
                tolerance_nm=0.0005 + float(np.max(np.abs(final_coordinates))) * 5e-6)
            observed["native_series"] = gromacs_dynamics_log(text, steps=settings.nsteps,
                                                             origin_ps=origin, dt_ps=settings.dt)
            trajectory = sibling(log, "md.xtc")
            expected = expected_frame_times("gromacs", steps=settings.nsteps, stride=settings.nstxout_compressed,
                                            dt_ps=settings.dt, origin_ps=origin)
        import mdtraj as md
        traj = md.load(str(paths[trajectory.path]), top=str(topology_path))
        validation = validate_trajectory(traj.xyz, traj.time,
                                         expectations=TrajectoryExpectations(expected_atoms=atoms,
                                                                             expected_frames=len(expected), periodic=True),
                                         box_vectors_nm=traj.unitcell_vectors)
        observed["trajectory"] = validation.model_dump(mode="json")
        if validation.status != "passed":
            raise ValueError("轨迹原子、坐标、盒或帧数检查失败")
        check_times(traj.time, expected)
        if expected[-1] == final_time:
            tolerance = (float(np.max(np.abs(np.spacing(traj.xyz[-1])))) * 4
                         if request.engine == "amber" else
                         0.5 / settings.compressed_x_precision + float(np.max(np.abs(final_coordinates))) * 5e-6)
            observed["trajectory_restart_coordinates"] = compare_coordinates(
                traj.xyz[-1], final_coordinates, final_box, tolerance_nm=max(tolerance, 1e-10))
            if not np.allclose(traj.unitcell_vectors[-1], final_box, rtol=1e-5, atol=1e-7):
                raise ValueError("轨迹末帧与 restart/CPT 周期盒不一致")
        observed["time_window_ps"] = {"stage_origin": origin, "planned_end": final_time,
                                      "first_saved": float(expected[0]), "last_saved": float(expected[-1]),
                                      "frames": len(expected), "tolerance": "4 float32 ULP, floor 1e-10 ps"}

    @staticmethod
    def _structure(coordinates, box, atoms: int, velocities, require_velocities: bool) -> None:
        xyz = np.asarray(coordinates)
        cell = np.asarray(box)
        if xyz.size != atoms * 3 or not np.isfinite(xyz).all():
            raise ValueError("restart/GRO 原子数或坐标不合法")
        if cell.shape != (6,) or not np.isfinite(cell).all() or np.any(cell[:3] <= 0) or np.any(cell[3:] <= 0):
            raise ValueError("restart/GRO 周期盒不合法")
        vectors = box_vectors_nm(cell)
        with np.errstate(over="ignore", invalid="ignore"):
            volume = np.linalg.det(vectors)
        if not np.isfinite(vectors).all() or not np.isfinite(volume) or volume <= 0:
            raise ValueError("restart/GRO 盒体积不合法")
        if require_velocities and velocities is None:
            raise ValueError("动力学 restart/GRO 缺失速度")
        if velocities is not None:
            v = np.asarray(velocities)
            if v.size != atoms * 3 or not np.isfinite(v).all():
                raise ValueError("restart/GRO 速度不合法")
