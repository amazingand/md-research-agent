"""将已有分析结果归档为 JSON/Markdown/PNG；不生成模拟数据。"""

import hashlib
import json
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import StringConstraints, model_validator

from md_agent.schemas.core import ContractModel, Sha256, Text

Slug = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]


class ReportContext(ContractModel):
    report_id: Slug
    title: Text
    research_question: Text
    source_kind: Literal["synthetic_fixture", "real_md", "nmr_ensemble"]
    protocol_sha256: Sha256 | None = None
    engines: tuple[Literal["amber", "gromacs"], ...] = ()
    trajectory_scope: Literal["unspecified", "diagnostic", "production"] = "unspecified"
    interpretations: tuple[Text, ...] = ()
    hypotheses: tuple[Text, ...] = ()
    limitations: tuple[Text, ...] = ()

    @model_validator(mode="after")
    def check_real_md_metadata(self) -> Self:
        if self.source_kind == "real_md" and (not self.engines or self.protocol_sha256 is None):
            raise ValueError("real_md 报告必须提供引擎身份和协议摘要")
        return self


class SourceArtifact(ContractModel):
    path: Text
    sha256: Sha256
    role: Literal["trajectory", "topology", "protocol", "atom_mapping", "analysis_input",
                  "initial_structure", "input_structure_figure", "visualization_script", "figure_metadata",
                  "research_request", "execution_record", "validation_receipt"]
    description: Text


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")


def _array(value: object, shape: tuple[int, ...], label: str) -> np.ndarray:
    data = np.asarray(value)
    if data.shape != shape or data.dtype.kind not in "fiu" or not np.all(np.isfinite(data)):
        raise ValueError(f"{label} 形状、类型或有限性无效")
    return data.astype(float)


def _check_analyses(analyses: Mapping[str, dict]) -> dict[str, dict]:
    normalized = {}
    selection = None
    for replica_id, data in analyses.items():
        if not isinstance(replica_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", replica_id):
            raise ValueError("replica ID 必须为可安全归档的标识符")
        if not isinstance(data, dict) or data.get("units") != {"length": "nm", "time": "ps", "mass": "dalton"}:
            raise ValueError("报告只接受明确 nm/ps/dalton 单位的分析输出")
        count = data.get("n_frames")
        indices = data.get("atom_indices")
        if type(count) is not int or count < 2 or not isinstance(indices, list) or not indices:
            raise ValueError("分析必须包含至少两帧和明确非空原子选择")
        if any(type(index) is not int or index < 0 for index in indices) or len(set(indices)) != len(indices):
            raise ValueError("原子索引必须非负且唯一")
        if selection is not None and indices != selection:
            raise ValueError("不同 replica 的原子选择不同，不能直接叠图比较")
        selection = indices
        methods = data.get("methods")
        if not isinstance(methods, dict) or any(not isinstance(methods.get(key), str) or not methods[key].strip()
                                               for key in ("alignment", "rmsd", "rmsf", "rg", "contacts")):
            raise ValueError("分析方法必须明确记录，不能从数值推断方法")
        cutoff = data.get("contact_cutoff_nm")
        if type(cutoff) not in (int, float) or not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("接触图必须记录有限正数 nm 阈值")
        times = _array(data.get("times_ps"), (count,), "times_ps")
        if np.any(np.diff(times) <= 0):
            raise ValueError("报告不能将非递增 frame 编号当作时间轨迹")
        for metric in ("rmsd_nm", "rg_nm"):
            if np.any(_array(data.get(metric), (count,), metric) < 0):
                raise ValueError(f"{metric} 不能为负")
        if np.any(_array(data.get("rmsf_nm"), (len(indices),), "rmsf_nm") < 0):
            raise ValueError("RMSF 不能为负")
        contacts = _array(data.get("contact_frequency"), (len(indices), len(indices)), "contact_frequency")
        if np.any(contacts < 0) or np.any(contacts > 1) or not np.allclose(contacts, contacts.T) or np.any(np.diag(contacts) != 0):
            raise ValueError("接触频率必须对称、在 0..1 内且无自接触")
        if data.get("convergence") != "not_established":
            raise ValueError("当前报告入口不接收自动收敛通过声明")
        dssp = data.get("dssp", {})
        if dssp.get("status") == "available":
            labels = dssp.get("residue_labels")
            assignments = np.asarray(dssp.get("assignments"))
            if (not isinstance(labels, list) or not labels or any(not isinstance(x, str) or not x for x in labels)
                    or assignments.shape != (count, len(labels))
                    or not np.isin(assignments, ["H", "E", "C", "NA"]).all()):
                raise ValueError("DSSP 必须有逐帧逐残基 H/E/C/NA 和对应 residue_labels")
        hbonds = data.get("hydrogen_bonds", {})
        if hbonds.get("status") == "available":
            counts = _array(hbonds.get("count_per_frame"), (count,), "氢键逐帧计数")
            if np.any(counts < 0) or np.any(counts != np.floor(counts)):
                raise ValueError("氢键逐帧计数必须为非负整数")
        # 完整保留实际输入；JSON 规范化同时拒绝未覆盖字段中的 NaN/非序列化对象。
        normalized[replica_id] = json.loads(_json_bytes(data))
    return normalized


def _render(directory: Path, context: ReportContext, analyses: dict[str, dict]) -> tuple[list[str], str]:
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.figure import Figure

    banner = "SYNTHETIC VALIDATION - NOT MD" if context.source_kind == "synthetic_fixture" else "MD OBSERVATIONS - CONVERGENCE NOT ESTABLISHED"
    if context.source_kind == "real_md" and context.trajectory_scope == "diagnostic":
        banner = "DIAGNOSTIC MD - SHORT VALIDATION DATA"
    files = []
    for key, title, x_label, y_label in (
        ("rmsd_nm", "RMSD", "Time (ps)", "RMSD (nm)"),
        ("rg_nm", "Radius of gyration", "Time (ps)", "Rg (nm)"),
        ("rmsf_nm", "RMSF", "Selected atom index", "RMSF (nm)"),
    ):
        figure = Figure(figsize=(8, 4.8), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        for replica_id, data in analyses.items():
            x = data["atom_indices"] if key == "rmsf_nm" else data["times_ps"]
            axis.plot(x, data[key], label=replica_id, linewidth=1.4)
        figure.suptitle(banner, fontsize=11, color="#9a3412" if context.source_kind == "synthetic_fixture" else "black")
        axis.set(title=title, xlabel=x_label, ylabel=y_label)
        axis.grid(alpha=.2)
        axis.legend()
        name = f"{key}.png"
        figure.savefig(directory / name, dpi=160)
        files.append(name)
    for replica_id, data in analyses.items():
        figure = Figure(figsize=(6.2, 5.5), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        heatmap = axis.imshow(data["contact_frequency"], vmin=0, vmax=1, origin="lower", cmap="viridis")
        indices = data["atom_indices"]
        step = max(1, len(indices) // 12)
        ticks = list(range(0, len(indices), step))
        axis.set_xticks(ticks, [indices[index] for index in ticks])
        axis.set_yticks(ticks, [indices[index] for index in ticks])
        axis.set(title=f"Contact < {data['contact_cutoff_nm']:g} nm - {replica_id}", xlabel="Selected atom index", ylabel="Selected atom index")
        figure.suptitle(banner, fontsize=10)
        figure.colorbar(heatmap, ax=axis, label="Frame fraction")
        name = f"contacts-{replica_id}.png"
        figure.savefig(directory / name, dpi=160)
        files.append(name)
        dssp = data.get("dssp", {})
        if dssp.get("status") == "available":
            figure = Figure(figsize=(9, 6), layout="constrained")
            FigureCanvasAgg(figure)
            axis = figure.subplots()
            codes = {"C": 0, "H": 1, "E": 2, "NA": 3}
            values = np.asarray([[codes[value] for value in row] for row in dssp["assignments"]]).T
            times = np.asarray(data["times_ps"])
            # 按实际采样时间放置网格，不把不等间隔帧画成均匀时间。
            edges = np.r_[times[0] - (times[1] - times[0]) / 2,
                          (times[:-1] + times[1:]) / 2,
                          times[-1] + (times[-1] - times[-2]) / 2]
            labels = dssp["residue_labels"]
            image = axis.pcolormesh(edges, np.arange(len(labels) + 1) - .5, values,
                                    cmap=ListedColormap(["#cbd5e1", "#dc2626", "#2563eb", "#333333"]),
                                    norm=BoundaryNorm(np.arange(-.5, 4), 4), shading="flat")
            ticks = list(range(0, len(labels), max(1, len(labels) // 20)))
            axis.set_yticks(ticks, [labels[index] for index in ticks], fontsize=8)
            axis.set(title=f"Simplified DSSP - {replica_id}", xlabel="Saved-frame time (ps)", ylabel="Topology residue label")
            axis.set_xlim(times[0], times[-1])
            colorbar = figure.colorbar(image, ax=axis, ticks=range(4))
            colorbar.ax.set_yticklabels(["C: coil", "H: helix", "E: strand", "NA: unassigned"])
            figure.suptitle(banner, fontsize=10)
            name = f"dssp-{replica_id}.png"
            figure.savefig(directory / name, dpi=160)
            files.append(name)
        hbonds = data.get("hydrogen_bonds", {})
        if hbonds.get("status") == "available":
            figure = Figure(figsize=(8, 4.8), layout="constrained")
            FigureCanvasAgg(figure)
            axis = figure.subplots()
            axis.plot(data["times_ps"], hbonds["count_per_frame"], "o-", markersize=3)
            axis.set(title=f"Hydrogen bonds - {replica_id}", xlabel="Time (ps)", ylabel="Donor-H-acceptor triplets")
            axis.grid(alpha=.2)
            figure.suptitle(banner, fontsize=10)
            name = f"hydrogen-bonds-{replica_id}.png"
            figure.savefig(directory / name, dpi=160)
            files.append(name)
    return files, matplotlib.__version__


def write_report(output_root: str | Path, context: ReportContext, analyses: Mapping[str, dict],
                 sources: Sequence[SourceArtifact], *, render_figures: bool = True) -> dict:
    """新建独立归档目录；已有目录拒绝覆盖。来源身份由调用方声明，文件摘要实际核验。"""
    context = ReportContext.model_validate(context)
    if not isinstance(render_figures, bool):
        raise ValueError("render_figures 必须为 bool")
    if context.source_kind == "nmr_ensemble" and analyses:
        raise ValueError("NMR ensemble 不能作为时间轨迹或独立 MD replicas 生成此分析报告")
    checked = _check_analyses(analyses)
    if not checked and context.source_kind != "nmr_ensemble":
        raise ValueError("没有分析数据，不能生成轨迹结果报告")
    if not sources:
        raise ValueError("报告必须提供可核验的本地来源文件")
    verified_sources = []
    for item in sources:
        source = SourceArtifact.model_validate(item)
        path = Path(source.path).resolve(strict=True)
        if not path.is_file() or _hash_file(path) != source.sha256:
            raise ValueError(f"来源文件摘要不匹配或不是文件：{source.path}")
        verified_sources.append({**source.model_dump(), "path": str(path), "size_bytes": path.stat().st_size})
    if context.source_kind == "real_md" and not any(source["role"] == "trajectory" for source in verified_sources):
        raise ValueError("real_md 必须包含实际轨迹来源引用")
    if context.source_kind == "real_md" and not any(source["role"] == "protocol" and source["sha256"] == context.protocol_sha256
                                                  for source in verified_sources):
        raise ValueError("real_md 协议摘要必须匹配实际协议来源文件")
    if render_figures and checked:
        try:
            import matplotlib  # noqa: F401
        except ImportError as error:
            raise RuntimeError("图表需要 Matplotlib；未安装时明确失败，不生成假图") from error
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = root / context.report_id
    directory.mkdir(exist_ok=False)
    request = {"context": context.model_dump(mode="json"), "analyses": checked, "sources": verified_sources}
    request_bytes = _json_bytes(request)
    (directory / "inputs.json").write_bytes(request_bytes)
    figures = []
    versions = {"python": sys.version, "numpy": np.__version__, "matplotlib": None}
    try:
        if render_figures and checked:
            figures, versions["matplotlib"] = _render(directory, context, checked)
        copied_figures = []
        source_groups = {}
        for source in verified_sources:
            if source["role"] in ("initial_structure", "input_structure_figure", "visualization_script", "figure_metadata"):
                suffix = Path(source["path"]).suffix.lower()
                allowed = {"initial_structure": {".pdb", ".cif", ".mmcif"}, "input_structure_figure": {".png"},
                           "visualization_script": {".pml", ".py"}, "figure_metadata": {".json"}}
                if suffix not in allowed[source["role"]]:
                    raise ValueError("不支持的结构图/脚本/元数据归档类型")
                source_path = Path(source["path"])
                parent = str(source_path.parent)
                group = source_groups.setdefault(parent, len(source_groups) + 1)
                destination = Path("source-assets") / f"group-{group}" / source_path.name
                destination_path = directory / destination
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                if not destination_path.exists():
                    shutil.copyfile(source_path, destination_path)
                if _hash_file(destination_path) != source["sha256"]:
                    raise ValueError("来源在核对后发生变化，归档摘要不匹配")
                if source["role"] == "input_structure_figure":
                    copied_figures.append(destination.as_posix())
        observations = [
            {"replica_id": name, "n_frames": data["n_frames"], "mean_rmsd_nm": float(np.mean(data["rmsd_nm"])),
             "mean_rg_nm": float(np.mean(data["rg_nm"])), "n_selected_atoms": len(data["atom_indices"])}
            for name, data in checked.items()
        ]
        result = {"context": context.model_dump(mode="json"), "observations": observations,
                  "interpretations": list(context.interpretations), "hypotheses": list(context.hypotheses),
                  "uncertainty": {name: data.get("statistics", {"status": "NOT_RUN"}) for name, data in checked.items()},
                  "additional_features": {name: {key: data.get(key, {"status": "NOT_RUN"})
                                                  for key in ("dssp", "hydrogen_bonds")} for name, data in checked.items()},
                  "scientific_validation": "NOT_RUN", "convergence": "not_established",
                  "trajectory_scope": context.trajectory_scope,
                  "execution_provenance": "records_attached_not_reviewed" if any(
                      item["role"] == "execution_record" for item in verified_sources) else "not_attached",
                  "source_kind_verification": "caller_declared; file_hashes_verified; MD_execution_not_verified_here",
                  "versions": versions, "input_sha256": hashlib.sha256(request_bytes).hexdigest(),
                  "figures": figures, "input_structure_figures": copied_figures,
                  "limitations": [*context.limitations, "报告层不证明来源文件是成功模拟，也不证明采样充分。",
                                   "跨 replica 的相同索引不自动证明化学身份映射一致，须由上游 atom map 验证。",
                                   "解释与假设为调用方文本，未经过本报告层科学审查。"]}
        (directory / "report.json").write_bytes(_json_bytes(result))
        banner = {"synthetic_fixture": "SYNTHETIC VALIDATION — 合成验证，不是 MD 研究结果",
                  "real_md": "MD 数据观察 — 科学结论尚未验证",
                  "nmr_ensemble": "NMR 结构集合 — 不是时间轨迹"}[context.source_kind]
        lines = [f"# {context.title}", "", f"**{banner}**", "", f"研究问题：{context.research_question}", "",
                 f"输入摘要：`{result['input_sha256']}`", "", "科学验证：**NOT_RUN**；收敛性：**not_established**。", "",
                 "## 观测数据", ""]
        scope_label = {"unspecified": "未声明轨迹阶段", "diagnostic": "短诊断轨迹", "production": "生产阶段轨迹"}
        lines[6:6] = [f"数据范围：**{scope_label[context.trajectory_scope]}**。", ""]
        if observations:
            lines.extend(["| Replica | 帧数 | 原子数 | 平均 RMSD (nm) | 平均 Rg (nm) |", "|---|---:|---:|---:|---:|"])
            lines.extend(f"| {o['replica_id']} | {o['n_frames']} | {o['n_selected_atoms']} | {o['mean_rmsd_nm']:.6g} | {o['mean_rg_nm']:.6g} |" for o in observations)
        else:
            lines.append("没有时间轨迹分析数据。NMR ensemble 未转换为时间序列或 MD replicas。")
        for heading, values in (("解释（调用方提供，未科学审查）", context.interpretations), ("假设", context.hypotheses)):
            lines.extend(["", f"## {heading}", ""])
            lines.extend([f"- {value}" for value in values] or ["未提供；报告生成器不补写科学判断。"])
        lines.extend(["", "## 不确定性与限制", "", "统计结果保存在 report.json，原始逐帧数据与方法保存在 inputs.json。条件标准误不等于可靠置信区间。", ""])
        lines.extend(f"- {value}" for value in result["limitations"])
        for name, data in checked.items():
            lines.extend(f"- {name}：{value}" for value in data.get("limitations", []))
        lines.extend(["", "## 图表", ""])
        lines.extend(f"![{name}]({name})\n" for name in figures)
        if not figures:
            lines.append("数值图表：NOT_RUN。")
        for name in copied_figures:
            lines.extend([f"![输入结构图]({name})", "", "该图表示输入结构，不是模拟构象或稳定性结果。", ""])
        lines.extend(["", "## 来源与重现", "", "文件摘要已实际核对；来源类型由调用方声明，报告层没有重新执行 MD。", ""])
        lines.extend(f"- {source['role']}：{source['path']}；SHA256 `{source['sha256']}`；{source['description']}" for source in verified_sources)
        lines.extend(["", "版本、协议摘要、引擎身份和所有绘图输入见 inputs.json/report.json；图文件摘要见 manifest.json。", ""])
        (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
        files = [{"path": path.relative_to(directory).as_posix(), "sha256": _hash_file(path), "size_bytes": path.stat().st_size}
                 for path in sorted(directory.rglob("*")) if path.is_file()]
        manifest = {"report_id": context.report_id, "archive_path": str(directory), "files": files,
                    "created_at": datetime.now(timezone.utc).isoformat(), "source_kind": context.source_kind,
                    "trajectory_scope": context.trajectory_scope,
                    "status": "archive_complete", "scientific_validation": "NOT_RUN"}
        (directory / "manifest.json").write_bytes(_json_bytes(manifest))
        return manifest
    except Exception as error:
        (directory / "failure.json").write_bytes(_json_bytes({"status": "FAILED", "error_type": type(error).__name__, "message": str(error)}))
        raise
