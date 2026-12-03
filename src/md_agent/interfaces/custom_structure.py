"""本地PDB导入与待审批协议；复用结构检查和研究契约，不生成可执行参数。"""
import base64
import binascii
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from md_agent.preparation import inspect_structure, parse_pdb
from md_agent.research import build_research_draft
from md_agent.schemas.simulation import ResidueAddress
from md_agent.workflow.contracts import digest, inside
from .workbench import write_json
from .structure_figure import render

MAX_PDB_BYTES = 5 * 1024 * 1024
STORE = "work/custom-structures"


class ImportStructure(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    filename: str = Field(min_length=1, max_length=255, pattern=r"(?i)^.*\.pdb$")
    content_base64: str = Field(min_length=1, max_length=4 * ((MAX_PDB_BYTES + 2) // 3))


class StructurePlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    structure_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    question: str = Field(min_length=1, max_length=2000)
    targets: list[ResidueAddress] = Field(min_length=1, max_length=10000)


class StructureFigure(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    structure_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    targets: list[ResidueAddress] = Field(min_length=1, max_length=10000)


def address_text(address: ResidueAddress) -> str:
    return (f"model={address.model_id} chain={address.chain_id or '(空链)'} "
            f"residue={address.residue_number}{address.insertion_code}")


class CustomStructures:
    def __init__(self, project: Path):
        self.project = project.resolve()

    def directory(self, identifier: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise ValueError("无效的本地结构/草案标识")
        return inside(self.project, f"{STORE}/{identifier}")

    def documents(self, identifier: str, files: dict) -> list[dict]:
        return [{"label": name, "url": f"/files/custom/{identifier}/{name}"} for name in files]

    def seal(self, output: Path, metadata: dict, names: tuple[str, ...]) -> dict:
        files = {name: {"sha256": digest(output / name), "size_bytes": (output / name).stat().st_size}
                 for name in names}
        write_json(output / "manifest.json", {**metadata, "files": files})
        return files

    def import_pdb(self, request: ImportStructure) -> dict:
        try:
            data = base64.b64decode(request.content_base64, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("PDB内容必须是有效base64") from error
        if not 0 < len(data) <= MAX_PDB_BYTES:
            raise ValueError("PDB大小须在1字节至5MiB之间")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("只支持UTF-8/ASCII PDB文本") from error
        identifier = uuid4().hex
        # 原文件名仅作显示标签，绝不作为服务端路径。
        structure = parse_pdb(text, source_id=f"local-import:{identifier}")
        report = inspect_structure(structure).model_copy(update={"source_sha256": hashlib.sha256(data).hexdigest()})
        output = self.directory(identifier)
        output.mkdir(parents=True, exist_ok=False)
        (output / "input.pdb").write_bytes(data)
        write_json(output / "inspection.json", report.model_dump(mode="json"))
        files = self.seal(output, {"kind": "import", "structure_id": identifier,
            "filename": request.filename, "source_sha256": report.source_sha256}, ("input.pdb", "inspection.json"))
        return {"structure_id": identifier, "filename": request.filename, "sha256": report.source_sha256,
                "inspection": report.model_dump(mode="json"), "documents": self.documents(identifier, files)}

    def load(self, identifier: str) -> tuple[Path, dict]:
        directory = self.directory(identifier)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for name, item in manifest["files"].items():
            path = inside(directory, name)
            if path.stat().st_size != item["size_bytes"] or digest(path) != item["sha256"]:
                raise ValueError(f"本地保存文件已改变：{name}；请重新导入")
        return directory, manifest

    def plan(self, request: StructurePlan) -> dict:
        source, manifest = self.load(request.structure_id)
        if manifest["kind"] != "import":
            raise ValueError("需要结构导入标识，不能使用草案标识")
        data = (source / "input.pdb").read_bytes()
        report = inspect_structure(parse_pdb(data.decode("utf-8"), source_id=f"local-import:{request.structure_id}"))
        report = report.model_copy(update={"source_sha256": hashlib.sha256(data).hexdigest()})
        identifier = uuid4().hex
        study_id = f"custom-{identifier}"
        research = build_research_draft(request.question.strip(), study_id, report,
                                        selected_targets=tuple(request.targets))
        targets = research.target_residues
        issues = "\n".join(f"- [{i.severity}] {i.code}: {i.message} "
                           f"{address_text(i.residue) if i.residue else ''}" for i in report.issues)
        pending = "\n".join(f"- {item}" for item in research.draft.unresolved_choices)
        target_lines = "\n".join(f"- {address_text(a)}" for a in targets)
        protocol = (f"# {study_id}：自定义PDB待审批协议\n\n"
            f"状态：PLANNED；未批准、未准备模拟体系、未提交计算。\n\n"
            f"## 研究需求与来源\n\n{request.question.strip()}\n\n"
            f"输入文件标签：{manifest['filename']}\n\n原始字节SHA256：{report.source_sha256}\n\n"
            f"导入标识：{request.structure_id}；检查原子数：{report.atom_count}。\n\n"
            f"## 精确目标\n\n{target_lines}\n\n"
            "目标为观察选择；保留完整输入，不裁剪链、不自动剔除配体/水、不合并模型。"
            "多模型文件不是时间轨迹；正式准备仍需确定模型和体系上下文。\n\n"
            f"## 结构检查\n\n{issues or '检查器未报告异常；这不等于结构完整或可模拟。'}\n\n"
            + "\n".join(f"- {item}" for item in report.limitations) + "\n\n"
            f"## 方法候选及分析目标\n\n{research.method_rationale}\n\n"
            + "\n".join(f"- {item}" for item in research.analysis_objectives) + "\n\n"
            "## 待决科学设置与审批\n\n" + pending + "\n\n"
            "力场、水/离子模型、质子化、温压、时间步、时长、重复数、引擎和预算均未自动赋值。"
            "不得套用固定1L2Y Demo的参数或既有批准。\n")
        output = self.directory(identifier)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "research.json", research.model_dump(mode="json"))
        write_json(output / "inspection.json", report.model_dump(mode="json"))
        (output / "protocol.md").write_text(protocol, encoding="utf-8")
        files = self.seal(output, {"kind": "draft", "study_id": study_id,
            "structure_id": request.structure_id, "input_sha256": report.source_sha256,
            "import_manifest_sha256": digest(source / "manifest.json"), "approval": "REQUIRED",
            "execution": "NOT_RUN"}, ("research.json", "inspection.json", "protocol.md"))
        return {"status": "PLANNED", "study_id": study_id,
                "target_residues": [a.model_dump(mode="json") for a in targets],
                "protocol_text": protocol, "unresolved_choices": list(research.draft.unresolved_choices),
                "output_directory": output.relative_to(self.project).as_posix(),
                "documents": self.documents(identifier, files)}

    def figure(self, request: StructureFigure) -> dict:
        source, manifest = self.load(request.structure_id)
        if manifest["kind"] != "import":
            raise ValueError("生成图解需要导入结构的标识")
        identifier = uuid4().hex
        output = self.directory(identifier)
        targets = [a.model_dump(mode="json") for a in request.targets]
        with TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp) / "figure"
            stage.mkdir()
            result = render(self.project, stage, source / "input.pdb", request.targets)
            record = {**result, "structure_id": request.structure_id, "input_sha256": manifest["source_sha256"],
                      "target_residues": targets, "png_sha256": digest(stage / "structure.png"),
                      "pml_sha256": digest(stage / "render.pml")}
            write_json(stage / "figure-provenance.json", record)
            files = self.seal(stage, {"kind": "figure", "structure_id": request.structure_id, "figure_id": identifier},
                              ("structure.png", "render.pml", "figure-provenance.json"))
            stage.rename(output)
        return {**record, "figure_id": identifier, "output_directory": output.relative_to(self.project).as_posix(),
                "documents": self.documents(identifier, files)}

    def asset(self, key: str) -> tuple[Path, str, int] | None:
        match = re.fullmatch(r"custom/([a-f0-9]{32})/(input\.pdb|inspection\.json|research\.json|protocol\.md|"
                             r"structure\.png|render\.pml|figure-provenance\.json)", key)
        if not match:
            return None
        output, manifest = self.load(match[1])
        item = manifest["files"].get(match[2])
        return (inside(output, match[2]), item["sha256"], item["size_bytes"]) if item else None
