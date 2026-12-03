"""Demo批准和来源核验；批准文件属于受信本地主机边界。"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Self
from pydantic import Field, model_validator
from md_agent.preparation import inspect_pdb
from md_agent.schemas.core import ContractModel, PositiveFloat, PositiveInt, Sha256, Text
from md_agent.schemas.job import relative_path


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def inside(root: Path, path: str) -> Path:
    relative_path(path)
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("路径越过工作区")
    return resolved


class DemoAuthorization(ContractModel):
    authorization_id: Text
    previous_authorization_id: Text | None = None
    approver: Text
    decision_evidence: Text
    workspace_absolute: Text
    scope: Literal["preparation_validation", "short_demo"]
    manifest_sha256: Sha256
    candidate_sha256: Sha256
    approved_at: datetime
    expires_at: datetime
    max_cpu_core_seconds: PositiveFloat
    max_gpu_seconds: PositiveFloat
    max_elapsed_seconds: PositiveInt
    max_cpus: PositiveInt
    max_gpus: Annotated[int, Field(ge=0)]
    max_memory_gb: PositiveFloat
    max_output_bytes: PositiveInt
    cost_usd: Literal[0]

    @model_validator(mode="after")
    def check_times(self) -> Self:
        if self.approved_at.utcoffset() is None or self.expires_at.utcoffset() is None:
            raise ValueError("批准时间必须含时区")
        if self.expires_at <= self.approved_at:
            raise ValueError("批准截止时间无效")
        if not Path(self.workspace_absolute).is_absolute():
            raise ValueError("批准必须绑定本机绝对工作目录")
        return self

    def validate_current(self, manifest: Path, candidate: Path) -> None:
        valid = type(self).model_validate(self)
        now = datetime.now(timezone.utc)
        if not valid.approved_at <= now < valid.expires_at:
            raise ValueError(f"批准未生效或已过期：now={now.isoformat()}；"
                             f"window={valid.approved_at.isoformat()}..{valid.expires_at.isoformat()}")
        if digest(manifest) != valid.manifest_sha256 or digest(candidate) != valid.candidate_sha256:
            raise ValueError("批准绑定的协议已变化")


def preflight(project_root: Path, protocol_relative: str = "examples/peptide_demo/protocol",
              programs: dict[str, str] | None = None, *, archived_protocol: bool = False) -> dict:
    """只读核对原生清单/源摘要/公开结构；无批准也可执行。"""
    root = project_root.resolve()
    protocol = inside(root, protocol_relative)
    manifest_path = protocol / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checked = []
    for item in manifest["files"]:
        file = inside(protocol, item["path"])
        if not file.is_file() or digest(file) != item["sha256"] or file.stat().st_size != item["size_bytes"]:
            raise ValueError(f"原生文件与manifest不符：{item['path']}")
        checked.append(item["path"])
    for item in manifest["sources"]:
        source = inside(root, item["path"])
        if archived_protocol and item["path"] == "src/md_agent/engines/native.py":
            snapshot = protocol / "native.py.snapshot"
            if snapshot.is_file():
                source = snapshot
        if not source.is_file() or digest(source) != item["sha256"]:
            raise ValueError(f"来源摘要不符：{item['path']}")
    pdb = inside(root, "examples/peptide_demo/input/1L2Y.model1.pdb")
    inspection = inspect_pdb(pdb)
    if inspection.issues or inspection.atom_count != 304 or len(inspection.residues) != 20:
        raise ValueError("固定Demo输入未通过结构前置检查")
    observations = {}
    for name, executable in (programs or {}).items():
        file = Path(executable).absolute()
        observations[name] = {"path": str(file), "found": file.is_file(),
                              "sha256": digest(file) if file.is_file() else None,
                              "runtime_support": "NOT_VERIFIED"}
    return {"status": "preflight_passed", "files_checked": checked,
            "manifest_sha256": digest(manifest_path),
            "candidate_sha256": digest(protocol / "candidate_parameters.json"),
            "structure_sha256": inspection.source_sha256, "atoms": inspection.atom_count,
            "residues": len(inspection.residues), "programs": observations,
            "authorization": "REQUIRED", "scientific_validation": "NOT_RUN"}
