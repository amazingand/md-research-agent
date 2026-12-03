"""CLI/MCP 共享的严格请求、工作区路径和结构化错误边界。"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal, Self

from pydantic import AwareDatetime, StringConstraints, ValidationError, model_validator

from md_agent.preparation import PdbParseError, inspect_pdb
from md_agent.research import build_research_draft
from md_agent.schemas.core import ContractModel, Sha256, Text
from md_agent.schemas.job import JobState


class InspectionRequest(ContractModel):
    path: Annotated[str, StringConstraints(min_length=1, max_length=1024)]


class ResearchDraftRequest(ContractModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]
    study_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    pdb_path: Annotated[str, StringConstraints(min_length=1, max_length=1024)] | None = None


class StoredJobRequest(ContractModel):
    job_id: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")]


class StoredJobRecord(ContractModel):
    id: Text
    state: JobState
    plan_hash: Sha256
    created_at: AwareDatetime
    updated_at: AwareDatetime
    exit_code: int | None
    reason: str | None
    observation: Literal["stored_snapshot_not_live_poll"] = "stored_snapshot_not_live_poll"
    scientific_validation: Literal["NOT_RUN"] = "NOT_RUN"


class InterfaceError(ContractModel):
    code: Literal["INVALID_REQUEST", "PATH_OUTSIDE_WORKSPACE", "FILE_NOT_FOUND", "INVALID_FILE",
                  "FILE_TOO_LARGE", "PDB_PARSE_ERROR", "READ_FAILED", "JOB_NOT_FOUND",
                  "JOB_STORE_UNAVAILABLE", "DEPENDENCY_UNAVAILABLE", "INTERNAL_ERROR"]
    message: Text
    retryable: bool = False


class InterfaceResponse(ContractModel):
    schema_version: Literal["0.1"] = "0.1"
    operation: Literal["inspect_pdb", "research_draft", "stored_job", "startup"]
    success: bool
    result: dict[str, Any] | None = None
    error: InterfaceError | None = None

    @model_validator(mode="after")
    def consistent_result(self) -> Self:
        if self.success != (self.result is not None and self.error is None):
            raise ValueError("成功响应必须有结果且无错误")
        if not self.success and (self.error is None or self.result is not None):
            raise ValueError("失败响应必须有错误且无结果")
        return self


class InterfaceFailure(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def failure(operation: str, code: str, message: str) -> InterfaceResponse:
    return InterfaceResponse(operation=operation, success=False,
                             error=InterfaceError(code=code, message=message))


class InterfaceService:
    """工作区由启动者设定；请求只能读取其内相对路径。"""

    def __init__(self, workspace: str | Path, *, job_database: str | None = None,
                 max_pdb_bytes: int = 20 * 1024 * 1024):
        self.workspace = Path(workspace).resolve(strict=True)
        if not self.workspace.is_dir():
            raise ValueError("workspace 必须为目录")
        if isinstance(max_pdb_bytes, bool) or not isinstance(max_pdb_bytes, int) or max_pdb_bytes <= 0:
            raise ValueError("max_pdb_bytes 必须为正整数")
        self.max_pdb_bytes = max_pdb_bytes
        self.job_database = self._input_path(job_database) if job_database is not None else None

    def _input_path(self, value: str) -> Path:
        if (not isinstance(value, str) or not value or "\x00" in value or "\\" in value
                or ":" in value or PurePosixPath(value).is_absolute()
                or PureWindowsPath(value).drive or any(part in ("", ".", "..") for part in value.split("/"))):
            raise InterfaceFailure("PATH_OUTSIDE_WORKSPACE", "仅接受工作区内的普通相对路径")
        candidate = self.workspace / value
        try:
            resolved = candidate.resolve(strict=True)
        except (FileNotFoundError, OSError, RuntimeError) as error:
            raise InterfaceFailure("FILE_NOT_FOUND", "输入路径不存在或无法解析") from error
        if not resolved.is_relative_to(self.workspace):
            raise InterfaceFailure("PATH_OUTSIDE_WORKSPACE", "路径或符号链接越出工作区")
        if not resolved.is_file():
            raise InterfaceFailure("INVALID_FILE", "输入必须是普通文件")
        return resolved

    def _inspection(self, path: str):
        source = self._input_path(path)
        if source.suffix.lower() != ".pdb":
            raise InterfaceFailure("INVALID_FILE", "本入口只接受 .pdb 文件")
        if source.stat().st_size > self.max_pdb_bytes:
            raise InterfaceFailure("FILE_TOO_LARGE", "PDB 超过服务端大小限制")
        return inspect_pdb(source)

    def execute(self, operation: str, payload: Any) -> InterfaceResponse:
        """允许列表路由；未暴露批准、shell、提交或修改数据库。"""
        try:
            if operation == "inspect_pdb":
                request = InspectionRequest.model_validate(payload)
                result = self._inspection(request.path).model_dump(mode="json")
            elif operation == "research_draft":
                request = ResearchDraftRequest.model_validate(payload)
                inspection = self._inspection(request.pdb_path) if request.pdb_path else None
                result = build_research_draft(request.text, request.study_id, inspection).model_dump(mode="json")
            elif operation == "stored_job":
                request = StoredJobRequest.model_validate(payload)
                result = self._stored_job(request.job_id)
            else:
                return failure("startup", "INVALID_REQUEST", "未知操作；只支持结构检查、研究草案与已配置任务快照")
            return InterfaceResponse(operation=operation, success=True, result=result)
        except ValidationError:
            return failure(operation, "INVALID_REQUEST", "请求不符合严格 schema，字段/类型/长度或未知键无效")
        except InterfaceFailure as error:
            return failure(operation, error.code, str(error))
        except PdbParseError as error:
            return failure(operation, "PDB_PARSE_ERROR", str(error))
        except (OSError, UnicodeError):
            return failure(operation, "READ_FAILED", "输入文件读取失败")
        except ValueError:
            return failure(operation, "INVALID_REQUEST", "输入无法构建研究草案")

    def _stored_job(self, job_id: str) -> dict[str, Any]:
        if self.job_database is None:
            raise InterfaceFailure("JOB_STORE_UNAVAILABLE", "服务端未配置任务数据库")
        try:
            # 只读连接；不调用会更新状态的 backend.poll，也不创建数据库。
            with closing(sqlite3.connect(self.job_database.as_uri() + "?mode=ro", uri=True, timeout=2)) as connection:
                connection.row_factory = sqlite3.Row
                row = connection.execute(
                    "SELECT id,state,plan_hash,created_at,updated_at,exit_code,reason FROM jobs WHERE id=?",
                    (job_id,),
                ).fetchone()
        except sqlite3.Error as error:
            raise InterfaceFailure("JOB_STORE_UNAVAILABLE", "任务数据库不可读或 schema 不兼容") from error
        if row is None:
            raise InterfaceFailure("JOB_NOT_FOUND", "未找到该持久任务 ID")
        try:
            record = StoredJobRecord.model_validate_json(json.dumps(dict(row)))
        except ValidationError as error:
            raise InterfaceFailure("JOB_STORE_UNAVAILABLE", "已存任务记录不符合 schema") from error
        return record.model_dump(mode="json")
