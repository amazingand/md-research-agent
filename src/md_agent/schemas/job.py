"""任务契约：可执行计划独立于不可执行的 NativeInputPlan。"""

import hashlib
import json
from datetime import datetime
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from .core import ContractModel, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt, Sha256, Text


def relative_path(value: str) -> str:
    """跨平台拒绝绝对路径、盘符、父目录和控制目录。"""
    path = PurePosixPath(value)
    if (not value or "\\" in value or ":" in value or path.is_absolute()
            or PureWindowsPath(value).drive or any(part in ("", ".", "..") for part in value.split("/"))
            or path.parts[0].casefold() == "_control"
            or any(part.endswith((".", " ")) or PureWindowsPath(part).is_reserved() for part in path.parts)):
        raise ValueError("路径必须是工作区内的普通相对路径")
    return value


class ResourceRequest(ContractModel):
    cpus: PositiveInt
    gpus: NonNegativeInt
    memory_gb: PositiveFloat
    walltime_seconds: PositiveInt
    estimated_cost_usd: NonNegativeFloat = 0.0


class ResourceBudget(ContractModel):
    max_cpus: PositiveInt
    max_gpus: NonNegativeInt
    max_memory_gb: PositiveFloat
    max_walltime_seconds: PositiveInt
    max_cost_usd: NonNegativeFloat = 0.0


class InputFile(ContractModel):
    source: Text
    destination: Text
    sha256: Sha256

    _paths = field_validator("source", "destination")(relative_path)


class ExpectedOutput(ContractModel):
    path: Text
    role: Text
    media_type: Text
    min_size_bytes: NonNegativeInt = 1
    expected_sha256: Sha256 | None = None

    _path = field_validator("path")(relative_path)


class ExecutionPlan(ContractModel):
    schema_version: Literal["0.1"] = "0.1"
    readiness: Literal["executable"] = "executable"
    purpose: Literal["engineering_validation", "scientific_protocol"]
    environment_id: Text
    program_id: Text
    arguments: tuple[str, ...]
    spec_sha256: Sha256
    inputs: tuple[InputFile, ...]
    outputs: Annotated[tuple[ExpectedOutput, ...], Field(min_length=1)]
    resources: ResourceRequest

    @model_validator(mode="after")
    def unique_paths(self) -> Self:
        # Windows 文件系统通常不区分大小写；跨平台采用保守唯一性。
        destinations = [item.destination.casefold() for item in self.inputs]
        outputs = [item.path.casefold() for item in self.outputs]
        if len(destinations) != len(set(destinations)) or len(outputs) != len(set(outputs)):
            raise ValueError("输入目标与输出路径分别必须唯一")
        if set(destinations) & set(outputs):
            raise ValueError("输出不能覆盖计划输入")
        if any("\x00" in arg for arg in self.arguments):
            raise ValueError("参数不能包含 NUL")
        return self

    def content_sha256(self) -> str:
        valid = type(self).model_validate(self)
        data = json.dumps(valid.model_dump(mode="json"), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


JobState = Literal["SUBMITTING", "RUNNING", "CANCEL_REQUESTED", "SUCCEEDED", "FAILED", "CANCELLED", "UNKNOWN"]


class JobSnapshot(ContractModel):
    job_id: Text
    state: JobState
    plan_sha256: Sha256
    program_id: Text
    created_at: datetime
    updated_at: datetime
    exit_code: int | None
    reason: str | None
    work_directory: Text
    scientific_validation: Literal["NOT_RUN"] = "NOT_RUN"
