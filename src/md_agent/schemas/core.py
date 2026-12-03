"""严格、不可变的数据契约；校验元数据，不验证文件内容或批准主体。"""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveFloat = Annotated[float, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]


class ContractModel(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True,
        allow_inf_nan=False, revalidate_instances="always", validate_default=True,
    )


class ArtifactRef(ContractModel):
    artifact_id: Text
    environment_id: Text
    uri: Text
    sha256: Sha256
    size_bytes: NonNegativeInt
    media_type: Text
    role: Text
    producer_job_id: Text | None = None


class TimePs(ContractModel):
    value: PositiveFloat
    unit: Literal["ps"]


class TemperatureK(ContractModel):
    value: PositiveFloat
    unit: Literal["K"]


class PressureBar(ContractModel):
    value: PositiveFloat
    unit: Literal["bar"]


class ApprovalRecord(ContractModel):
    """协议批准记录的形状；服务端真实性、撤销和有效期检查不在此模型内。"""

    approval_id: Text
    scope: Literal["protocol"]
    approver: Text
    approved_at: datetime
    expires_at: datetime | None = None
    spec_sha256: Sha256
    evidence: ArtifactRef

    @model_validator(mode="after")
    def check_times(self) -> Self:
        for value in (self.approved_at, self.expires_at):
            if value is not None and value.utcoffset() is None:
                raise ValueError("批准时间必须含时区")
        if self.expires_at is not None and self.expires_at <= self.approved_at:
            raise ValueError("批准有效期必须晚于批准时间")
        return self
