"""有界诊断的额外原生输出；不修改批准候选及其生成器源码。"""
from typing import Annotated, Self
from pydantic import Field, model_validator
from .native import GromacsDynamics


class GromacsDiagnosticDynamics(GromacsDynamics):
    nstxout: Annotated[int, Field(ge=0)]
    nstvout: Annotated[int, Field(ge=0)]
    nstfout: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def diagnostic_output_periods(self) -> Self:
        if max(self.nstxout, self.nstvout, self.nstfout) > self.nsteps:
            raise ValueError("诊断输出周期不能超过阶段步数")
        return self
