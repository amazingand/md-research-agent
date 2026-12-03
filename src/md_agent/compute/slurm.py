"""SLURM 传输边界和原始状态映射。真实集群、提交与持久恢复尚未验证。"""

from dataclasses import dataclass
import re
from typing import Protocol

from .local import BackendError


class SlurmTransport(Protocol):
    """由部署层注入受信 transport，不接收用户 shell。"""

    def status(self, scheduler_job_id: str) -> tuple[str, int | None]: ...
    def cancel(self, scheduler_job_id: str) -> None: ...


@dataclass(frozen=True)
class SlurmObservation:
    scheduler_job_id: str
    raw_state: str
    state: str
    exit_code: int | None
    data_validation: str = "NOT_RUN"
    integration_verification: str = "NOT_RUN"


class SlurmInterface:
    """仅提供可测试的监控/取消接口；不冒充完整 SlurmBackend。"""

    def __init__(self, transport: SlurmTransport):
        self.transport = transport

    @staticmethod
    def _job_id(value: str) -> str:
        if not re.fullmatch(r"[1-9][0-9]*(?:_[0-9]+)?", value):
            raise BackendError("INVALID_SCHEDULER_ID", value)
        return value

    def poll(self, scheduler_job_id: str) -> SlurmObservation:
        job_id = self._job_id(scheduler_job_id)
        raw, exit_code = self.transport.status(job_id)
        normalized = raw.split()[0].rstrip("+") if raw else "UNKNOWN"
        state = {"PENDING": "QUEUED", "RUNNING": "RUNNING", "COMPLETING": "COLLECTING",
                 "COMPLETED": "PROCESS_COMPLETED", "CANCELLED": "CANCELLED", "FAILED": "FAILED",
                 "TIMEOUT": "FAILED", "OUT_OF_MEMORY": "FAILED", "NODE_FAIL": "FAILED"}.get(normalized, "UNKNOWN")
        if state == "PROCESS_COMPLETED" and exit_code not in (None, 0):
            state = "FAILED"
        return SlurmObservation(job_id, raw, state, exit_code)

    def cancel(self, scheduler_job_id: str) -> SlurmObservation:
        job_id = self._job_id(scheduler_job_id)
        self.transport.cancel(job_id)
        return SlurmObservation(job_id, "CANCEL_REQUESTED", "CANCEL_REQUESTED", None)
