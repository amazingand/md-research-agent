"""有界固定参数版本探测，不启动科学计算。"""
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
from typing import Literal
from md_agent.schemas.core import ContractModel, Text


class EngineObservation(ContractModel):
    engine: Literal["amber", "gromacs"]
    executable: Text
    discovered: bool
    version: str | None
    verification_level: Literal["unavailable", "discovered", "version_probed"]
    returncode: int | None
    stdout: str
    stderr: str
    observed_at: datetime
    command: tuple[str, ...]
    scientific_validation: Literal["NOT_RUN"] = "NOT_RUN"


def probe_engine(engine: Literal["amber", "gromacs"], executable: str | Path, *, timeout_seconds: int = 10) -> EngineObservation:
    """路径须由受信配置给出；目录名称不作为版本证明。"""
    if engine not in ("amber", "gromacs"):
        raise ValueError("不支持的引擎")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or not 1 <= timeout_seconds <= 30:
        raise ValueError("探测超时须为1到30秒")
    path = Path(executable).expanduser().resolve()
    common = dict(engine=engine, executable=str(path), observed_at=datetime.now(timezone.utc))
    if not path.is_file():
        return EngineObservation(**common, command=(), discovered=False, version=None, verification_level="unavailable",
                                 returncode=None, stdout="", stderr="程序文件不存在")
    if engine == "amber":
        return EngineObservation(**common, command=(), discovered=True, version=None, verification_level="discovered",
                                 returncode=None, stdout="", stderr="精确AMBER程序版本未探测；帮助选项跨版本不稳定")
    command = (str(path), "--version")
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout_seconds, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return EngineObservation(**common, command=command, discovered=True, version=None, verification_level="discovered",
                                 returncode=None, stdout="", stderr=str(error))
    match = re.search(r"GROMACS version:\s*(\S+)", result.stdout + result.stderr)
    version = match.group(1) if match and result.returncode == 0 else None
    return EngineObservation(**common, command=command, discovered=True, version=version,
                             verification_level="version_probed" if version else "discovered",
                             returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
