"""本地受信 worker：独立保存结束状态，使管理进程重启后可恢复。

仅由 LocalBackend 调用；本文件不提供 MCP 或用户命令接口。
"""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    temporary.replace(path)


def stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=2)


def main(control: Path) -> int:
    request = json.loads((control / "request.json").read_text(encoding="utf-8"))
    process = None
    started = time.monotonic()
    reason = None
    cancelled = False
    try:
        with (control / "stdout.log").open("wb") as stdout, (control / "stderr.log").open("wb") as stderr:
            process = subprocess.Popen(request["argv"], cwd=control.parent, stdin=subprocess.DEVNULL,
                                       stdout=stdout, stderr=stderr, shell=False,
                                       start_new_session=(os.name == "posix"))
            atomic_json(control / "started.json", {"pid": process.pid, "worker_pid": os.getpid(),
                                                    "job_id": request["job_id"]})
            while process.poll() is None:
                atomic_json(control / "heartbeat.json", {"timestamp": time.time(), "job_id": request["job_id"]})
                if (control / "cancel.request").exists():
                    cancelled = True
                    reason = "CANCELLED_BY_REQUEST"
                    stop(process)
                    break
                if time.monotonic() - started >= request["walltime_seconds"]:
                    reason = "WALLTIME_EXCEEDED"
                    stop(process)
                    break
                time.sleep(0.1)
            exit_code = process.wait()
    except Exception as error:
        reason = f"WORKER_ERROR: {type(error).__name__}: {error}"
        if process is not None and process.poll() is None:
            stop(process)
        exit_code = -1
    atomic_json(control / "finished.json", {"job_id": request["job_id"], "exit_code": exit_code,
                                            "cancelled": cancelled, "reason": reason})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).resolve()))
