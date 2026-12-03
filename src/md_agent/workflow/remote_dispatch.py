"""SSH按需工作台入口：固定动作、持久状态和断线恢复，不提供常驻服务。"""

from __future__ import annotations
import argparse
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
from pydantic import Field
from md_agent.schemas.core import ContractModel, Text
from md_agent.workflow.contracts import DemoAuthorization, digest


class PlanRequest(ContractModel):
    project: Text
    output: Text
    question: Text
    study_id: Text


class RunRequest(ContractModel):
    run_id: Text = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
    project: Text
    study_dir: Text
    work_dir: Text
    authorization: Text
    programs_json: Text
    prepared_json: Text | None = None
    walltime_seconds: int = Field(default=1200, ge=1, le=86400)
    output: Text | None = None
    cpus: int = Field(default=1, ge=1, le=4)
    memory_gb: float = Field(default=4.0, gt=0)
    gpu_device: Text | None = Field(default=None, pattern=r"^GPU-[0-9a-fA-F-]+$")
    stop_after_first_nvt: bool = False


class LookupRequest(ContractModel):
    run_id: Text = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


class LogsRequest(LookupRequest):
    tail_lines: int = Field(default=80, ge=1, le=500)


TERMINAL = {"SUCCEEDED", "CHECKPOINT", "FAILED", "CANCELLED"}


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def runtime_environment(root: Path, project: Path) -> dict[str, str]:
    """用户限定workspace后，运行缓存和临时文件也留在独立根内。"""
    env = os.environ.copy()
    locations = {"TMPDIR": "tmp", "XDG_CACHE_HOME": "cache", "MPLCONFIGDIR": "cache/matplotlib",
                 "CUDA_CACHE_PATH": "cache/cuda", "PIP_CACHE_DIR": "cache/pip"}
    for key, relative in locations.items():
        path = root / relative
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update(PYTHONPATH=str(project / "src"), PYTHONDONTWRITEBYTECODE="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def bounded(root: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("远端路径必须为显式绝对路径")
    path = path.resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("路径必须位于独立root内")
    return path


def directory(root: Path, run_id: str) -> Path:
    return bounded(root, str(root / ".remote-runs" / LookupRequest(run_id=run_id).run_id))


def validate_paths(root: Path, request: RunRequest) -> dict[str, Path]:
    values = request.model_dump(exclude_none=True)
    names = ("project", "study_dir", "work_dir", "authorization", "programs_json", "prepared_json", "output")
    return {n: bounded(root, values[n]) for n in names if n in values}


def binding(root: Path, request: RunRequest) -> tuple[dict, str]:
    paths = validate_paths(root, request)
    inputs = {n: digest(paths[n]) for n in ("authorization", "programs_json", "prepared_json") if n in paths}
    inputs["study"] = digest(paths["study_dir"] / "study.json")
    value = {"request": request.model_dump(mode="json"), "input_sha256": inputs}
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return value, hashlib.sha256(encoded).hexdigest()


def command(request: RunRequest) -> list[str]:
    args = [sys.executable, "-m", "md_agent", "workbench", "run"]
    for key in (
        "project",
        "study_dir",
        "work_dir",
        "authorization",
        "programs_json",
        "prepared_json",
        "output",
        "walltime_seconds",
        "cpus",
        "memory_gb",
        "gpu_device",
    ):
        value = getattr(request, key)
        if value is not None:
            args.extend(["--" + key.replace("_", "-"), str(value)])
    if request.stop_after_first_nvt:
        args.append("--stop-after-first-nvt")
    return args


def status(root: Path, run_id: str) -> dict:
    folder = directory(root, run_id)
    record = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    result = {"run_id": run_id, "request_sha256": record["request_sha256"], "control_directory": str(folder)}
    finished = folder / "result.json"
    if finished.is_file():
        return result | json.loads(finished.read_text(encoding="utf-8"))
    heartbeat = folder / "heartbeat.json"
    age = time.time() - (heartbeat.stat().st_mtime if heartbeat.exists() else (folder / "request.json").stat().st_mtime)
    if age > 30:
        return result | {"state": "UNKNOWN", "reason": "WORKER_HEARTBEAT_MISSING", "automatic_resubmission": False}
    state = (
        "CANCEL_REQUESTED"
        if (folder / "cancel.request").exists()
        else "RUNNING"
        if heartbeat.exists()
        else "SUBMITTING"
    )
    return result | {"state": state}


def claim_workspace(root: Path, request: RunRequest) -> None:
    with closing(sqlite3.connect(root / ".remote-runs" / "workspaces.sqlite", timeout=10)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS owners (workspace TEXT PRIMARY KEY, run_id TEXT NOT NULL)")
        db.execute("BEGIN IMMEDIATE")
        workspace = str(Path(request.work_dir).resolve())
        row = db.execute("SELECT run_id FROM owners WHERE workspace=?", (workspace,)).fetchone()
        if row:
            try:
                state = status(root, row[0])["state"]
            except (ValueError, OSError, KeyError):
                state = "UNKNOWN"
            if state not in TERMINAL:
                raise ValueError("同一远端workspace已有活动或未知任务，禁止并发提交")
        db.execute("INSERT OR REPLACE INTO owners VALUES(?,?)", (workspace, request.run_id))


def start(root: Path, request: RunRequest) -> dict:
    value, request_hash = binding(root, request)
    folder = directory(root, request.run_id)
    if folder.exists():
        existing = folder / "request.json"
        if not existing.is_file():
            return {
                "run_id": request.run_id,
                "state": "UNKNOWN",
                "reason": "SUBMISSION_RECORD_INCOMPLETE",
                "automatic_resubmission": False,
            }
        previous = json.loads(existing.read_text(encoding="utf-8"))
        if previous["request_sha256"] != request_hash:
            raise ValueError("同run_id绑定不同请求或输入，禁止覆盖重提")
        return status(root, request.run_id) | {"reused": True}
    paths = validate_paths(root, request)
    auth = DemoAuthorization.model_validate_json(paths["authorization"].read_text(encoding="utf-8-sig"))
    protocol = paths["project"] / "examples/peptide_demo/protocol"
    auth.validate_current(protocol / "manifest.json", protocol / "candidate_parameters.json")
    if auth.scope != "short_demo" or Path(auth.workspace_absolute).resolve() != paths["work_dir"]:
        raise ValueError("授权未绑定当前远端工作区和完整Demo范围")
    if (
        request.cpus > auth.max_cpus
        or request.memory_gb > auth.max_memory_gb
        or bool(request.gpu_device) > auth.max_gpus
    ):
        raise ValueError("资源请求超出批准")
    folder.parent.mkdir(parents=True, exist_ok=True)
    claim_workspace(root, request)
    try:
        folder.mkdir()
    except FileExistsError:
        return start(root, request)
    write_json(folder / "request.json", value | {"request_sha256": request_hash, "created_at": stamp()})
    try:
        with (folder / "worker.log").open("ab") as stream:
            env = runtime_environment(root, paths["project"])
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "_worker",
                    "--root",
                    str(root),
                    "--run-id",
                    request.run_id,
                ],
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=stream,
                cwd=paths["project"],
                env=env,
                start_new_session=True,
                close_fds=True,
            )
        write_json(folder / "launch.json", {"worker_pid": process.pid, "created_at": stamp()})
    except OSError as error:
        write_json(
            folder / "result.json",
            {
                "state": "UNKNOWN",
                "reason": f"SUBMISSION_UNCERTAIN: {error}",
                "automatic_resubmission": False,
                "finished_at": stamp(),
            },
        )
    return status(root, request.run_id) | {"reused": False}


def active_controls(work: Path) -> list[tuple[str, Path]]:
    database = work / "jobs.sqlite"
    if not database.is_file():
        return []
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT id FROM jobs WHERE state IN ('SUBMITTING','RUNNING','CANCEL_REQUESTED','UNKNOWN')"
        ).fetchall()
    result = []
    for (job_id,) in rows:
        if not re.fullmatch(r"[0-9a-f-]{36}", job_id):
            raise ValueError("后端任务ID无效")
        control = (work / "jobs" / job_id / "_control").resolve()
        if not control.is_relative_to(work.resolve()):
            raise ValueError("任务控制目录越界")
        result.append((job_id, control))
    return result


def stop_controller(process: subprocess.Popen, work: Path) -> dict:
    # 只停编排进程；backend worker继续处理cancel.request并结束独立引擎进程组。
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)
    controls = active_controls(work)
    for _, control in controls:
        if not control.is_dir():
            return {"state": "UNKNOWN", "reason": "BACKEND_CONTROL_MISSING", "budget_reservations_preserved": True}
        (control / "cancel.request").touch(exist_ok=True)
    deadline = time.monotonic() + 10
    while True:
        pending = []
        for job_id, control in controls:
            finished = control / "finished.json"
            if not finished.is_file():
                pending.append(job_id)
                continue
            data = json.loads(finished.read_text(encoding="utf-8"))
            if data.get("job_id") != job_id or type(data.get("exit_code")) is not int:
                raise ValueError("取消后的backend结果不匹配")
        if not pending:
            return {
                "state": "CANCELLED",
                "reason": "CONTROLLER_AND_BACKEND_PROCESSES_FINISHED",
                "budget_reservations_preserved": True,
            }
        if time.monotonic() >= deadline:
            return {
                "state": "UNKNOWN",
                "reason": "BACKEND_CANCELLATION_UNCONFIRMED",
                "pending_jobs": pending,
                "budget_reservations_preserved": True,
            }
        time.sleep(0.1)


def archive_manifest(root: Path, request: RunRequest, folder: Path) -> Path:
    paths = validate_paths(root, request)
    candidates = [paths["work_dir"], paths["study_dir"]]
    if "output" in paths:
        candidates.append(paths["output"])
    files = {}
    for location in candidates:
        for file in location.rglob("*"):
            if file.is_symlink():
                raise ValueError("不归档符号链接")
            if file.is_file():
                bounded(root, str(file))
                relative = file.relative_to(root).as_posix()
                files[relative] = {"path": relative, "sha256": digest(file), "size_bytes": file.stat().st_size}
    destination = folder / "artifact-manifest.json"
    write_json(destination, {"run_id": request.run_id, "files": [files[key] for key in sorted(files)]})
    return destination


def tail(path: Path, lines: int) -> str:
    with path.open(encoding="utf-8", errors="replace") as stream:
        return "".join(deque(stream, maxlen=lines))[-65536:]


def backend_logs(root: Path, folder: Path, lines: int) -> list[dict]:
    record = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    request = RunRequest.model_validate(record["request"])
    work = bounded(root, request.work_dir)
    database = bounded(root, str(work / "jobs.sqlite"))
    if not database.is_file():
        return []
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT id,state FROM jobs ORDER BY created_at DESC LIMIT 3").fetchall()
    results = []
    for job_id, state in rows:
        if not re.fullmatch(r"[0-9a-f-]{36}", job_id):
            raise ValueError("后端任务ID无效")
        item = {"job_id": job_id, "state": state, "logs": {}}
        for name in ("_control/stdout.log", "_control/stderr.log", "md.log"):
            file = bounded(work, str(work / "jobs" / job_id / name))
            if file.is_file():
                item["logs"][name] = tail(file, lines)
        results.append(item)
    return results


def worker(root: Path, run_id: str) -> int:
    folder = directory(root, run_id)
    stored = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    request = RunRequest.model_validate(stored["request"])
    process = None
    result = {}
    try:
        _, current_hash = binding(root, request)
        if current_hash != stored["request_sha256"]:
            raise ValueError("启动前请求输入发生变化")
        if (folder / "cancel.request").exists():
            result = {"state": "CANCELLED", "reason": "CANCELLED_BEFORE_CONTROLLER_START"}
        else:
            env = runtime_environment(root, Path(request.project))
            with (folder / "stdout.log").open("wb") as stdout, (folder / "stderr.log").open("wb") as stderr:
                with (folder / "pip-list.txt").open("wb") as packages:
                    inventory = subprocess.run(
                        [sys.executable, "-m", "pip", "list", "--disable-pip-version-check"],
                        stdout=packages,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                if inventory.returncode:
                    raise RuntimeError("Python包清单读取失败，未启动工作台")
                process = subprocess.Popen(
                    command(request),
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    cwd=request.project,
                    env=env,
                    close_fds=True,
                )
                write_json(folder / "controller.json", {"pid": process.pid, "started_at": stamp()})
                while process.poll() is None:
                    write_json(folder / "heartbeat.json", {"timestamp": stamp(), "worker_pid": os.getpid()})
                    if (folder / "cancel.request").exists():
                        result = stop_controller(process, Path(request.work_dir))
                        break
                    time.sleep(0.2)
                if not result:
                    result = {"state": "FAILED", "exit_code": process.wait()}
                    if result["exit_code"] != 0:
                        cleanup = stop_controller(process, Path(request.work_dir))
                        result = cleanup | {
                            "state": "UNKNOWN" if cleanup["state"] == "UNKNOWN" else "FAILED",
                            "exit_code": process.returncode,
                        }
            if not result.get("reason") and result.get("exit_code") == 0:
                output = json.loads((folder / "stdout.log").read_text(encoding="utf-8"))
                expected = "WORKBENCH_CHECKPOINT" if request.stop_after_first_nvt else "WORKBENCH_COMPLETED"
                if output.get("status") != expected:
                    raise ValueError("工作台进程未返回预期交付状态")
                manifest = archive_manifest(root, request, folder)
                result = {
                    "state": "CHECKPOINT" if request.stop_after_first_nvt else "SUCCEEDED",
                    "exit_code": 0,
                    "workbench": output,
                    "artifact_manifest": str(manifest),
                    "artifact_manifest_sha256": digest(manifest),
                    "artifact_manifest_size_bytes": manifest.stat().st_size,
                }
    except Exception as error:
        if process is not None:
            result = stop_controller(process, Path(request.work_dir))
        if result.get("state") != "UNKNOWN":
            result = {"state": "FAILED"}
        result["reason"] = f"WORKER_ERROR: {type(error).__name__}: {error}"
    write_json(folder / "result.json", result | {"finished_at": stamp()})
    return 0


def dispatch(action: str, root: Path, payload: dict) -> dict:
    root = root.resolve()
    if root == Path(root.anchor):
        raise ValueError("root不能是文件系统根目录")
    if action == "plan":
        request = PlanRequest.model_validate(payload)
        from md_agent.interfaces.workbench import plan

        return plan(bounded(root, request.project), bounded(root, request.output), request.question, request.study_id)
    if action == "start":
        return start(root, RunRequest.model_validate(payload))
    if action == "logs":
        request = LogsRequest.model_validate(payload)
        folder = directory(root, request.run_id)
        result = status(root, request.run_id)
        for name in ("stdout.log", "stderr.log", "worker.log"):
            file = folder / name
            if file.is_file():
                result[name] = tail(bounded(root, str(file)), request.tail_lines)
        result["backend_jobs"] = backend_logs(root, folder, request.tail_lines)
        return result
    if action in {"status", "cancel"}:
        request = LookupRequest.model_validate(payload)
        result = status(root, request.run_id)
        if action == "cancel" and result["state"] not in TERMINAL:
            (directory(root, request.run_id) / "cancel.request").touch(exist_ok=True)
            return result | {"state": "CANCEL_REQUESTED"}
        return result
    raise ValueError("未知远端动作")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "start", "status", "logs", "cancel", "_worker"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    if args.action == "_worker":
        return worker(args.root.resolve(), LookupRequest(run_id=args.run_id).run_id)
    try:
        result = dispatch(args.action, args.root, json.load(sys.stdin))
    except (ValueError, OSError, RuntimeError, KeyError, sqlite3.Error) as error:
        print(json.dumps({"state": "FAILED", "error": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
