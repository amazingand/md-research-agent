"""SQLite 持久本地后端；只接受受信注册程序和服务端批准记录。"""

from dataclasses import dataclass
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Callable
import uuid

from pydantic import ValidationError

from md_agent.schemas.core import ArtifactRef
from md_agent.schemas.job import ExecutionPlan, JobSnapshot, ResourceBudget


class BackendError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class TrustedProgram:
    """只能由受信服务配置；参数验证器不得由外部请求构造。"""

    executable: str
    fixed_args: tuple[str, ...]
    validate_arguments: Callable[[tuple[str, ...]], bool]


TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def inside(root: Path, relative: str) -> Path:
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise BackendError("PATH_OUTSIDE_WORKSPACE", relative)
    return target


class LocalBackend:
    def __init__(self, root: Path, database: Path, registry: dict[str, TrustedProgram],
                 budget: ResourceBudget, environment_id: str = "local"):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = Path(database).resolve()
        if not self.database.is_relative_to(self.root):
            raise BackendError("PATH_OUTSIDE_WORKSPACE", "数据库必须位于工作区")
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.registry = dict(registry)
        self.budget = ResourceBudget.model_validate(budget)
        self.environment_id = environment_id
        self._workers: dict[str, subprocess.Popen] = {}
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS authorizations (
                  id TEXT PRIMARY KEY, plan_hash TEXT NOT NULL, approver TEXT NOT NULL,
                  purpose TEXT NOT NULL, expires_at TEXT NOT NULL, program_hash TEXT NOT NULL,
                  revoked INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS jobs (
                  id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL, plan_hash TEXT NOT NULL,
                  plan_json TEXT NOT NULL, state TEXT NOT NULL, created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL, exit_code INTEGER, reason TEXT);
                CREATE TABLE IF NOT EXISTS events (
                  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, state TEXT NOT NULL,
                  timestamp TEXT NOT NULL, reason TEXT);
            """)

    @contextmanager
    def _db(self):
        connection = sqlite3.connect(self.database, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _program_hash(self, plan: ExecutionPlan) -> str:
        program = self.registry[plan.program_id]
        value = [str(Path(program.executable).resolve()), digest(Path(program.executable)), *program.fixed_args]
        return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _validate(self, plan: ExecutionPlan) -> tuple[ExecutionPlan, list[str]]:
        if not isinstance(plan, ExecutionPlan):
            raise BackendError("EXECUTABLE_PLAN_REQUIRED", "不可提交 NativeInputPlan 或任意字典")
        try:
            plan = ExecutionPlan.model_validate(plan)
        except ValidationError as error:
            raise BackendError("INVALID_PLAN", str(error)) from error
        if plan.environment_id != self.environment_id:
            raise BackendError("ENVIRONMENT_MISMATCH", "计划与后端环境不同")
        resources = plan.resources
        for value, limit in ((resources.cpus, self.budget.max_cpus), (resources.gpus, self.budget.max_gpus),
                             (resources.memory_gb, self.budget.max_memory_gb),
                             (resources.walltime_seconds, self.budget.max_walltime_seconds),
                             (resources.estimated_cost_usd, self.budget.max_cost_usd)):
            if value > limit:
                raise BackendError("RESOURCE_LIMIT", "计划资源超过配置预算")
        if resources.estimated_cost_usd != 0:
            raise BackendError("PAID_COMPUTE_UNSUPPORTED", "本后端不提供付费计算")
        program = self.registry.get(plan.program_id)
        if program is None:
            raise BackendError("PROGRAM_NOT_REGISTERED", plan.program_id)
        executable = Path(program.executable)
        if not executable.is_absolute() or not executable.is_file():
            raise BackendError("PROGRAM_UNAVAILABLE", "注册程序必须是实际绝对路径")
        if program.validate_arguments(plan.arguments) is not True:
            raise BackendError("ARGUMENTS_REJECTED", "参数未通过程序专用校验")
        return plan, [str(executable), *program.fixed_args, *plan.arguments]

    def approve(self, plan: ExecutionPlan, approver: str, purpose: str,
                valid_for_seconds: int = 3600) -> str:
        """受信管理员入口，不应作为无认证 MCP 工具暴露。"""
        plan, _ = self._validate(plan)
        if not approver.strip() or purpose != plan.purpose or valid_for_seconds <= 0:
            raise BackendError("INVALID_AUTHORIZATION", "批准主体、用途和有效期必须明确")
        authorization_id = str(uuid.uuid4())
        expires = (datetime.now(timezone.utc) + timedelta(seconds=valid_for_seconds)).isoformat()
        with self._db() as db:
            db.execute("INSERT INTO authorizations(id,plan_hash,approver,purpose,expires_at,program_hash) VALUES(?,?,?,?,?,?)",
                       (authorization_id, plan.content_sha256(), approver, purpose, expires, self._program_hash(plan)))
        return authorization_id

    def revoke(self, authorization_id: str) -> None:
        with self._db() as db:
            db.execute("UPDATE authorizations SET revoked=1 WHERE id=?", (authorization_id,))

    def _authorize(self, db: sqlite3.Connection, authorization_id: str, plan: ExecutionPlan) -> None:
        row = db.execute("SELECT * FROM authorizations WHERE id=?", (authorization_id,)).fetchone()
        if (row is None or row["revoked"] or row["plan_hash"] != plan.content_sha256()
                or row["purpose"] != plan.purpose
                or row["program_hash"] != self._program_hash(plan)
                or datetime.fromisoformat(row["expires_at"]) <= datetime.now(timezone.utc)):
            raise BackendError("APPROVAL_REQUIRED", "批准缺失、过期、撤销或计划已变更")

    def submit(self, plan: ExecutionPlan, authorization_id: str, idempotency_key: str) -> JobSnapshot:
        plan, argv = self._validate(plan)
        if not idempotency_key.strip():
            raise BackendError("INVALID_IDEMPOTENCY_KEY", "幂等键不能为空")
        plan_hash = plan.content_sha256()
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT id,plan_hash FROM jobs WHERE idempotency_key=?", (idempotency_key,)).fetchone()
            if existing:
                if existing["plan_hash"] != plan_hash:
                    raise BackendError("IDEMPOTENCY_CONFLICT", "同一幂等键绑定不同计划")
                job_id = existing["id"]
                duplicate = True
            else:
                self._authorize(db, authorization_id, plan)
                active = db.execute("SELECT plan_json FROM jobs WHERE state IN ('SUBMITTING','RUNNING','CANCEL_REQUESTED','UNKNOWN')").fetchall()
                resources = [ExecutionPlan.model_validate_json(row["plan_json"]).resources for row in active]
                for field, limit in (("cpus", self.budget.max_cpus), ("gpus", self.budget.max_gpus),
                                     ("memory_gb", self.budget.max_memory_gb)):
                    if sum(getattr(item, field) for item in resources) + getattr(plan.resources, field) > limit:
                        raise BackendError("RESOURCE_LIMIT", "活跃任务总资源超过配置预算；UNKNOWN 任务也占预算")
                job_id = str(uuid.uuid4())
                created = now()
                db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)",
                           (job_id, idempotency_key, plan_hash, plan.model_dump_json(), "SUBMITTING", created, created, None, None))
                db.execute("INSERT INTO events(job_id,state,timestamp) VALUES(?,?,?)", (job_id, "SUBMITTING", created))
                duplicate = False
        if duplicate:
            return self.poll(job_id)
        directory = inside(self.root, f"jobs/{job_id}")
        try:
            directory.mkdir(parents=True, exist_ok=False)
            control = directory / "_control"
            control.mkdir()
            for item in plan.inputs:
                source = inside(self.root, item.source)
                destination = inside(directory, item.destination)
                if not source.is_file() or digest(source) != item.sha256:
                    raise BackendError("INPUT_MISMATCH", item.source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                if digest(destination) != item.sha256:
                    raise BackendError("INPUT_MISMATCH", item.destination)
            request = {"job_id": job_id, "argv": argv, "walltime_seconds": plan.resources.walltime_seconds}
            (control / "request.json").write_text(json.dumps(request), encoding="utf-8")
        except (OSError, BackendError) as error:
            self._transition(job_id, "FAILED", reason=str(error))
            return self._snapshot(job_id)
        try:
            self._launch_worker(control)
        except Exception as error:
            self._transition(job_id, "UNKNOWN", reason=f"SUBMISSION_UNCERTAIN: {type(error).__name__}")
        return self.poll(job_id)

    def _launch_worker(self, control: Path) -> None:
        with (control / "worker.log").open("wb") as log:
            self._workers[control.parent.name] = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name("_runner.py")), str(control)],
                cwd=control.parent, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                shell=False, close_fds=True)

    def _row(self, job_id: str) -> sqlite3.Row:
        with self._db() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise BackendError("JOB_NOT_FOUND", job_id)
        return row

    def _transition(self, job_id: str, state: str, exit_code: int | None = None, reason: str | None = None) -> None:
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone()
            if old is None or old["state"] in TERMINAL or old["state"] == state:
                return
            if old["state"] == "CANCEL_REQUESTED" and state == "RUNNING":
                return
            stamp = now()
            db.execute("UPDATE jobs SET state=?,updated_at=?,exit_code=?,reason=? WHERE id=?",
                       (state, stamp, exit_code, reason, job_id))
            db.execute("INSERT INTO events(job_id,state,timestamp,reason) VALUES(?,?,?,?)", (job_id, state, stamp, reason))

    def _snapshot(self, job_id: str) -> JobSnapshot:
        row = self._row(job_id)
        plan = ExecutionPlan.model_validate_json(row["plan_json"])
        return JobSnapshot(job_id=job_id, state=row["state"], plan_sha256=row["plan_hash"],
                           program_id=plan.program_id, created_at=datetime.fromisoformat(row["created_at"]),
                           updated_at=datetime.fromisoformat(row["updated_at"]), exit_code=row["exit_code"],
                           reason=row["reason"], work_directory=str(inside(self.root, f"jobs/{job_id}")))

    def poll(self, job_id: str) -> JobSnapshot:
        row = self._row(job_id)
        directory = inside(self.root, f"jobs/{job_id}")
        control = directory / "_control"
        finished = control / "finished.json"
        if row["state"] in TERMINAL:
            worker = self._workers.pop(job_id, None)
            if worker is not None:
                worker.wait(timeout=3)
            return self._snapshot(job_id)
        if finished.is_file():
            worker = self._workers.pop(job_id, None)
            if worker is not None:
                worker.wait(timeout=3)
            try:
                result = json.loads(finished.read_text(encoding="utf-8"))
                if result["job_id"] != job_id or type(result["exit_code"]) is not int or type(result["cancelled"]) is not bool:
                    raise ValueError("worker result identity/type mismatch")
                if result["cancelled"]:
                    self._transition(job_id, "CANCELLED", result["exit_code"], result["reason"])
                elif result["exit_code"] != 0 or result["reason"]:
                    self._transition(job_id, "FAILED", result["exit_code"], result["reason"] or "PROCESS_FAILED")
                else:
                    artifacts = self._artifacts(job_id)
                    manifest = control / "artifacts.tmp"
                    manifest.write_text(json.dumps([item.model_dump(mode="json") for item in artifacts]), encoding="utf-8")
                    manifest.replace(control / "artifacts.json")
                    self._transition(job_id, "SUCCEEDED", 0)
            except (OSError, ValueError, KeyError, BackendError) as error:
                self._transition(job_id, "FAILED", reason=f"RESULT_INVALID: {error}")
        else:
            heartbeat = control / "heartbeat.json"
            age = time.time() - (heartbeat.stat().st_mtime if heartbeat.exists()
                                 else datetime.fromisoformat(row["created_at"]).timestamp())
            if age > 10:
                self._transition(job_id, "UNKNOWN", reason="WORKER_HEARTBEAT_MISSING")
            elif (control / "started.json").exists():
                self._transition(job_id, "RUNNING")
        return self._snapshot(job_id)

    def cancel(self, job_id: str) -> JobSnapshot:
        snapshot = self.poll(job_id)
        if snapshot.state in TERMINAL:
            return snapshot
        control = inside(self.root, f"jobs/{job_id}/_control")
        if not control.is_dir():
            raise BackendError("JOB_STATE_UNKNOWN", "不能定位 worker 控制目录")
        (control / "cancel.request").touch(exist_ok=True)
        self._transition(job_id, "CANCEL_REQUESTED", reason="CANCEL_REQUESTED")
        return self._snapshot(job_id)

    def _artifacts(self, job_id: str) -> tuple[ArtifactRef, ...]:
        row = self._row(job_id)
        plan = ExecutionPlan.model_validate_json(row["plan_json"])
        directory = inside(self.root, f"jobs/{job_id}")
        artifacts = []
        for output in plan.outputs:
            path = inside(directory, output.path)
            if not path.is_file() or path.stat().st_size < output.min_size_bytes:
                raise BackendError("OUTPUT_MISSING", output.path)
            sha256 = digest(path)
            if output.expected_sha256 is not None and sha256 != output.expected_sha256:
                raise BackendError("OUTPUT_HASH_MISMATCH", output.path)
            artifacts.append(ArtifactRef(artifact_id=f"{job_id}:{output.path}", environment_id=plan.environment_id,
                                         uri=path.as_uri(), sha256=sha256, size_bytes=path.stat().st_size,
                                         media_type=output.media_type, role=output.role, producer_job_id=job_id))
        return tuple(artifacts)

    def collect(self, job_id: str) -> tuple[ArtifactRef, ...]:
        if self.poll(job_id).state != "SUCCEEDED":
            raise BackendError("JOB_NOT_SUCCEEDED", "只收集已成功任务的期望产物")
        current = self._artifacts(job_id)
        manifest = inside(self.root, f"jobs/{job_id}/_control/artifacts.json")
        try:
            recorded = tuple(ArtifactRef.model_validate_json(json.dumps(value))
                             for value in json.loads(manifest.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as error:
            raise BackendError("ARTIFACT_MANIFEST_INVALID", str(error)) from error
        if current != recorded:
            raise BackendError("ARTIFACT_CHANGED", "产物与成功时保存的摘要不一致")
        return current

    def events(self, job_id: str) -> tuple[dict, ...]:
        self._row(job_id)
        with self._db() as db:
            return tuple(dict(row) for row in db.execute("SELECT state,timestamp,reason FROM events WHERE job_id=? ORDER BY id", (job_id,)))
