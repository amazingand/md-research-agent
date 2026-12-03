"""串行持久累计资源准入；执行阶段计划由受信编排器构造。"""
from datetime import datetime, timezone
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time
from md_agent.compute import LocalBackend
from md_agent.schemas.job import ExecutionPlan
from .contracts import DemoAuthorization


class BudgetedExecutor:
    """计量为分配核数/GPU数乘任务elapsed，不是OS进程CPU利用率。"""

    def __init__(self, backend: LocalBackend, authorization: DemoAuthorization):
        self.backend = backend
        self.authorization = DemoAuthorization.model_validate(authorization)
        if Path(self.authorization.workspace_absolute).resolve() != backend.root:
            raise ValueError("批准绑定另一工作区，不能拆分或重置累计预算")
        self.path = backend.root / "demo-budget.sqlite"
        with self._db() as db:
            db.executescript("CREATE TABLE IF NOT EXISTS stages (stage TEXT PRIMARY KEY, plan_hash TEXT, job_id TEXT,"
                             "cpu REAL, gpu REAL, state TEXT); CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);")
            existing = db.execute("SELECT value FROM meta WHERE key='authorization'").fetchone()
            bound = self.authorization.model_dump_json()
            if not existing and self.authorization.previous_authorization_id is not None:
                raise ValueError("续期必须使用已有账本，不能新建空账本")
            if existing:
                previous = DemoAuthorization.model_validate_json(existing[0])
                if previous != self.authorization:
                    current = self.authorization
                    if (current.previous_authorization_id != previous.authorization_id
                            or current.authorization_id == previous.authorization_id):
                        raise ValueError("工作区已绑定另一批准；续期必须显式引用前批准")
                    if (current.workspace_absolute != previous.workspace_absolute
                            or current.candidate_sha256 != previous.candidate_sha256
                            or current.manifest_sha256 != previous.manifest_sha256):
                        raise ValueError("续期不能改变工作区或候选")
                    now = datetime.now(timezone.utc)
                    if not current.approved_at <= now < current.expires_at or current.approved_at < previous.approved_at:
                        raise ValueError("续期批准未生效、过期或早于前批准")
                    if db.execute("SELECT COUNT(*) FROM stages WHERE state!='settled'").fetchone()[0]:
                        raise ValueError("存在未结算阶段，不能续期")
                    db.execute("INSERT INTO meta VALUES(?,?)", (f"authorization-history:{previous.authorization_id}", existing[0]))
                    db.execute("UPDATE meta SET value=? WHERE key='authorization'", (bound,))
            db.execute("INSERT OR IGNORE INTO meta VALUES('authorization',?)", (bound,))
            db.execute("INSERT OR IGNORE INTO meta VALUES('started',?)", (datetime.now(timezone.utc).isoformat(),))

    def _bytes(self):
        return sum(file.stat().st_size for file in self.backend.root.rglob("*") if file.is_file())

    @contextmanager
    def _db(self):
        connection = sqlite3.connect(self.path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def usage(self) -> dict:
        with self._db() as db:
            cpu, gpu = db.execute("SELECT COALESCE(SUM(cpu),0),COALESCE(SUM(gpu),0) FROM stages").fetchone()
            started = datetime.fromisoformat(db.execute("SELECT value FROM meta WHERE key='started'").fetchone()[0])
        return {"cpu_core_seconds_accounted_or_reserved": cpu, "gpu_seconds_accounted_or_reserved": gpu,
                "elapsed_seconds": (datetime.now(timezone.utc) - started).total_seconds(), "bytes": self._bytes()}

    def run(self, stage_id: str, plan: ExecutionPlan, *, production: bool = False, poll_seconds: float = 0.1):
        plan = ExecutionPlan.model_validate(plan)
        auth = self.authorization
        if not auth.approved_at <= datetime.now(timezone.utc) < auth.expires_at:
            raise ValueError("批准未生效或过期")
        if production and auth.scope != "short_demo":
            raise ValueError("批准范围不包含生产阶段")
        if (auth.scope == "preparation_validation" and plan.purpose == "scientific_protocol"
                and plan.program_id not in {"tleap", "convert"}):
            raise ValueError("当前准备入口的批准范围只允许tleap和convert；科学引擎阶段尚未集成")
        if plan.spec_sha256 != auth.candidate_sha256:
            raise ValueError("阶段计划不属于已批准候选")
        if (plan.resources.cpus > auth.max_cpus or plan.resources.gpus > auth.max_gpus
                or plan.resources.memory_gb > auth.max_memory_gb or plan.resources.estimated_cost_usd != 0):
            raise ValueError("单阶段资源超出批准")
        if poll_seconds <= 0 or poll_seconds > 1:
            raise ValueError("轮询间隔须为(0,1]秒")
        cpu = plan.resources.cpus * (plan.resources.walltime_seconds + 5)
        gpu = plan.resources.gpus * (plan.resources.walltime_seconds + 5)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT plan_hash,job_id,state FROM stages WHERE stage=?", (stage_id,)).fetchone()
            if row and row[0] != plan.content_sha256():
                raise ValueError("同阶段绑定不同计划")
            if not row:
                if db.execute("SELECT COUNT(*) FROM stages WHERE state!='settled'").fetchone()[0]:
                    raise ValueError("存在未结算阶段，先恢复或核对")
                used_cpu, used_gpu = db.execute("SELECT COALESCE(SUM(cpu),0),COALESCE(SUM(gpu),0) FROM stages").fetchone()
                started = datetime.fromisoformat(db.execute("SELECT value FROM meta WHERE key='started'").fetchone()[0])
                elapsed = (datetime.now(timezone.utc) - started).total_seconds()
                if (used_cpu + cpu > auth.max_cpu_core_seconds or used_gpu + gpu > auth.max_gpu_seconds
                        or elapsed + plan.resources.walltime_seconds + 5 > auth.max_elapsed_seconds
                        or self._bytes() >= auth.max_output_bytes):
                    raise ValueError("累计预算不足，禁止启动新阶段")
                db.execute("INSERT INTO stages VALUES(?,?,?,?,?,?)", (stage_id, plan.content_sha256(), None, cpu, gpu, "reserved"))
            job_id = row[1] if row else None
        if job_id is None:
            token = self.backend.approve(plan, auth.approver, plan.purpose,
                                         max(1, int((auth.expires_at - datetime.now(timezone.utc)).total_seconds())))
            snapshot = self.backend.submit(plan, token, f"demo:{auth.authorization_id}:{stage_id}")
            job_id = snapshot.job_id
            with self._db() as db:
                db.execute("UPDATE stages SET job_id=? WHERE stage=?", (job_id, stage_id))
        while True:
            snapshot = self.backend.poll(job_id)
            if snapshot.state == "UNKNOWN":
                raise RuntimeError("阶段状态未知，保留全部预留预算，不重提")
            if snapshot.state in {"SUCCEEDED", "FAILED", "CANCELLED"}:
                elapsed = max(0.0, (snapshot.updated_at - snapshot.created_at).total_seconds())
                with self._db() as db:
                    db.execute("UPDATE stages SET cpu=?,gpu=?,state='settled' WHERE stage=?",
                               (elapsed * plan.resources.cpus, elapsed * plan.resources.gpus, stage_id))
                if snapshot.state != "SUCCEEDED":
                    raise RuntimeError(f"阶段未成功：{snapshot.state}: {snapshot.reason}")
                usage = self.usage()
                if (usage["cpu_core_seconds_accounted_or_reserved"] > auth.max_cpu_core_seconds
                        or usage["gpu_seconds_accounted_or_reserved"] > auth.max_gpu_seconds
                        or usage["elapsed_seconds"] > auth.max_elapsed_seconds or usage["bytes"] > auth.max_output_bytes):
                    raise RuntimeError("阶段结束时已超预算；停止后续阶段并保留实际计量")
                return snapshot, self.backend.collect(job_id)
            usage = self.usage()
            if (usage["elapsed_seconds"] >= auth.max_elapsed_seconds or usage["bytes"] > auth.max_output_bytes
                    or datetime.now(timezone.utc) >= auth.expires_at):
                self.backend.cancel(job_id)
            time.sleep(poll_seconds)

    def save_usage(self, path: Path):
        path.write_text(json.dumps(self.usage(), indent=2), encoding="utf-8")
