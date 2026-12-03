"""本地研究工作台：导入结构、生成草案、查看公开案例。"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import shutil
from threading import Lock
from urllib.parse import unquote, urlsplit
from uuid import uuid4
import webbrowser

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from md_agent.workflow.contracts import digest, inside
from .project_entry import DESCRIPTOR, project_state, save_notes
from .workbench import plan
from .custom_structure import CustomStructures, ImportStructure, StructureFigure, StructurePlan

EXAMPLE_FILES = {
    "structure.png": "模型 1 · 结构图",
    "render.pml": "结构图 · PyMOL 脚本",
    "rmsd_nm.png": "生产轨迹 · RMSD 图",
    "frames.csv": "三个重复的逐帧数据",
    "OBSERVATIONS.md": "观测结果与局限",
}


class PlanInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=2000)


class ProjectNotes(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    notes: str = Field(min_length=1, max_length=65536)
    revision: str = Field(pattern=r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Asset:
    path: Path
    sha256: str
    size_bytes: int
    attachment: bool = False

    def check(self) -> None:
        if self.path.stat().st_size != self.size_bytes or digest(self.path) != self.sha256:
            raise ValueError(f"文件摘要不符：{self.path.name}")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Workbench:
    def __init__(self, project: Path, example_results: Path | None = None):
        self.project = project.resolve()
        self.example_results = (example_results or self.project / "examples/1L2Y-results").resolve()
        self.custom = CustomStructures(self.project)
        self.notes_lock = Lock()

    def example_asset(self, filename: str) -> Asset | None:
        if filename not in EXAMPLE_FILES:
            return None
        listing = (self.example_results / "SHA256SUMS").read_text(encoding="utf-8")
        for line in listing.splitlines():
            fields = line.split(maxsplit=1)
            if len(fields) == 2 and fields[1] == filename:
                path = inside(self.example_results, filename)
                return Asset(path, fields[0], path.stat().st_size)
        raise ValueError(f"公开案例清单缺少 {filename}")

    def demo(self) -> dict:
        try:
            for filename in EXAMPLE_FILES:
                self.example_asset(filename).check()
        except (OSError, ValueError):
            return {"ready": False, "issues": ["公开示例未配置或其文件与清单不一致。"]}
        return {"ready": True, "documents": [
            {"label": label, "url": f"/files/example/{filename}"} for filename, label in EXAMPLE_FILES.items()
        ]}

    def draft(self, request: PlanInput) -> dict:
        study_id = "draft-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
        output = inside(self.project, f"work/workbench-drafts/{study_id}")
        result = plan(self.project, output, request.question.strip(), study_id)
        study = read_json(output / "study.json")
        inspection = read_json(output / "inspection.json")
        return {"status": result["status"], "study_id": study_id, "question": study["question"],
                "target_start": study["target_start"], "target_end": study["target_end"],
                "protocol_text": (output / "protocol.md").read_text(encoding="utf-8"),
                "output_directory": output.relative_to(self.project).as_posix(),
                "inspection": {key: inspection[key] for key in ("parseable", "atom_count", "issues")}}


def make_server(workbench: Workbench, port: int = 8765) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass  # 不把用户研究问题或请求正文写进服务日志。

        def permitted(self) -> bool:
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            return (self.headers.get("Host") in allowed and
                    self.headers.get("Origin", f"http://127.0.0.1:{self.server.server_port}")
                    in {f"http://{host}" for host in allowed})

        def send(self, code: int, data: bytes, content_type="application/json; charset=utf-8", *, attachment=None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if attachment:
                self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
            self.end_headers()
            self.wfile.write(data)

        def json_response(self, code: int, value: dict):
            self.send(code, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))

        def do_GET(self):
            if not self.permitted():
                self.json_response(403, {"error": "仅接受本机工作台页面的请求"})
                return
            route = unquote(urlsplit(self.path).path)
            if route == "/":
                self.send(200, (Path(__file__).parent / "workbench_static/index.html").read_bytes(),
                          "text/html; charset=utf-8")
            elif route == "/api/project":
                try:
                    state = project_state(workbench.project) if (workbench.project / DESCRIPTOR).exists() else {
                        "portable": False}
                    self.json_response(200, state)
                except (OSError, ValueError) as error:
                    self.json_response(409, {"error": str(error)})
            elif route == "/api/demo":
                value = workbench.demo()
                self.json_response(200 if value["ready"] else 503, value)
            elif route.startswith("/files/"):
                key = route[len("/files/"):]
                try:
                    if key.startswith("example/"):
                        asset = workbench.example_asset(key.removeprefix("example/"))
                    else:
                        descriptor = workbench.custom.asset(key)
                        asset = Asset(*descriptor) if descriptor else None
                except (OSError, ValueError, KeyError) as error:
                    self.json_response(409, {"error": str(error)})
                    return
                if asset is None:
                    self.json_response(404, {"error": "文件不在Demo展示清单中"})
                    return
                try:
                    asset.check()
                    with asset.path.open("rb") as stream:
                        self.send_response(200)
                        mime = mimetypes.guess_type(asset.path.name)[0] or "text/plain"
                        if asset.path.suffix in {".md", ".pml"}:
                            mime = "text/plain"
                        self.send_header("Content-Type", mime + ("; charset=utf-8" if mime.startswith("text/") else ""))
                        self.send_header("Content-Length", str(asset.size_bytes))
                        self.send_header("X-Content-Type-Options", "nosniff")
                        if asset.attachment:
                            self.send_header("Content-Disposition", f'attachment; filename="{asset.path.name}"')
                        self.end_headers()
                        shutil.copyfileobj(stream, self.wfile)
                except (OSError, ValueError) as error:
                    self.json_response(409, {"error": str(error)})
            else:
                self.json_response(404, {"error": "此入口只提供已有Demo和研究草案"})

        def do_POST(self):
            if not self.permitted():
                self.json_response(403, {"error": "拒绝非本机页面的写入请求"})
                return
            if self.path not in {"/api/project", "/api/plan", "/api/structures", "/api/structures/plan",
                                 "/api/structures/figure"}:
                self.json_response(404, {"error": "本入口不提供模拟提交或远端操作"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                limit = 8 * 1024 * 1024 if self.path == "/api/structures" else (
                    2 * 1024 * 1024 if self.path in {"/api/structures/plan", "/api/structures/figure"} else
                    400 * 1024 if self.path == "/api/project" else 8192)
                if not 0 < length <= limit or self.headers.get_content_type() != "application/json":
                    raise ValueError(f"请发送不超过{limit}字节的JSON；PDB原文件上限5MiB")
                body = self.rfile.read(length)
                if self.path == "/api/project":
                    notes = ProjectNotes.model_validate_json(body)
                    with workbench.notes_lock:
                        value = save_notes(workbench.project, notes.notes, notes.revision)
                elif self.path == "/api/structures":
                    value = workbench.custom.import_pdb(ImportStructure.model_validate_json(body))
                elif self.path == "/api/structures/plan":
                    value = workbench.custom.plan(StructurePlan.model_validate_json(body))
                elif self.path == "/api/structures/figure":
                    value = workbench.custom.figure(StructureFigure.model_validate_json(body))
                else:
                    value = workbench.draft(PlanInput.model_validate_json(body))
                self.json_response(200, value)
            except (ValidationError, ValueError, OSError, KeyError) as error:
                self.json_response(400, {"error": str(error)})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--example-results", type=Path, help="公开 1L2Y 结果及其 SHA256SUMS 所在目录")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args(argv)
    try:
        server = make_server(Workbench(args.project, args.example_results), args.port)
    except OSError as error:
        print(f"无法启动本地工作台：{error}。请检查端口占用，或使用 --port 指定另一端口。", flush=True)
        return 2
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"MD Research Agent 工作台：{url}\n仅本机；关闭此进程或按 Ctrl+C 停止。", flush=True)
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
