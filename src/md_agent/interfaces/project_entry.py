"""在用户选择的目录创建、打开及交接独立研究项目。"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile


DESCRIPTOR = "research-project.json"
NOTES = "PROJECT.md"


def _replace_text(path: Path, value: str) -> None:
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def project_state(root: Path) -> dict:
    with (root / DESCRIPTOR).open(encoding="utf-8") as stream:
        descriptor = json.load(stream)
    if not isinstance(descriptor, dict) or descriptor.get("format") != 1:
        raise ValueError(f"{DESCRIPTOR} 的项目格式无法识别")
    examples = descriptor.get("examples")
    if not isinstance(examples, list) or any(not isinstance(name, str) for name in examples):
        raise ValueError(f"{DESCRIPTOR} 的案例清单无效")
    text = (root / NOTES).read_text(encoding="utf-8")
    evidence = sorted(path.relative_to(root).as_posix() for path in (root / "work/custom-structures").glob(
        "*/manifest.json"
    ))
    return {"portable": True, "examples": examples, "notes": text, "revision": sha256(text.encode()).hexdigest(),
            "structure_records": evidence}


def save_notes(root: Path, text: str, revision: str) -> dict:
    current = project_state(root)
    if current["revision"] != revision:
        raise ValueError("交接记录已被修改，请先复制本次编辑，再刷新页面核对新版本")
    if not text.strip() or len(text) > 64 * 1024:
        raise ValueError("交接记录应为 1 至 65,536 个字符")
    _replace_text(root / NOTES, text)
    return project_state(root)


def create_project(source: Path, target: Path, question: str) -> Path:
    """恢复材料复制中断时，以原目录和同一研究问题重入。仅支持 Linux。"""
    import fcntl

    question = question.strip()
    if not 0 < len(question) <= 2000:
        raise ValueError("请提供 1 至 2,000 个字符的研究问题")
    source, target = source.resolve(), target.resolve()
    recovery = source / "recovery"
    guide = source / "RELEASE_GUIDE.md"
    if not guide.exists():
        guide = source / "README.md"
    for required in (source / "start.sh", guide):
        if not required.is_file():
            raise ValueError(f"缺少创建项目所需文件：{required}")
    if not recovery.is_dir() or not any(recovery.iterdir()):
        raise ValueError(f"缺少恢复材料：{recovery}")
    if target.is_relative_to(recovery):
        raise ValueError("研究目录必须位于 recovery/ 之外")
    target.mkdir(parents=True, exist_ok=True)
    lock = os.open(target, os.O_RDONLY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("该目录正在创建项目") from exc
        marker = target / (".creating-" + sha256(question.encode()).hexdigest())
        if (target / DESCRIPTOR).exists():
            raise ValueError(f"该目录已有项目，请从其 start.sh open 打开：{target}")
        if not marker.exists() and any(target.iterdir()):
            raise ValueError("请选择空目录；如创建曾被中断，请使用原目录和原研究问题继续")
        marker.touch(exist_ok=True)
        shutil.copytree(recovery, target / "recovery", dirs_exist_ok=True)
        shutil.copy2(source / "start.sh", target / "start.sh")
        shutil.copy2(guide, target / "RELEASE_GUIDE.md")
        for name in ("inputs", "results", "runs"):
            (target / name).mkdir(exist_ok=True)
        _replace_text(target / NOTES, f"# 研究项目\n\n## 研究问题\n\n{question}\n\n"
                      "## 当前进度\n\n项目已创建，等待研究输入。\n\n## 已有证据\n\n"
                      "请在此记录实际文件的项目相对路径及其验证结果。\n\n"
                      "## 下一步与待决事项\n\n导入起始结构，选定目标残基并审阅科学设置。\n")
        _replace_text(target / "README.md", _NEW_PROJECT_GUIDE)
        _replace_text(target / DESCRIPTOR, '{"format": 1, "examples": []}\n')
        marker.unlink()
    finally:
        os.close(lock)
    return target


_NEW_PROJECT_GUIDE = """# 独立研究项目

从本目录打开终端，使用随项目提供的启动和恢复材料。宿主与驱动要求、固定版本和恢复详情见 RELEASE_GUIDE.md。

```bash
bash ./start.sh status
bash ./start.sh open --port 8765
```

在浏览器打开 http://127.0.0.1:8765/。按 Ctrl+C 关闭服务。
接手时先阅读 PROJECT.md，其中保存研究问题、已有证据、进度和下一步待决事项。
可用文本编辑器或工作台的“项目交接”修改并保存。在“我的 PDB”导入 PDB、检查结构并生成待审批协议。
需要残基结构图时，运行 `bash ./start.sh restore-pymol`。在“我的 PDB”选择模型、链和目标后点击“生成 PyMOL 图解”，即可导出 PNG 和 PML。
工作台将导入和协议草案的清单保存在 work/custom-structures/，首页列出已保存的清单路径。
原始资料、分析结果和运行记录可分别放入 inputs/、results/ 和 runs/。

复制或移动整个目录后，在新路径再次执行相同命令。恢复和打开只准备本地工作台。
可用 `bash ./start.sh create '/新项目的目录' '研究问题'` 另建空项目。
创建中断时重复原来的 create 命令；当前项目已有的研究资料只属于当前目录。
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="包含启动器的项目目录")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="在指定目录创建空项目")
    create.add_argument("directory", type=Path)
    create.add_argument("question")
    commands.add_parser("status", help="列出研究问题、状态、证据和待决事项")
    open_cmd = commands.add_parser("open", help="打开此项目的本机工作台")
    open_cmd.add_argument("--port", type=int, default=8765)
    open_cmd.add_argument("--open-browser", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            target = create_project(args.project, args.directory, args.question)
            print(f"研究目录已创建：{target}\n进入该目录运行 bash ./start.sh open")
        else:
            state = project_state(args.project)
            if args.command == "status":
                print(state["notes"], end="\n")
                if state["structure_records"]:
                    print("已保存的结构与协议清单\n" + "\n".join(state["structure_records"]))
            else:
                from . import workbench_web
                options = ["--project", str(args.project.resolve()), "--port", str(args.port)]
                if args.open_browser:
                    options.append("--open-browser")
                return workbench_web.main(options)
    except (OSError, ValueError) as exc:
        print(f"无法{dict(create='创建', open='打开', status='读取')[args.command]}研究项目：{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
