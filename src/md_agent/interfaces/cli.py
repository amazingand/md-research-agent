"""JSON CLI：python -m md_agent --workspace ROOT inspect relative.pdb。"""

import argparse
import sys
from pathlib import Path

from .service import InterfaceFailure, InterfaceService, failure


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "workbench":
        from .workbench import main as workbench_main
        return workbench_main(arguments[1:])
    parser = Parser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--job-database", help="工作区内既存数据库相对路径，选填")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=Parser)
    workbench = commands.add_parser("workbench", help="GROMACS工作台：plan/run/status/analyze")
    workbench.add_argument("workbench_args", nargs=argparse.REMAINDER)
    inspect = commands.add_parser("inspect", help="只读 PDB 检查")
    inspect.add_argument("pdb")
    research = commands.add_parser("research", help="有限规则研究草案")
    research.add_argument("text")
    research.add_argument("--study-id", required=True)
    research.add_argument("--pdb")
    job = commands.add_parser("job", help="读取已配置数据库中的持久任务快照")
    job.add_argument("job_id")
    commands.add_parser("serve", help="启动 stdio MCP server，不启动网络监听")
    try:
        args = parser.parse_args(argv)
        if args.command == "workbench":
            from .workbench import main as workbench_main
            return workbench_main(args.workbench_args)
        service = InterfaceService(args.workspace, job_database=args.job_database)
        if args.command == "serve":
            try:
                from .mcp_server import create_server
                server = create_server(service)
            except ImportError:
                response = failure("startup", "DEPENDENCY_UNAVAILABLE", "MCP SDK 不可用；请使用已配置 MCP 依赖的环境")
                print(response.model_dump_json(), file=sys.stderr)
                return 2
            server.run(transport="stdio")
            return 0
        if args.command == "inspect":
            response = service.execute("inspect_pdb", {"path": args.pdb})
        elif args.command == "research":
            response = service.execute("research_draft", {"text": args.text, "study_id": args.study_id, "pdb_path": args.pdb})
        else:
            response = service.execute("stored_job", {"job_id": args.job_id})
    except InterfaceFailure as error:
        response = failure("startup", error.code, str(error))
    except (ValueError, OSError):
        response = failure("startup", "INVALID_REQUEST", "CLI 参数或 workspace 配置无效")
    print(response.model_dump_json())
    return 0 if response.success else 2
