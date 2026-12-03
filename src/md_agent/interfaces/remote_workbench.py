"""固定SSH工作台动作；连接身份和远端路径来自显式配置。"""
import argparse
import json
from pathlib import Path

from md_agent.compute.ssh_transport import OpenSSHTransport, SSHProfile, TransferFile
from md_agent.schemas.core import ContractModel


class TransferManifest(ContractModel):
    files: tuple[TransferFile, ...]


def execute(args) -> tuple[dict, int]:
    profile = SSHProfile.model_validate_json(args.profile.read_text(encoding="utf-8-sig"))
    transport = OpenSSHTransport(profile)
    if args.action in {"upload", "collect"}:
        manifest = TransferManifest.model_validate_json(args.manifest.read_text(encoding="utf-8-sig"))
        operation = transport.upload if args.action == "upload" else transport.download
        files = operation(args.local_root.resolve(), manifest.files)
        return {"status": "TRANSFER_COMPLETED", "action": args.action,
                "files": [item.model_dump(mode="json") for item in files]}, 0
    if args.action == "inspect":
        result = transport.inspect()
    else:
        request = json.loads(args.request.read_text(encoding="utf-8-sig"))
        if not isinstance(request, dict):
            raise ValueError("远端请求必须为JSON对象")
        result = transport.dispatch(args.action, request)
    response = {"status": "COMMAND_COMPLETED" if result.returncode == 0 else "FAILED",
                "action": args.action, "transport_exit_code": result.returncode,
                "timed_out": result.timed_out, "stdout": result.stdout, "stderr": result.stderr}
    if args.action != "inspect":
        try:
            response["remote_result"] = json.loads(result.stdout)
        except json.JSONDecodeError:
            # 原始输出保留，用于诊断远端Python/依赖/启动错误。
            if result.returncode == 0:
                response["status"] = "FAILED"
                response["error"] = "远端动作未返回JSON结果"
                return response, 1
    return response, result.returncode if result.returncode >= 0 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("inspect", help="只读读取主机身份、硬件、软件和负载")
    for name in ("plan", "start", "status", "logs", "cancel"):
        commands.add_parser(name).add_argument("--request", type=Path, required=True)
    for name in ("upload", "collect"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--local-root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        response, code = execute(args)
    except (ValueError, OSError, RuntimeError) as error:
        response, code = {"status": "FAILED", "action": args.action, "error": str(error)}, 1
    print(json.dumps(response, ensure_ascii=False, indent=2, allow_nan=False))
    return code
