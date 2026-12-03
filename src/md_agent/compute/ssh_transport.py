"""工作站OpenSSH边界：固定核查、工作流动作与显式文件清单。"""

from dataclasses import dataclass
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tempfile
from typing import Literal

from pydantic import Field, field_validator, model_validator

from md_agent.schemas.core import ContractModel, Sha256
from md_agent.schemas.job import relative_path


def remote_absolute(value: str) -> str:
    path = PurePosixPath(value)
    if (not value.startswith("/") or value.startswith("//") or str(path) != value
            or any(c in value for c in "\x00\r\n\\") or ".." in path.parts):
        raise ValueError("远端路径必须为规范POSIX绝对路径")
    return value


class SSHProfile(ContractModel):
    host: str
    user: str
    port: int = Field(default=22, ge=1, le=65535)
    identity_file: str | None = None
    known_hosts_file: str
    remote_root: str
    ssh_executable: str
    scp_executable: str
    remote_python: str
    remote_project: str

    @field_validator("host", "user")
    @classmethod
    def endpoint(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value):
            raise ValueError("SSH主机/账号必须是普通名称或IPv4地址，不接受选项或shell文本")
        return value

    @field_validator("identity_file", "known_hosts_file", "ssh_executable", "scp_executable")
    @classmethod
    def local_absolute(cls, value: str | None) -> str | None:
        if value is not None and (not Path(value).is_absolute() or any(c in value for c in "\x00\r\n")):
            raise ValueError("本机路径必须为当前宿主的绝对路径")
        return value

    _remote = field_validator("remote_root", "remote_python", "remote_project")(remote_absolute)

    @model_validator(mode="after")
    def layout(self):
        root = PurePosixPath(self.remote_root)
        if len(root.parts) < 3 or self.remote_root in {"/usr/local", "/home/root"}:
            raise ValueError("remote_root必须是独立项目目录")
        project = PurePosixPath(self.remote_project)
        if project == root or not project.is_relative_to(root):
            raise ValueError("remote_project必须位于remote_root内独立子目录")
        return self


class TransferFile(ContractModel):
    path: str
    sha256: Sha256
    size_bytes: int = Field(ge=0)

    _path = field_validator("path")(relative_path)


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


INSPECT_SCRIPT = r"""set +e
printf '\n=== identity ===\n'; id; hostname; uname -srm; cat /etc/os-release
printf '\n=== cpu_memory_load ===\n'; lscpu; free -b; uptime
printf '\n=== storage ===\n'; df -hT "$HOME" /tmp
printf '\n=== user_quota ===\n'
if command -v quota >/dev/null 2>&1; then
 timeout 10 quota -v
 printf 'quota_exit=%s\n' "$?"
else printf 'quota NOT_FOUND\n'; fi
printf '\n=== gpu ===\n'
if command -v nvidia-smi >/dev/null 2>&1; then
 nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu --format=csv
 nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv
else printf 'nvidia-smi NOT_FOUND\n'; fi
printf '\n=== tools ===\n'
for p in gmx gmx_mpi tleap cpptraj parmed python3 conda sbatch sinfo squeue sacct rsync tar setsid; do
 command -v "$p" || printf '%s NOT_ON_PATH\n' "$p"
done
printf '\n=== active_commands ===\n'; ps -eo user,pid,pcpu,pmem,etime,comm --sort=-pcpu | head -18
printf '\n=== scheduler ===\n'
if command -v sinfo >/dev/null 2>&1; then timeout 10 sinfo -h -o '%P %a %l %D %t'; fi
if command -v squeue >/dev/null 2>&1; then timeout 10 squeue -h -u "$(id -un)" -o '%i %T %C %M %l'; fi
printf '\n=== inspect_complete ===\n'
"""

# 仅执行本模块固定操作；请求没有代码或可执行命令字段。
TRANSFER_SCRIPT = r"""import base64, hashlib, json, os, pathlib, sys, tempfile
root = pathlib.Path(sys.argv[1])
action = sys.argv[2]
request = json.load(sys.stdin)
if not root.is_dir() or str(root.resolve()) != str(root):
    raise ValueError('remote root must already exist without symlinks')
if set(request) != {'files'} or action not in {'upload', 'download'}:
    raise ValueError('invalid transfer request')
checked = []
seen = set()
for entry in request['files']:
    expected = {'path', 'sha256', 'size_bytes'} | ({'content'} if action == 'upload' else set())
    if set(entry) != expected:
        raise ValueError('invalid transfer fields')
    name = entry['path']
    rel = pathlib.PurePosixPath(name)
    if (not name or rel.is_absolute() or str(rel) != name or '\\' in name
            or any(c in name for c in '\x00\r\n') or '..' in rel.parts or ':' in name):
        raise ValueError('invalid relative path')
    if name.casefold() in seen:
        raise ValueError('duplicate file')
    seen.add(name.casefold())
    path = root / name
    for part in [path, *path.parents]:
        if part == root:
            break
        if part.is_symlink():
            raise ValueError('symlinks not allowed')
    if path.exists() and not path.is_file():
        raise ValueError('target is not a regular file')
    if action == 'upload':
        data = base64.b64decode(entry['content'], validate=True)
    else:
        data = path.read_bytes()
    if len(data) != entry['size_bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
        raise ValueError('file digest or size mismatch')
    if action == 'upload' and path.exists() and path.read_bytes() != data:
        raise ValueError('refusing to overwrite different file')
    checked.append((path, entry, data))
result = []
for path, entry, data in checked:
    item = {key: entry[key] for key in ('path', 'sha256', 'size_bytes')}
    if action == 'upload':
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.md-transfer-', delete=False) as stream:
                    temporary = pathlib.Path(stream.name)
                    stream.write(data)
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    pass
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        if path.read_bytes() != data:
            raise ValueError('concurrent target differs from requested file')
    else:
        item['content'] = base64.b64encode(data).decode('ascii')
    result.append(item)
print(json.dumps({'files': result}))
"""


def _local_file(root: Path, relative: str) -> Path:
    relative_path(relative)
    root = Path(root).absolute()
    path = root / relative
    if root.resolve() != root:
        raise ValueError("本地根目录不能通过symlink访问")
    for part in (path, *path.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ValueError("不传输symlink")
    if not path.resolve().is_relative_to(root):
        raise ValueError("文件越出本地根目录")
    return path


def file_manifest(root: Path, paths: list[str]) -> tuple[TransferFile, ...]:
    if len({p.casefold() for p in paths}) != len(paths):
        raise ValueError("传输文件路径重复")
    files = []
    for relative in paths:
        data = _local_file(root, relative).read_bytes()
        files.append(TransferFile(path=relative, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)))
    return tuple(files)


class OpenSSHTransport:
    def __init__(self, profile: SSHProfile):
        self.profile = SSHProfile.model_validate(profile)

    def _arguments(self) -> list[str]:
        p = self.profile
        args = [p.ssh_executable, "-p", str(p.port), "-T", "-C", "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
                "-o", "ClearAllForwardings=yes", "-o", "ForwardAgent=no",
                "-o", "PermitLocalCommand=no", "-o", "ConnectTimeout=10", "-o", "ConnectionAttempts=1",
                "-o", f"UserKnownHostsFile={p.known_hosts_file}"]
        if p.identity_file:
            args += ["-o", "IdentitiesOnly=yes", "-i", p.identity_file]
        return args + [f"{p.user}@{p.host}"]

    def _invoke(self, command: str, data: str, timeout: int) -> CommandResult:
        try:
            result = subprocess.run(self._arguments() + [command], input=data.encode("utf-8"),
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, shell=False)
            return CommandResult(result.returncode, result.stdout.decode("utf-8", errors="replace"),
                                 result.stderr.decode("utf-8", errors="replace"))
        except subprocess.TimeoutExpired as error:
            return CommandResult(255, (error.stdout or b"").decode("utf-8", errors="replace"),
                                 (error.stderr or b"").decode("utf-8", errors="replace") + "\nSSH_TIMEOUT", True)
        except OSError as error:
            return CommandResult(255, "", f"SSH_CLIENT_ERROR: {error}")

    def inspect(self) -> CommandResult:
        return self._invoke("bash -s", INSPECT_SCRIPT, 60)

    def _python_command(self, args: list[str]) -> str:
        python = shlex.quote(self.profile.remote_python)
        return (f"{python} -m pip list --disable-pip-version-check >&2 && "
                + shlex.join([self.profile.remote_python, "-B", *args]))

    def dispatch(self, action: Literal["plan", "start", "status", "logs", "cancel"], request: dict) -> CommandResult:
        if action not in {"plan", "start", "status", "logs", "cancel"}:
            raise ValueError("不支持的远端工作流动作")
        script = str(PurePosixPath(self.profile.remote_project) / "src/md_agent/workflow/remote_dispatch.py")
        command = self._python_command([script, action, "--root", self.profile.remote_root])
        return self._invoke(command, json.dumps(request, ensure_ascii=False, allow_nan=False), 60)

    def _transfer(self, action: str, files: list[dict]) -> list[dict]:
        command = self._python_command(["-c", TRANSFER_SCRIPT, self.profile.remote_root, action])
        result = self._invoke(command, json.dumps({"files": files}, allow_nan=False), 300)
        if result.returncode:
            raise RuntimeError(f"SSH_TRANSFER_FAILED exit={result.returncode}: {result.stderr}")
        response = json.loads(result.stdout)
        if set(response) != {"files"} or not isinstance(response["files"], list):
            raise ValueError("远端传输响应无效")
        return response["files"]

    def upload(self, local_root: Path, files: tuple[TransferFile, ...]) -> tuple[TransferFile, ...]:
        checked = tuple(TransferFile.model_validate(f) for f in files)
        if len({f.path.casefold() for f in checked}) != len(checked):
            raise ValueError("传输文件重复")
        payload = []
        for item in checked:
            data = _local_file(local_root, item.path).read_bytes()
            if len(data) != item.size_bytes or hashlib.sha256(data).hexdigest() != item.sha256:
                raise ValueError("上传源文件已改变")
            payload.append({**item.model_dump(), "content": base64.b64encode(data).decode("ascii")})
        response = self._transfer("upload", payload)
        observed = tuple(TransferFile.model_validate(item) for item in response)
        if observed != checked:
            raise ValueError("上传回执不匹配清单")
        return observed

    def download(self, local_root: Path, files: tuple[TransferFile, ...]) -> tuple[TransferFile, ...]:
        checked = tuple(TransferFile.model_validate(f) for f in files)
        if len({f.path.casefold() for f in checked}) != len(checked):
            raise ValueError("传输文件重复")
        response = self._transfer("download", [item.model_dump() for item in checked])
        if len(response) != len(checked):
            raise ValueError("回收文件数量不匹配")
        prepared = []
        for item, received in zip(checked, response, strict=True):
            if set(received) != {"path", "sha256", "size_bytes", "content"}:
                raise ValueError("回收字段不匹配")
            observed = TransferFile.model_validate({key: received[key] for key in ("path", "sha256", "size_bytes")})
            data = base64.b64decode(received["content"], validate=True)
            if observed != item or len(data) != item.size_bytes or hashlib.sha256(data).hexdigest() != item.sha256:
                raise ValueError("回收文件摘要不匹配")
            path = _local_file(local_root, item.path)
            if path.exists() and (not path.is_file() or path.read_bytes() != data):
                raise ValueError("不覆盖不同的本地文件")
            prepared.append((path, data))
        for path, data in prepared:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".md-transfer-", delete=False) as stream:
                        temporary = Path(stream.name)
                        stream.write(data)
                    try:
                        os.link(temporary, path)
                    except FileExistsError:
                        pass
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
            if path.read_bytes() != data:
                raise ValueError("回收目标在传输时改变")
        return checked
