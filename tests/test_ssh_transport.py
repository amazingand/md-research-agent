"""固定SSH传输的契约、错误保真与本地合成文件测试；不连接远端。"""

import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from md_agent.compute.ssh_transport import (
    CommandResult, OpenSSHTransport, SSHProfile, TRANSFER_SCRIPT, TransferFile, file_manifest,
)


class SSHTransportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.profile = SSHProfile(host="192.0.2.5", user="researcher", port=22,
            known_hosts_file=str(self.root / "known_hosts"), identity_file=str(self.root / "key"),
            remote_root="/opt/fixtures/project-space", remote_project="/opt/fixtures/project-space/project",
            remote_python="/usr/bin/python3", ssh_executable=str(self.root / "ssh"),
            scp_executable=str(self.root / "scp"))
        self.transport = OpenSSHTransport(self.profile)

    def test_profile_rejects_endpoint_injection_and_path_mixing(self):
        for update in ({"host": "-oProxyCommand=evil"}, {"user": "x;id"}, {"host": "host\nnext"},
                       {"port": "22"}, {"port": 0}, {"remote_root": "/"},
                       {"remote_project": "/outside/project"}, {"remote_project": "/opt/fixtures/project-space/../x"},
                       {"remote_python": "C:\\python.exe"}, {"known_hosts_file": "relative"}):
            with self.subTest(update=update), self.assertRaises(ValidationError):
                SSHProfile(**{**self.profile.model_dump(), **update})

    @patch("md_agent.compute.ssh_transport.subprocess.run")
    def test_inspect_keeps_host_checks_and_is_fixed_read_only_script(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, b"observed", b"")
        result = self.transport.inspect()
        self.assertEqual(result, CommandResult(0, "observed", ""))
        argv = run.call_args.args[0]
        for option in ("StrictHostKeyChecking=yes", "UpdateHostKeys=no", "BatchMode=yes",
                       "ForwardAgent=no", "ClearAllForwardings=yes", "IdentitiesOnly=yes"):
            self.assertIn(option, argv)
        self.assertEqual(argv[-2:], ["researcher@192.0.2.5", "bash -s"])
        self.assertFalse(run.call_args.kwargs["shell"])
        script = run.call_args.kwargs["input"].decode()
        for command in ("lscpu", "nvidia-smi", "sinfo", "ps -eo", "df -hT", "timeout 10 quota -v"):
            self.assertIn(command, script)
        self.assertIn("command -v quota", script)
        self.assertIn("quota NOT_FOUND", script)
        self.assertIn("quota_exit=%s", script)
        for forbidden in ("sudo", "pip install", "mkdir", "mdrun", "python"):
            self.assertNotIn(forbidden + " ", script)

    @patch("md_agent.compute.ssh_transport.subprocess.run")
    def test_dispatch_quotes_only_fixed_command_and_stdin_data(self, run):
        run.return_value = subprocess.CompletedProcess([], 7, b'{"error":"failed"}', b"real error")
        profile = SSHProfile(**{**self.profile.model_dump(),
            "remote_project": "/opt/fixtures/project-space/project space'quote"})
        transport = OpenSSHTransport(profile)
        request = {"run_id": "not-shell; touch /tmp/no", "question": "研究局部稳定性"}
        result = transport.dispatch("status", request)
        self.assertEqual(result.returncode, 7)
        self.assertEqual(result.stderr, "real error")
        command = run.call_args.args[0][-1]
        self.assertNotIn(request["run_id"], command)
        self.assertIn(shlex.quote(profile.remote_project + "/src/md_agent/workflow/remote_dispatch.py"), command)
        self.assertEqual(json.loads(run.call_args.kwargs["input"]), request)
        self.assertIn("-m pip list --disable-pip-version-check >&2 &&", command)
        with self.assertRaises(ValueError):
            transport.dispatch("shell", {})

    @patch("md_agent.compute.ssh_transport.subprocess.run")
    def test_transfer_enables_compression_and_preserves_timeout(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, b'{"files":[]}', b"")
        for action in ("upload", "download"):
            with self.subTest(action=action):
                self.assertEqual(self.transport._transfer(action, []), [])
                argv = run.call_args.args[0]
                self.assertEqual(argv.count("-C"), 1)
                self.assertLess(argv.index("-C"), argv.index("researcher@192.0.2.5"))
                self.assertIn("StrictHostKeyChecking=yes", argv)
                self.assertEqual(run.call_args.kwargs["timeout"], 300)
                self.assertFalse(run.call_args.kwargs["shell"])
                self.assertEqual(json.loads(run.call_args.kwargs["input"]), {"files": []})

    @patch("md_agent.compute.ssh_transport.subprocess.run")
    def test_timeout_does_not_retry_or_hide_partial_output(self, run):
        run.side_effect = subprocess.TimeoutExpired(["ssh"], 60, output=b"partial", stderr=b"disconnect")
        result = self.transport.dispatch("start", {"run_id": "one"})
        self.assertEqual(run.call_count, 1)
        self.assertEqual(result.stdout, "partial")
        self.assertIn("disconnect", result.stderr)
        self.assertTrue(result.timed_out)
        self.assertNotEqual(result.returncode, 0)

    def test_transfer_manifest_rejects_traversal_and_duplicates(self):
        for path in ("../secret", "/absolute", "C:/secret", "a/../b", "a\\b", "CON"):
            with self.subTest(path=path), self.assertRaises(ValidationError):
                TransferFile(path=path, sha256="a" * 64, size_bytes=1)
        (self.root / "input.txt").write_bytes(b"source")
        with self.assertRaises(ValueError):
            file_manifest(self.root, ["input.txt", "INPUT.txt"])
        entry = file_manifest(self.root, ["input.txt"])[0]
        self.assertEqual(entry.size_bytes, 6)
        self.assertEqual(entry.sha256, hashlib.sha256(b"source").hexdigest())

    def test_changed_upload_source_rejected_before_ssh(self):
        path = self.root / "input.txt"
        path.write_bytes(b"original")
        files = file_manifest(self.root, ["input.txt"])
        path.write_bytes(b"changed")
        with patch.object(self.transport, "_transfer") as transfer, self.assertRaises(ValueError):
            self.transport.upload(self.root, files)
        transfer.assert_not_called()

    def test_upload_only_succeeds_for_matching_receipt(self):
        (self.root / "input.txt").write_bytes(b"public")
        files = file_manifest(self.root, ["input.txt"])
        with patch.object(self.transport, "_transfer", return_value=[f.model_dump() for f in files]) as transfer:
            self.assertEqual(self.transport.upload(self.root, files), files)
        self.assertEqual(base64.b64decode(transfer.call_args.args[1][0]["content"]), b"public")
        with patch.object(self.transport, "_transfer", return_value=[]), self.assertRaises(ValueError):
            self.transport.upload(self.root, files)

    def test_download_validates_all_before_writing_and_reuses_equal_files(self):
        content = b"real data"
        item = TransferFile(path="results/data.bin", sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content))
        response = [{**item.model_dump(), "content": base64.b64encode(content).decode()}]
        with patch.object(self.transport, "_transfer", return_value=response):
            self.assertEqual(self.transport.download(self.root, (item,)), (item,))
            self.assertEqual(self.transport.download(self.root, (item,)), (item,))
            (self.root / item.path).write_bytes(b"must remain")
            with self.assertRaises(ValueError):
                self.transport.download(self.root, (item,))
            self.assertEqual((self.root / item.path).read_bytes(), b"must remain")
        wrong = [{**item.model_dump(), "content": base64.b64encode(b"wrong").decode()}]
        with patch.object(self.transport, "_transfer", return_value=wrong), self.assertRaises(ValueError):
            self.transport.download(self.root, (item,))

    def test_interrupted_publication_can_resume_without_partial_final_file(self):
        data = b"complete artifact"
        item = TransferFile(path="result.bin", sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
        response = [{**item.model_dump(), "content": base64.b64encode(data).decode()}]
        with patch.object(self.transport, "_transfer", return_value=response):
            with patch("md_agent.compute.ssh_transport.os.link", side_effect=OSError("interrupted publication")):
                with self.assertRaises(OSError):
                    self.transport.download(self.root, (item,))
            self.assertFalse((self.root / item.path).exists())
            self.assertEqual(list(self.root.glob(".md-transfer-*")), [])
            self.transport.download(self.root, (item,))
            self.assertEqual((self.root / item.path).read_bytes(), data)

    def _script(self, action, files):
        subprocess.run([sys.executable, "-m", "pip", "list", "--disable-pip-version-check"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return subprocess.run([sys.executable, "-B", "-c", TRANSFER_SCRIPT, str(self.root), action],
                              input=json.dumps({"files": files}).encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_fixed_receiver_actual_local_upload_download_and_no_overwrite(self):
        data = b"synthetic public artifact"
        entry = {"path": "project/input.dat", "sha256": hashlib.sha256(data).hexdigest(),
                 "size_bytes": len(data), "content": base64.b64encode(data).decode()}
        result = self._script("upload", [entry])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / entry["path"]).read_bytes(), data)
        self.assertEqual(self._script("upload", [entry]).returncode, 0)
        manifest = {k: v for k, v in entry.items() if k != "content"}
        downloaded = self._script("download", [manifest])
        self.assertEqual(downloaded.returncode, 0, downloaded.stderr)
        self.assertEqual(base64.b64decode(json.loads(downloaded.stdout)["files"][0]["content"]), data)
        (self.root / entry["path"]).write_bytes(b"different existing")
        self.assertNotEqual(self._script("upload", [entry]).returncode, 0)
        self.assertEqual((self.root / entry["path"]).read_bytes(), b"different existing")

    def test_fixed_receiver_rejects_unsafe_and_corrupt_files_before_write(self):
        content = b"x"
        entry = {"path": "good.txt", "sha256": hashlib.sha256(content).hexdigest(), "size_bytes": 1,
                 "content": base64.b64encode(content).decode()}
        for unsafe in ("../escape", "/absolute", "a\\escape"):
            result = self._script("upload", [entry, {**entry, "path": unsafe}])
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((self.root / "good.txt").exists())
        self.assertNotEqual(self._script("upload", [{**entry, "sha256": "0" * 64}]).returncode, 0)
        self.assertFalse((self.root / "good.txt").exists())

    def test_symlink_transfer_rejected_locally_and_by_receiver(self):
        real = self.root / "real"
        real.mkdir()
        (real / "input").write_bytes(b"x")
        link = self.root / "link"
        try:
            link.symlink_to(real, target_is_directory=True)
        except OSError:
            self.skipTest("宿主不允许创建测试symlink")
        with self.assertRaises(ValueError):
            file_manifest(self.root, ["link/input"])
        entry = {"path": "link/input", "sha256": hashlib.sha256(b"x").hexdigest(), "size_bytes": 1}
        self.assertNotEqual(self._script("download", [entry]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
