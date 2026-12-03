"""在测试临时目录生成合成审批使用的协议草案。"""
import json
from pathlib import Path
import shutil

from scripts.build_demo_protocol import ROOT, build_documents


def build_test_project(project: Path) -> Path:
    """调用方提供TemporaryDirectory内的空项目路径；所有产物均为测试草案。"""
    documents = build_documents()
    protocol = project / "examples/peptide_demo/protocol"
    for relative, data in documents.items():
        destination = protocol / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    for source in json.loads(documents["manifest.json"])["sources"]:
        destination = project / source["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source["path"], destination)
    return project
