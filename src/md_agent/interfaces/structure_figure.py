"""把同一模型和链上的真实残基地址映射到可离线重绘的 PyMOL 图。"""

import base64
from collections import Counter
import json
from pathlib import Path
import subprocess
import zlib

from md_agent.preparation import parse_pdb
from md_agent.schemas.simulation import ResidueAddress


def pymol_python(project: Path) -> Path:
    executable = project / ".runtime/pymol/bin/python"
    if not executable.is_file():
        raise ValueError("本项目尚未恢复 PyMOL，请在项目目录运行 bash ./start.sh restore-pymol")
    return executable


def model_coordinates(text, structure, model_id):
    """保留目标模型的坐标、链断点及对应的二级结构和连接记录。"""
    atom_lines = {a.source_line for a in structure.atoms if a.residue.model_id == model_id}
    out = []
    active = 1
    for i, line in enumerate(text.splitlines(), 1):
        record = line[:6].strip()
        if record == "MODEL":
            active = int(line[10:14])
        elif record == "ENDMDL":
            active = None
        elif (i in atom_lines or record in {"HELIX", "SHEET", "SSBOND"}
              or (record == "TER" and active == model_id)
              or (record == "CONECT" and active in (model_id, None))):
            out.append(line)
    return "\n".join([*out, "END", ""])


# 除 base64 编码的数据外，交付的 PML 只含固定程序。名称、链号等数据均不参与命令解析。
_PROGRAM = '''
from collections import Counter
from pymol import cmd
cmd.reinitialize()
cmd.viewport(1200, 900)
cmd.set("max_threads", 1)
cmd.read_pdbstr(data["pdb"], "structure")
atoms = cmd.get_model("structure").atom
wanted = data["atoms_per_residue"]
target = [a for a in atoms if a.chain == data["chain"] and a.resi in wanted]
if len(atoms) != data["model_atoms"] or Counter(a.resi for a in target) != wanted:
    raise ValueError("PyMOL atom identities differ from the inspected input")
cmd.select_list("target", "structure", [a.index for a in target], mode="index")
cmd.hide("everything")
cmd.bg_color("white")
cmd.color("gray70", "structure")
cmd.show("cartoon", "structure and polymer")
cmd.show("lines", "structure and not polymer and not solvent")
cmd.color("marine", "target")
cmd.show("sticks", "target and not hydro")
cmd.show("spheres", "target and not hydro")
cmd.set("sphere_scale", 0.21, "target")
if not cmd.count_atoms("target and not hydro"):
    cmd.show("spheres", "target")
cmd.orient("structure")
cmd.zoom("structure", buffer=3)
cmd.set("float_labels", 1)
for name, message, tint, y in [("target_key", data["title"], "marine", 65),
                               ("context_key", "Blue: selected residues    |    Gray: model context", "gray30", 28)]:
    cmd.pseudoatom(name, pos=[0,0,0], label=message)
    cmd.hide("nonbonded", name)
    cmd.set("label_size", 20, name)
    cmd.set("label_color", tint, name)
    cmd.set("label_relative_mode", 2, name)
    cmd.set("label_screen_point", [600,y,0.6], name)
cmd.set("antialias", 2)
cmd.set("ray_opaque_background", 1)
cmd.png("structure.png", width=1200, height=900, dpi=150, ray=1)
print("MDRA_PYMOL " + json.dumps(dict(version=cmd.get_version()[0], atoms=len(atoms), selected=len(target))), flush=True)
'''


def make_pml(text: str, targets: list[ResidueAddress]):
    structure = parse_pdb(text)
    unique = set(targets)
    if not targets or len(unique) != len(targets):
        raise ValueError("目标残基选择为空或含重复地址")
    first = targets[0]
    if any((a.model_id, a.chain_id) != (first.model_id, first.chain_id) for a in targets):
        raise ValueError("当前目标选择须位于同一模型和同一链")
    counts = Counter(a.residue for a in structure.atoms if a.residue.model_id == first.model_id)
    if not unique <= counts.keys():
        raise ValueError("所选残基不在导入结构中")
    per_residue = {f"{a.residue_number}{a.insertion_code}": counts[a] for a in targets}
    labels = ", ".join(per_residue)
    title = (f"Model {first.model_id}    |    Chain {first.chain_id or '(blank)'}    |    "
             + (f"Residues {labels}" if len(labels) <= 42 else f"{len(targets)} selected residues"))
    data = dict(pdb=model_coordinates(text, structure, first.model_id), chain=first.chain_id,
                model_atoms=sum(counts.values()), atoms_per_residue=per_residue, title=title)
    encoded = base64.b64encode(zlib.compress(json.dumps(data, ensure_ascii=True).encode())).decode("ascii")
    script = ("# MD Research Agent: run in a writable directory (output: structure.png).\n"
              "# Selected model coordinates and exact targets are embedded below.\n"
              "python\nimport base64, json, zlib\ndata = json.loads(zlib.decompress(base64.b64decode(\n"
              + "\n".join(f'"{encoded[i:i+100]}"' for i in range(0, len(encoded), 100)) + "\n)))\n"
              + _PROGRAM + "python end\nquit\n")
    return script, sum(per_residue.values()), sum(counts.values()), title


def render(project: Path, output: Path, source: Path, targets: list[ResidueAddress]) -> dict:
    executable = pymol_python(project)
    pml, selected, total, title = make_pml(source.read_text(encoding="utf-8"), targets)
    (output / "render.pml").write_text(pml, encoding="ascii")
    try:
        p = subprocess.run([str(executable), "-I", "-m", "pymol", "-kcq", "render.pml"],
                           cwd=output, capture_output=True, text=True, errors="replace", timeout=120,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as error:
        raise ValueError("PyMOL 本机出图超过 120 秒，未生成交付文件") from error
    log = p.stdout + "\n" + p.stderr
    marker = next((v.removeprefix("MDRA_PYMOL ") for v in log.splitlines() if v.startswith("MDRA_PYMOL ")), None)
    png = output / "structure.png"
    if p.returncode or not marker or not png.is_file() or not png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"PyMOL 未完成结构渲染（退出 {p.returncode}）：{log.strip()[-600:]}")
    stats = json.loads(marker)
    if stats != {"version": "3.1.0", "atoms": total, "selected": selected}:
        raise ValueError(f"PyMOL 回读的版本或原子数不符：{stats}")
    return {"pymol_version": stats["version"], "selected_atom_count": selected, "model_atom_count": total,
            "caption": title, "scope": "selected input model; static structure", "size_px": [1200, 900]}
