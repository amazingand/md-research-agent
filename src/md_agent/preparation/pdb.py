"""PDB 固定列解析；保留模型、原始编号、插入码和替代构象。"""

import hashlib
import math
import re
from pathlib import Path
from typing import Literal

from md_agent.schemas.core import ContractModel, PositiveInt, Sha256, Text
from md_agent.schemas.simulation import ResidueAddress


# 20 种标准氨基酸的内链重原子名称；不用于决定末端、氢原子或质子化状态。
BACKBONE = frozenset({"N", "CA", "C", "O"})
SIDECHAINS = {
    "ALA": "CB", "ARG": "CB CG CD NE CZ NH1 NH2", "ASN": "CB CG OD1 ND2",
    "ASP": "CB CG OD1 OD2", "CYS": "CB SG", "GLN": "CB CG CD OE1 NE2",
    "GLU": "CB CG CD OE1 OE2", "GLY": "", "HIS": "CB CG ND1 CD2 CE1 NE2",
    "ILE": "CB CG1 CG2 CD1", "LEU": "CB CG CD1 CD2", "LYS": "CB CG CD CE NZ",
    "MET": "CB CG SD CE", "PHE": "CB CG CD1 CD2 CE1 CE2 CZ", "PRO": "CB CG CD",
    "SER": "CB OG", "THR": "CB OG1 CG2", "TRP": "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
    "TYR": "CB CG CD1 CD2 CE1 CE2 CZ OH", "VAL": "CB CG1 CG2",
}
HEAVY_ATOMS = {name: BACKBONE | frozenset(side.split()) for name, side in SIDECHAINS.items()}


class PdbParseError(ValueError):
    """输入格式不可靠时拒绝解析，不静默丢弃记录。"""


class PdbAtom(ContractModel):
    serial: int
    record: Literal["ATOM", "HETATM"]
    name: Text
    residue_name: Text
    residue: ResidueAddress
    altloc: str
    segment_id: PositiveInt
    xyz_angstrom: tuple[float, float, float]
    occupancy: float | None
    b_factor: float | None
    element: str
    formal_charge: str
    source_line: PositiveInt


class SequenceRecord(ContractModel):
    chain_id: str
    declared_count: int
    residues: tuple[Text, ...]


class MissingAnnotation(ContractModel):
    kind: Literal["residue", "atoms"]
    model_id: int | None
    chain_id: str
    residue_number: int
    insertion_code: str
    residue_name: Text
    atom_names: tuple[Text, ...] = ()
    source_line: PositiveInt


class PdbStructure(ContractModel):
    source_id: Text
    source_sha256: Sha256
    atoms: tuple[PdbAtom, ...]
    models: tuple[int, ...]
    sequences: tuple[SequenceRecord, ...]
    missing_annotations: tuple[MissingAnnotation, ...]
    unresolved_remark_lines: tuple[Text, ...]


class StructureIssue(ContractModel):
    code: Text
    severity: Literal["info", "warning", "error"]
    message: Text
    residue: ResidueAddress | None = None
    source_lines: tuple[int, ...] = ()


class ResidueInspection(ContractModel):
    address: ResidueAddress
    name: Text
    atom_count: int
    altlocs: tuple[str, ...]
    segment_ids: tuple[int, ...]
    standard_amino_acid: bool


class StructureInspection(ContractModel):
    source_id: Text
    source_sha256: Sha256
    parseable: Literal[True] = True
    ready_for_simulation: Literal[False] = False
    atom_count: int
    models: tuple[int, ...]
    residues: tuple[ResidueInspection, ...]
    issues: tuple[StructureIssue, ...]
    limitations: tuple[Text, ...]

    @property
    def has_errors(self) -> bool:
        return any(issue.severity == "error" for issue in self.issues)


def _integer(value: str, label: str, line: int) -> int:
    try:
        return int(value)
    except ValueError as error:
        raise PdbParseError(f"第 {line} 行 {label} 不是有效整数") from error


def _real(value: str, label: str, line: int, optional: bool = False) -> float | None:
    if optional and not value.strip():
        return None
    try:
        result = float(value)
    except ValueError as error:
        raise PdbParseError(f"第 {line} 行 {label} 不是有效数值") from error
    if not math.isfinite(result):
        raise PdbParseError(f"第 {line} 行 {label} 不是有限数值")
    return result


def parse_pdb(text: str, source_id: str = "in-memory-pdb") -> PdbStructure:
    """解析 PDB v3 固定列；拒绝 mmCIF、空原子集及错误模型边界。"""
    if not isinstance(text, str):
        raise TypeError("PDB 输入必须是文本")
    atoms = []
    models = []
    current_model = 1
    explicit_models = False
    in_model = False
    segment = 1
    sequences = {}
    missing = []
    unresolved = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.ljust(80)
        record = line[:6].strip()
        if record == "MODEL":
            if in_model or (atoms and not explicit_models):
                raise PdbParseError(f"第 {number} 行 MODEL 边界与已有记录冲突")
            explicit_models = True
            current_model = _integer(line[10:14], "MODEL", number)
            if current_model < 1 or current_model in models:
                raise PdbParseError(f"第 {number} 行模型编号无效或重复")
            models.append(current_model)
            in_model = True
            segment = 1
        elif record == "ENDMDL":
            if not in_model:
                raise PdbParseError(f"第 {number} 行 ENDMDL 缺少 MODEL")
            in_model = False
        elif record == "TER":
            segment += 1
        elif record in {"ATOM", "HETATM"}:
            if explicit_models and not in_model:
                raise PdbParseError(f"第 {number} 行原子位于 MODEL 之外")
            if len(raw) < 54:
                raise PdbParseError(f"第 {number} 行原子记录短于坐标固定列")
            if not explicit_models and not models:
                models.append(1)
            name, residue_name = line[12:16].strip(), line[17:20].strip()
            if not name or not residue_name:
                raise PdbParseError(f"第 {number} 行缺少原子或残基名称")
            insertion = line[26].strip()
            if insertion and not re.fullmatch(r"[A-Za-z0-9]", insertion):
                raise PdbParseError(f"第 {number} 行插入码无效")
            atoms.append(PdbAtom(
                serial=_integer(line[6:11], "serial", number), record=record, name=name,
                residue_name=residue_name,
                residue=ResidueAddress(model_id=current_model, chain_id=line[21].strip(),
                                       residue_number=_integer(line[22:26], "resSeq", number),
                                       insertion_code=insertion),
                altloc=line[16].strip(), segment_id=segment,
                xyz_angstrom=tuple(_real(line[a:b], axis, number) for a, b, axis in
                                   ((30, 38, "x"), (38, 46, "y"), (46, 54, "z"))),
                occupancy=_real(line[54:60], "occupancy", number, optional=True),
                b_factor=_real(line[60:66], "B factor", number, optional=True),
                element=line[76:78].strip(), formal_charge=line[78:80].strip(), source_line=number))
        elif record == "SEQRES":
            chain = line[11].strip()
            count = _integer(line[13:17], "SEQRES numRes", number)
            if count < 0:
                raise PdbParseError(f"第 {number} 行 SEQRES 长度为负")
            if chain in sequences and sequences[chain][0] != count:
                raise PdbParseError(f"第 {number} 行 SEQRES 长度声明冲突")
            sequences.setdefault(chain, (count, []))[1].extend(line[19:70].split())
        elif record == "REMARK" and line[7:10] in {"465", "470"}:
            # 465 和 470 的序号列宽不同；按明确的残基数据形状匹配，标题不当数据。
            match = re.fullmatch(r"\s*(?:(?P<model>\d+)\s+)?(?P<name>[A-Z0-9]{3})\s+"
                                 r"(?:(?P<chain>[A-Za-z0-9])\s+)?(?P<seq>-?\d+)(?P<icode>[A-Za-z]?)"
                                 r"\s*(?P<atoms>(?:[A-Za-z0-9'\*]+\s*)*)", raw[10:])
            if match:
                values = match.groupdict()
                missing.append(MissingAnnotation(
                    kind="residue" if line[7:10] == "465" else "atoms",
                    model_id=int(values["model"]) if values["model"] else None,
                    chain_id=values["chain"] or "", residue_number=int(values["seq"]),
                    insertion_code=values["icode"], residue_name=values["name"],
                    atom_names=tuple(values["atoms"].split()) if line[7:10] == "470" else (), source_line=number))
            elif any(char.isdigit() for char in line[11:]):
                unresolved.append(raw)
    if in_model:
        raise PdbParseError("文件结束时 MODEL 缺少 ENDMDL")
    if not atoms:
        raise PdbParseError("没有可解析的 ATOM/HETATM 记录；本接口只支持 PDB")
    return PdbStructure(
        source_id=source_id, source_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        atoms=tuple(atoms), models=tuple(models),
        sequences=tuple(SequenceRecord(chain_id=chain, declared_count=count, residues=tuple(names))
                        for chain, (count, names) in sequences.items()),
        missing_annotations=tuple(missing), unresolved_remark_lines=tuple(unresolved))


def read_pdb(path: str | Path) -> PdbStructure:
    """只读本地 PDB；source_sha256 绑定实际原始字节。"""
    path = Path(path)
    data = path.read_bytes()
    try:
        structure = parse_pdb(data.decode("utf-8"), source_id=str(path.resolve()))
    except UnicodeDecodeError as error:
        raise PdbParseError("PDB 文件不是 UTF-8/ASCII 文本") from error
    return structure.model_copy(update={"source_sha256": hashlib.sha256(data).hexdigest()})


def inspect_structure(structure: PdbStructure) -> StructureInspection:
    structure = PdbStructure.model_validate(structure)
    issues = []

    def add(code, severity, message, residue=None, lines=()):
        issues.append(StructureIssue(code=code, severity=severity, message=message,
                                     residue=residue, source_lines=tuple(lines)))

    grouped = {}
    serials = {}
    for atom in structure.atoms:
        grouped.setdefault(atom.residue, []).append(atom)
        serial_key = (atom.residue.model_id, atom.serial)
        if serial_key in serials:
            add("DUPLICATE_SERIAL", "error", "同一模型出现重复原子 serial", atom.residue,
                (serials[serial_key], atom.source_line))
        serials[serial_key] = atom.source_line
        if atom.occupancy is None:
            add("OCCUPANCY_UNKNOWN", "warning", "原子 occupancy 未提供", atom.residue, (atom.source_line,))
        elif not 0 < atom.occupancy <= 1:
            add("OCCUPANCY_RANGE", "warning", "occupancy 不在 (0, 1]，须检查其含义", atom.residue, (atom.source_line,))
        if not atom.element:
            add("ELEMENT_UNKNOWN", "warning", "未提供元素列，不根据名称自动猜测元素", atom.residue, (atom.source_line,))
    residues = []
    chains = {}
    for address, atoms in grouped.items():
        names = {atom.residue_name for atom in atoms}
        name = atoms[0].residue_name
        altlocs = sorted({atom.altloc for atom in atoms if atom.altloc})
        segments = tuple(sorted({atom.segment_id for atom in atoms}))
        residues.append(ResidueInspection(address=address, name=name, atom_count=len(atoms),
                                          altlocs=tuple(altlocs), segment_ids=segments,
                                          standard_amino_acid=name in HEAVY_ATOMS))
        if len(names) > 1:
            add("RESIDUE_IDENTITY_AMBIGUOUS", "error", "同一残基地址存在多个残基名称，不能自动合并", address)
        if len(segments) > 1:
            add("RESIDUE_ADDRESS_REUSED", "error", "TER 分段后复用了同一残基地址", address)
        identities = {}
        for atom in atoms:
            key = (atom.name, atom.altloc)
            if key in identities:
                add("DUPLICATE_ATOM", "error", "同一残基的原子名称与 altloc 重复", address,
                    (identities[key], atom.source_line))
            identities[key] = atom.source_line
        if altlocs:
            add("ALTLOC_UNRESOLVED", "warning", "存在替代构象；未自动选择或混合构象", address)
        if name not in HEAVY_ATOMS:
            add("NONSTANDARD_RESIDUE", "warning", f"{name} 不在本模块的20种标准氨基酸模板中；未赋参数或改名", address)
        elif len(names) == 1:
            shared = {atom.name for atom in atoms if not atom.altloc}
            for alt in altlocs or [""]:
                present = shared | {atom.name for atom in atoms if atom.altloc == alt}
                missing = sorted(HEAVY_ATOMS[name] - present)
                if missing:
                    add("MISSING_HEAVY_ATOMS", "error", f"{name} 构象 {alt or 'blank'} 缺少模板重原子：{', '.join(missing)}", address)
            unexpected = sorted({atom.name for atom in atoms if atom.element not in {"H", "D"}}
                                - HEAVY_ATOMS[name] - {"OXT"})
            if unexpected:
                add("UNEXPECTED_ATOM_NAMES", "warning", f"模板之外的非氢原子名称：{', '.join(unexpected)}；须检查命名或化学", address)
            chains.setdefault((address.model_id, address.chain_id, atoms[0].segment_id), []).append(address)
    for addresses in chains.values():
        for previous, current in zip(addresses, addresses[1:]):
            if current.residue_number > previous.residue_number + 1:
                add("NUMBERING_GAP", "warning", f"编号从 {previous.residue_number} 跳到 {current.residue_number}；仅为编号间隙，不足以断言缺失残基", current)
            elif current.residue_number < previous.residue_number:
                add("NONMONOTONIC_NUMBERING", "warning", "坐标记录中的残基编号倒序，需核对映射", current)
    for annotation in structure.missing_annotations:
        add("DECLARED_MISSING_RESIDUE" if annotation.kind == "residue" else "DECLARED_MISSING_ATOMS",
            "warning", f"PDB REMARK 声明缺失：model={annotation.model_id or 'unspecified'} chain={annotation.chain_id!r} "
            f"{annotation.residue_name} {annotation.residue_number}{annotation.insertion_code} "
            f"{' '.join(annotation.atom_names)}", lines=(annotation.source_line,))
    for sequence in structure.sequences:
        if len(sequence.residues) != sequence.declared_count:
            add("SEQRES_LENGTH_MISMATCH", "warning", f"链 {sequence.chain_id!r} SEQRES 条目数与声明数不一致")
        for model in structure.models:
            observed = tuple(r.name for r in residues if r.address.model_id == model
                             and r.address.chain_id == sequence.chain_id and r.standard_amino_acid)
            if observed != sequence.residues:
                add("SEQRES_COORDINATE_DISCREPANCY", "warning", f"模型 {model} 链 {sequence.chain_id!r} SEQRES 与坐标标准氨基酸序列不同；可能涉及缺失、修饰或编号映射，未自动定位/填补")
    if structure.unresolved_remark_lines:
        add("UNPARSED_MISSING_ANNOTATION", "warning", "部分 REMARK 465/470 无法按固定列解释，原文已保留")
    if len(structure.models) > 1:
        add("MODEL_SELECTION_REQUIRED", "warning", "多模型结构需要显式选择起始模型，不自动使用第一模型")
    return StructureInspection(
        source_id=structure.source_id, source_sha256=structure.source_sha256,
        atom_count=len(structure.atoms), models=structure.models, residues=tuple(residues), issues=tuple(issues),
        limitations=("可解析或未发现问题不等于可模拟；本模块不生成拓扑或修补结构",
                     "20种标准氨基酸内链重原子名称检查，不判断末端、质子化、氢原子、键级、立体化学或力场适用性",
                     "缺少 SEQRES/REMARK 时无法证明没有缺失残基；编号间隙只作提示",
                     "未完成几何碰撞、二硫键、金属配位、生物学组装及膜/溶剂环境验证"))


def inspect_pdb(path: str | Path) -> StructureInspection:
    return inspect_structure(read_pdb(path))
