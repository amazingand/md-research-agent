"""受信固定文件名的ParmEd转换worker；只有获批编排器才能调度。"""
import json
from pathlib import Path
import numpy as np


def heavy_atom_correspondence(prepared_residues, input_residues) -> list[tuple[int, int]]:
    """允许LEaP模板重排，按残基归属/名称/元素唯一映射输入与准备重原子。"""
    def indexed(residues):
        result = {}
        for residue_index, residue in enumerate(residues):
            for atom in residue.atoms:
                if atom.atomic_number <= 1:
                    continue
                key = (residue_index, residue.name, atom.name, atom.atomic_number)
                if key in result:
                    raise ValueError("重原子身份重复，不能建立唯一映射")
                result[key] = atom.idx
        return result
    prepared = indexed(prepared_residues)
    original = indexed(input_residues)
    if prepared.keys() != original.keys():
        raise ValueError("重原子身份/残基归属与输入不符")
    return [(original[key], prepared[key]) for key in sorted(original)]


def compare_structures(source, converted) -> dict:
    if len(source.atoms) != len(converted.atoms) or len(source.residues) != len(converted.residues):
        raise ValueError("转换前后原子/残基数不一致")
    def labels(structure):
        residue_index = {id(residue): index for index, residue in enumerate(structure.residues)}
        return [(a.name, a.atomic_number, a.residue.name, residue_index[id(a.residue)]) for a in structure.atoms]
    if labels(source) != labels(converted):
        raise ValueError("转换原子顺序/元素/残基映射不一致")
    def edges(structure):
        return {tuple(sorted((b.atom1.idx, b.atom2.idx))) for b in structure.bonds}
    if edges(source) != edges(converted):
        raise ValueError("转换键连接不一致")
    for attribute, tolerance in (("mass", 1e-5), ("charge", 1e-7)):
        a = np.array([getattr(atom, attribute) for atom in source.atoms])
        b = np.array([getattr(atom, attribute) for atom in converted.atoms])
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)) or not np.allclose(a, b, rtol=0, atol=tolerance):
            raise ValueError(f"转换{attribute}不一致")
    charge = float(sum(atom.charge for atom in source.atoms))
    if abs(charge) > 1e-6 or abs(charge - sum(atom.charge for atom in converted.atoms)) > 1e-6:
        raise ValueError("中和后体系总电荷或转换电荷不符")
    for name, tolerance in (("coordinates", 1e-5), ("box", 1e-5)):
        a, b = np.asarray(getattr(source, name)), np.asarray(getattr(converted, name))
        if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)) or not np.allclose(a, b, rtol=0, atol=tolerance):
            raise ValueError(f"转换{name}不一致")
    return {"atom_count": len(source.atoms), "residue_count": len(source.residues),
            "bond_count": len(source.bonds), "net_charge_e": charge, "mapping_check": "passed",
            "parameter_energy_equivalence": "NOT_VERIFIED", "scientific_validation": "NOT_RUN"}


def validate_prepared_candidate(structure, input_structure) -> dict:
    """固定1L2Y候选的组成/电荷/重原子/盒门禁，尚不验证势能参数等价。"""
    protein = list(structure.residues[:20])
    if len(input_structure.residues) != 20 or [r.name for r in protein] != [r.name for r in input_structure.residues]:
        raise ValueError("准备后的20残基序列与输入不符")
    ions = [r for r in structure.residues[20:] if r.name == "Cl-"]
    waters = [r for r in structure.residues[20:] if r.name == "WAT"]
    if len(ions) != 1 or len(ions[0].atoms) != 1 or ions[0].atoms[0].atomic_number != 17:
        raise ValueError("候选必须恰有一个Cl-中和离子")
    if not waters or len(protein) + len(waters) + 1 != len(structure.residues):
        raise ValueError("候选出现非预期溶剂/非标准残基")
    if any(sorted(a.atomic_number for a in water.atoms) != [1, 1, 8] for water in waters):
        raise ValueError("候选水组成不是三点水")
    protein_atoms = [a for r in protein for a in r.atoms]
    if abs(sum(a.charge for a in protein_atoms) - 1.0) > 1e-5 or abs(ions[0].atoms[0].charge + 1.0) > 1e-5:
        raise ValueError("候选蛋白+1/Cl-电荷不符合批准")
    heavy = [a for a in protein_atoms if a.atomic_number > 1]
    if len(heavy) != 154:
        raise ValueError("重原子映射不符合公开1L2Y输入")
    mapping = heavy_atom_correspondence(protein, input_structure.residues)
    observed = np.asarray(structure.coordinates)[[prepared for _, prepared in mapping]]
    original = np.asarray(input_structure.coordinates)[[source for source, _ in mapping]]
    if not np.allclose(observed - observed[0], original - original[0], rtol=0, atol=1e-4):
        raise ValueError("体系准备改变了输入重原子的相对坐标")
    box = np.asarray(structure.box)
    if box.shape != (6,) or not np.all(np.isfinite(box)) or not np.allclose(box[3:], 90, rtol=0, atol=1e-5):
        raise ValueError("候选必须使用正交周期盒")
    extent = np.ptp(np.asarray(structure.coordinates)[[a.idx for a in protein_atoms]], axis=0)
    if np.any(box[:3] < extent + 24.0 - 0.01):
        raise ValueError("周期盒不满足12埃候选边距")
    return {"peptide_residues": 20, "heavy_atoms": 154, "chloride_ions": 1, "waters": len(waters),
            "protein_charge_e": float(sum(a.charge for a in protein_atoms)), "orthogonal_box": True,
            "heavy_atom_input_to_prepared_indices": mapping}


def preserve_orthogonal_gro_box(path: Path, box) -> None:
    """ParmEd GRO盒固定5位小数；显式以9位nm保留已验证正交盒。"""
    values = np.asarray(box)
    if (values.shape != (6,) or not np.all(np.isfinite(values)) or np.any(values[:3] <= 0)
            or not np.allclose(values[3:], 90, rtol=0, atol=1e-8)):
        raise ValueError("只能精确写出正交正尺寸盒")
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3 or len(lines[-1].split()) != 3:
        raise ValueError("GRO正交盒格式不符")
    lines[-1] = " ".join(f"{length / 10:.9f}" for length in values[:3])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    import parmed
    if parmed.__version__ != "4.3.0":
        raise RuntimeError("本候选只允许已锁定的干净ParmEd4.3.0")
    for name in ("system.top", "system.gro", "conversion.json"):
        if Path(name).exists():
            raise FileExistsError(name)
    original = parmed.load_file("system.prmtop", xyz="system.inpcrd")
    candidate_check = validate_prepared_candidate(original, parmed.load_file("input.pdb"))
    original.save("system.top", format="gromacs", overwrite=False)
    original.save("system.gro", format="gro", precision=8, overwrite=False)
    preserve_orthogonal_gro_box(Path("system.gro"), original.box)
    converted = parmed.load_file("system.top", xyz="system.gro")
    result = compare_structures(original, converted)
    result["candidate_composition"] = candidate_check
    result["parmed_version"] = parmed.__version__
    Path("conversion.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
