"""核对标准AMBER→GROMACS参数保存，不声明有效势能或力等价。"""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

UNSUPPORTED_TERMS = ("rb_torsions", "urey_bradleys", "impropers", "cmaps", "trigonal_angles",
                     "out_of_plane_bends", "pi_torsions", "stretch_bends", "torsion_torsions",
                     "chiral_frames", "multipole_frames")


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} 必须为有限实数")
    return float(value)


def _pair(a, b):
    return tuple(sorted((a.idx, b.idx)))


def _path(atoms):
    indices = tuple(atom.idx for atom in atoms)
    return min(indices, indices[::-1])


def _terms(dihedral):
    value = dihedral.type
    if value is None:
        raise ValueError("二面角缺少参数")
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _parameters(structure):
    if getattr(structure, "unknown_functional", False):
        raise ValueError("存在未识别的函数形式")
    for name in UNSUPPORTED_TERMS:
        if getattr(structure, name, ()):
            raise ValueError(f"不支持的参数项：{name}")
    if getattr(structure, "combining_rule", "lorentz") != "lorentz" or structure.nrexcl != 3:
        raise ValueError("当前只支持Lorentz-Berthelot组合与nrexcl=3")
    defaults = getattr(structure, "defaults", None)
    if defaults is not None and (defaults.nbfunc != 1 or defaults.comb_rule != 2):
        raise ValueError("只支持12-6 Lennard-Jones与GROMACS comb-rule=2")
    if hasattr(structure, "has_NBFIX") and structure.has_NBFIX():
        raise ValueError("不支持NBFIX/独立非键参数覆盖")
    result = {key: {} for key in ("atoms", "bonds", "angles", "proper", "periodic_improper", "pairs14")}
    for index, atom in enumerate(structure.atoms):
        if atom.idx != index or atom.atomic_number <= 0:
            raise ValueError("需要连续原子索引与真实元素；不支持虚拟位点")
        if getattr(atom.atom_type, "nbfix", {}):
            raise ValueError("不支持NBFIX原子类型")
        identity = (atom.name, atom.atomic_number, atom.residue.name, atom.residue.idx)
        numeric = tuple(_finite(getattr(atom, field), field) for field in
                        ("mass", "charge", "rmin", "epsilon", "rmin_14", "epsilon_14"))
        if numeric[0] <= 0 or min(numeric[2:]) < 0:
            raise ValueError("质量必须为正，LJ长度/井深不能为负")
        result["atoms"][index] = (identity, numeric)
    adjacency = defaultdict(set)
    for bond in structure.bonds:
        if bond.type is None or getattr(bond, "funct", 1) != 1:
            raise ValueError("只支持有参数的谐键")
        key = _pair(bond.atom1, bond.atom2)
        if key in result["bonds"]:
            raise ValueError("重复键")
        result["bonds"][key] = (_finite(bond.type.k, "bond.k"), _finite(bond.type.req, "bond.req"))
        adjacency[key[0]].add(key[1])
        adjacency[key[1]].add(key[0])
    for angle in structure.angles:
        if angle.type is None or getattr(angle, "funct", 1) != 1:
            raise ValueError("只支持有参数的谐角")
        key = _path((angle.atom1, angle.atom2, angle.atom3))
        if key in result["angles"]:
            raise ValueError("重复角")
        result["angles"][key] = (_finite(angle.type.k, "angle.k"), _finite(angle.type.theteq, "angle.theta"))
    _add_torsions_and_pairs(structure, result)
    result["exclusions"] = _exclusions(structure, adjacency)
    return result


def _add_torsions_and_pairs(structure, result):
    generated_pairs = {}
    for dihedral in structure.dihedrals:
        improper = bool(dihedral.improper)
        function = getattr(dihedral, "funct", 4 if improper else 1)
        if function not in ((4,) if improper else (1, 9)):
            raise ValueError("只支持proper周期函数1/9和periodic improper函数4")
        key = _path((dihedral.atom1, dihedral.atom2, dihedral.atom3, dihedral.atom4))
        category = "periodic_improper" if improper else "proper"
        bucket = result[category].setdefault(key, [])
        for term in _terms(dihedral):
            values = tuple(_finite(getattr(term, field), f"torsion.{field}") for field in ("phi_k", "per", "phase"))
            if values[1] < 0 or not values[1].is_integer():
                raise ValueError("二面角周期必须为非负整数")
            bucket.append((values[1], values[2] % 360, values[0]))
            if not improper and not dihedral.ignore_end:
                scee, scnb = _finite(term.scee, "scee"), _finite(term.scnb, "scnb")
                if scee <= 0 or scnb <= 0:
                    raise ValueError("1-4缩放分母必须为正")
                pair = _pair(dihedral.atom1, dihedral.atom4)
                a, b = dihedral.atom1, dihedral.atom4
                values14 = (1 / scee, a.rmin_14 + b.rmin_14, math.sqrt(a.epsilon_14 * b.epsilon_14) / scnb)
                if pair in generated_pairs and any(not math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-12)
                                                   for x, y in zip(values14, generated_pairs[pair], strict=True)):
                    raise ValueError("同一1-4对具有冲突的缩放")
                generated_pairs[pair] = values14
    for category in ("proper", "periodic_improper"):
        for key in result[category]:
            result[category][key].sort()
    if structure.adjusts:
        for pair in structure.adjusts:
            if pair.type is None:
                raise ValueError("显式1-4对缺参数")
            key = _pair(pair.atom1, pair.atom2)
            if key in result["pairs14"]:
                raise ValueError("重复显式1-4对")
            result["pairs14"][key] = tuple(_finite(getattr(pair.type, field), f"pair.{field}")
                                           for field in ("chgscale", "rmin", "epsilon"))
    else:
        result["pairs14"] = generated_pairs


def _exclusions(structure, adjacency):
    exclusions = set()
    for atom in structure.atoms:
        frontier, reached = {atom.idx}, {atom.idx}
        for _ in range(3):
            frontier = {neighbor for node in frontier for neighbor in adjacency[node]} - reached
            reached.update(frontier)
        exclusions.update(tuple(sorted((atom.idx, other))) for other in reached if other != atom.idx)
        exclusions.update(_pair(atom, other) for other in atom.exclusion_partners)
    data = getattr(structure, "parm_data", {})
    if "NUMBER_EXCLUDED_ATOMS" in data and "EXCLUDED_ATOMS_LIST" in data:
        actual, cursor = set(), 0
        counts = data["NUMBER_EXCLUDED_ATOMS"]
        if len(counts) != len(structure.atoms) or any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("AMBER排除计数必须逐原子给出非负整数")
        for index, count in enumerate(data["NUMBER_EXCLUDED_ATOMS"]):
            for other in data["EXCLUDED_ATOMS_LIST"][cursor:cursor + count]:
                if type(other) is not int or not 0 <= other <= len(structure.atoms) or other == index + 1:
                    raise ValueError("AMBER排除表含无效原子索引")
                if other:
                    actual.add(tuple(sorted((index, other - 1))))
            cursor += count
        if cursor != len(data["EXCLUDED_ATOMS_LIST"]):
            raise ValueError("AMBER排除表长度不一致")
        exclusions = actual
    return exclusions


def compare_parameter_structures(source, converted, *, relative_tolerance=1e-6, absolute_tolerance=1e-7):
    """仅核对参数表序列化保存；默认容差是工程精度，不是科学误差阈值。"""
    rtol, atol = _finite(relative_tolerance, "relative_tolerance"), _finite(absolute_tolerance, "absolute_tolerance")
    if rtol < 0 or atol < 0:
        raise ValueError("容差不能为负")
    before, after = _parameters(source), _parameters(converted)
    differences = []

    def same(a, b):
        if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
        return a == b

    for category in before:
        left, right = before[category], after[category]
        left_keys, right_keys = set(left), set(right)
        for key in sorted(left_keys - right_keys):
            differences.append({"category": category, "key": key, "kind": "missing_in_gromacs"})
        for key in sorted(right_keys - left_keys):
            differences.append({"category": category, "key": key, "kind": "extra_in_gromacs"})
        if category != "exclusions":
            for key in sorted(left_keys & right_keys):
                if not same(left[key], right[key]):
                    differences.append({"category": category, "key": key, "kind": "parameter_mismatch",
                                        "amber": left[key], "gromacs": right[key]})
    return {"status": "passed" if not differences else "failed", "parameter_tables_match": not differences,
            "counts": {key: {"amber": len(before[key]), "gromacs": len(after[key])} for key in before},
            "differences": differences, "relative_tolerance": rtol, "absolute_tolerance": atol,
            "units": {"distance": "angstrom", "energy": "kcal/mol", "angle": "degree",
                      "bond_k": "kcal/mol/angstrom^2; E=k*(r-req)^2",
                      "angle_k": "kcal/mol/radian^2; E=k*(theta-theta0)^2",
                      "torsion": "phi_k*(1+cos(periodicity*phi-phase)); phi_k kcal/mol",
                      "atom_rmin": "Rmin/2 in angstrom", "pair_rmin": "Rmin in angstrom",
                      "pair_chgscale": "multiplicative Coulomb scale; 1/SCEE"},
            "energy_force_equivalence": "NOT_VERIFIED", "scientific_validation": "NOT_RUN"}


def validate_parameter_files(amber_topology: str | Path, gromacs_topology: str | Path) -> dict:
    """比较FLEXIBLE参数分支，并披露默认SETTLE分支；不修改文件。"""
    import parmed
    if parmed.__version__ != "4.3.0":
        raise RuntimeError("本验证器只验收干净ParmEd4.3.0")
    amber_path, gromacs_path = Path(amber_topology).resolve(strict=True), Path(gromacs_topology).resolve(strict=True)
    raw = gromacs_path.read_text(encoding="utf-8")
    if re.search(r"(?m)^\s*#\s*include\b", raw):
        raise ValueError("当前文件入口只接受自包含拓扑，外部include尚未绑定来源")
    source = parmed.load_file(str(amber_path))
    flexible = parmed.gromacs.GromacsTopologyFile(str(gromacs_path), defines={"FLEXIBLE": "1"})
    result = compare_parameter_structures(source, flexible)
    result["provenance"] = {"parmed_version": parmed.__version__, "parmed_path": parmed.__file__,
                            "files": [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                      for path in (amber_path, gromacs_path)], "gromacs_defines_for_parameter_check": ["FLEXIBLE"]}
    has_settles = bool(re.search(r"(?m)^\s*\[\s*settles\s*\]", raw))
    result["constraint_branch"] = {"contains_settles": has_settles,
                                    "parameter_check_uses_flexible_branch": True,
                                    "effective_runtime_constraint_equivalence": "NOT_VERIFIED",
                                    "limitation": "FLEXIBLE仅用于读取保留的谐参数，不修改或启用实际输入。默认SETTLE与AMBER约束设置须另行审查。"}
    json.dumps(result, allow_nan=False)
    return result
