"""当前固定Demo的受信程序注册和可组合阶段计划；不执行科学程序。"""
from pathlib import Path
import re
from md_agent.compute import TrustedProgram
from md_agent.schemas.job import ExecutionPlan, ExpectedOutput, InputFile, ResourceRequest
from .contracts import digest, inside


def render_tleap() -> str:
    """只对应已提交审批的ff14SB/TIP3P/Cl-候选，不能用于任意体系。"""
    return ("source leaprc.protein.ff14SB\nsource leaprc.water.tip3p\n"
            "mol = loadpdb input.pdb\ncheck mol\ncharge mol\n"
            "solvateBox mol TIP3PBOX 12.0\naddIons mol Cl- 1\ncheck mol\ncharge mol\n"
            "saveAmberParm mol system.prmtop system.inpcrd\nsavePdb mol system.pdb\nquit\n")


def registry(tleap: Path, amber: Path | None, gromacs: Path, python: Path, *, threads: int, gpu: bool):
    if type(threads) is not int or not 1 <= threads <= 4 or type(gpu) is not bool:
        raise ValueError("线程/GPU注册设置不合法")
    def empty(arguments):
        return arguments == ()
    grompp_arguments = {
        checkpoint + reference + index
        for checkpoint in ((), ("-t", "start.cpt"))
        for reference in ((), ("-r", "reference.gro"))
        for index in ((), ("-n", "index.ndx"))
    }
    amber_args = ("-i", "control.in", "-p", "system.prmtop", "-c", "start.rst7", "-o", "md.out",
                  "-r", "final.rst7", "-x", "trajectory.nc", "-inf", "md.info")
    programs = {
        "tleap": TrustedProgram(str(tleap.resolve()), ("-f", "prepare.in"), empty),
        # Preserve the selected virtual environment when its interpreter is a symlink.
        "convert": TrustedProgram(str(python.absolute()), (str(Path(__file__).with_name("convert.py")),), empty),
        "grompp": TrustedProgram(str(gromacs.resolve()), ("grompp", "-f", "control.mdp", "-c", "start.gro",
                                   "-p", "system.top", "-o", "run.tpr", "-po", "processed.mdp"),
                                  lambda arguments: arguments in grompp_arguments),
        "gromacs": TrustedProgram(str(gromacs.resolve()), ("mdrun", "-s", "run.tpr", "-deffnm", "md",
                                   "-ntmpi", "1", "-ntomp", str(threads), "-nb", "gpu" if gpu else "cpu"), empty),
    }
    if amber is not None:
        programs["amber"] = TrustedProgram(str(amber.resolve()), amber_args, empty)
    return programs


def plan_stage(root: Path, program_id: str, candidate_sha256: str, inputs: dict[str, str],
               outputs: tuple[str, ...], resources: ResourceRequest, *, arguments: tuple[str, ...] = ()) -> ExecutionPlan:
    """source相对root；destination固定在job内，输入摘要在提交与收集时重查。"""
    refs = tuple(InputFile(source=source, destination=destination, sha256=digest(inside(root, source)))
                 for destination, source in inputs.items())
    return ExecutionPlan(purpose="scientific_protocol", environment_id="demo-local", program_id=program_id,
                         arguments=arguments, spec_sha256=candidate_sha256, inputs=refs,
                         outputs=tuple(ExpectedOutput(path=name, role="native_stage_output", media_type="application/octet-stream")
                                       for name in outputs), resources=resources)


def amber_stage_plan(root: Path, candidate_sha256: str, control: str, topology: str, restart: str,
                     resources: ResourceRequest, *, dynamics: bool) -> ExecutionPlan:
    """AMBER始终消费原生rst7；动态阶段另要求NetCDF轨迹，不把最小化当轨迹。"""
    outputs = ("md.out", "final.rst7") + (("trajectory.nc",) if dynamics else ())
    return plan_stage(root, "amber", candidate_sha256,
                      {"control.in": control, "system.prmtop": topology, "start.rst7": restart}, outputs, resources)


def grompp_stage_plan(root: Path, candidate_sha256: str, control: str, topology: str, coordinates: str,
                      resources: ResourceRequest, *, continuation: bool, checkpoint: str | None = None,
                      auxiliary_inputs: dict[str, str] | None = None, reference: str | None = None,
                      index: str | None = None) -> ExecutionPlan:
    """显式列出辅助输入的目的→源路径；不解析include，也不证明参数包完整。

    checkpoint用于新阶段初始化坐标/速度，不等同mdrun -cpi的精确恢复。
    """
    if continuation != (checkpoint is not None):
        raise ValueError("continuation与checkpoint必须一致")
    inputs = {"control.mdp": control, "system.top": topology, "start.gro": coordinates}
    arguments = ()
    if checkpoint is not None:
        inputs["start.cpt"] = checkpoint
        arguments += ("-t", "start.cpt")
    if reference is not None:
        inputs["reference.gro"] = reference
        arguments += ("-r", "reference.gro")
    if index is not None:
        inputs["index.ndx"] = index
        arguments += ("-n", "index.ndx")
    reserved = {"control.mdp", "system.top", "start.gro", "start.cpt", "reference.gro", "index.ndx"}
    if auxiliary_inputs is not None:
        if any(destination.casefold() in reserved for destination in auxiliary_inputs):
            raise ValueError("辅助输入不能覆盖保留输入目的名")
        inputs.update(auxiliary_inputs)
    return plan_stage(root, "grompp", candidate_sha256, inputs, ("run.tpr", "processed.mdp"), resources,
                      arguments=arguments)


def gromacs_stage_plan(root: Path, candidate_sha256: str, tpr: str, resources: ResourceRequest,
                      *, dynamics: bool) -> ExecutionPlan:
    outputs = ("md.log", "md.gro", "md.edr") + (("md.cpt", "md.xtc") if dynamics else ())
    return plan_stage(root, "gromacs", candidate_sha256, {"run.tpr": tpr}, outputs, resources)


def validate_native_log(engine: str, path: Path, *, expected_steps: int | None = None) -> dict:
    """有限日志门禁；不代替拓扑/轨迹/温压/能量物理检查。"""
    text = path.read_text(encoding="utf-8", errors="replace")
    failures = re.findall(r"(?im)^.*(?:\bNaN\b|\bInfinity\b|SHAKE.*(?:fail|error)|LINCS WARNING|Fatal error).*$", text)
    if failures:
        raise ValueError("原生日志含非有限值或约束/致命错误：" + failures[0])
    if engine == "amber":
        steps = [int(value) for value in re.findall(r"NSTEP\s*=\s*(\d+)", text)]
        if expected_steps is not None and (not steps or max(steps) != expected_steps):
            raise ValueError("AMBER步数未达到计划")
        if "TIMINGS" not in text:
            raise ValueError("AMBER日志无正常完成标记")
    elif engine == "gromacs":
        if "Finished mdrun" not in text:
            raise ValueError("GROMACS日志无正常完成标记")
        # 精确动力学时长应从真实轨迹读取；不以最后一条能量日志推断。
    else:
        raise ValueError("不支持引擎")
    return {"sha256": digest(path), "log_check": "passed", "trajectory_validation": "NOT_RUN",
            "scientific_validation": "NOT_RUN"}
