"""显式原生控制参数与确定性文本渲染；调用者负责协议审批，模块不执行计算。"""

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, ValidationInfo, model_validator

from md_agent.schemas.core import ContractModel, PositiveFloat, PositiveInt

Mask = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_:,@!*&|().+<>= -]+$", min_length=1, max_length=256)]
Group = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$", min_length=1)]
Seed = Annotated[int, Field(gt=0, le=2147483647)]


class NativeSettings(ContractModel):
    @model_validator(mode="before")
    @classmethod
    def reject_boolean_numbers(cls, value, info: ValidationInfo):
        # 数字 Literal 的 True==1 不适用于原生参数。
        def has_bool(item):
            if isinstance(item, bool):
                return True
            if isinstance(item, ContractModel):
                return has_bool(item.__dict__)
            if isinstance(item, dict):
                return any(has_bool(child) for child in item.values())
            if isinstance(item, (tuple, list)):
                return any(has_bool(child) for child in item)
            return False
        if has_bool(value):
            raise ValueError("原生参数不接受布尔数值")
        # before 校验器接到 JSON 解码后的 list；只恢复 JSON 数组到本契约 tuple，
        # Python 调用仍保留 strict tuple 要求，不接受隐式转换。
        if info.mode == "json" and isinstance(value, dict):
            value = dict(value)
            for key in ("tc_grps", "tau_t", "ref_t", "ref_p", "compressibility"):
                if isinstance(value.get(key), list):
                    value[key] = tuple(value[key])
        return value


class AmberEwald(NativeSettings):
    ew_type: Literal[0]
    order: Annotated[int, Field(ge=3)]
    dsum_tol: Annotated[float, Field(gt=0, lt=1)]
    nbflag: Literal[1]
    skinnb: PositiveFloat
    vdwmeth: Literal[0, 1]
    netfrc: Literal[0, 1]
    eedmeth: Literal[1, 2, 3]
    nfft1: PositiveInt | None
    nfft2: PositiveInt | None
    nfft3: PositiveInt | None

    @model_validator(mode="after")
    def complete_grid(self) -> Self:
        values = (self.nfft1, self.nfft2, self.nfft3)
        if any(v is None for v in values) and not all(v is None for v in values):
            raise ValueError("PME 网格必须全部指定或全部标为自动解析")
        return self


class AmberCommon(NativeSettings):
    cut: PositiveFloat
    ntb: Literal[1, 2]
    ntpr: PositiveInt
    ntc: Literal[1, 2]
    ntf: Literal[1, 2]
    ntr: Literal[0, 1]
    restraint_wt: PositiveFloat | None
    restraintmask: Mask | None
    ewald: AmberEwald

    @model_validator(mode="after")
    def restraint_consistency(self) -> Self:
        if bool(self.ntr) != (self.restraint_wt is not None and self.restraintmask is not None):
            raise ValueError("ntr 与 restraint_wt/restraintmask 不一致")
        if not self.ntr and (self.restraint_wt is not None or self.restraintmask is not None):
            raise ValueError("无约束时不得残留 restraint 设置")
        if self.ntc != self.ntf:
            raise ValueError("本实现仅支持一致的 ntc/ntf 1或2组合")
        return self


class AmberMinimization(AmberCommon):
    imin: Literal[1]
    maxcyc: PositiveInt
    ncyc: Annotated[int, Field(ge=0)]
    ntmin: Literal[1, 2]
    dx0: PositiveFloat
    drms: PositiveFloat

    @model_validator(mode="after")
    def cycles(self) -> Self:
        if self.ncyc > self.maxcyc or self.ntb != 1:
            raise ValueError("最小化需 ncyc<=maxcyc 且 ntb=1")
        if self.ewald.netfrc != 0:
            raise ValueError("最小化要求 netfrc=0，保留能量梯度")
        return self


class AmberDynamics(AmberCommon):
    imin: Literal[0]
    nstlim: PositiveInt
    dt: PositiveFloat
    irest: Literal[0, 1]
    ntx: Literal[1, 5]
    ntt: Literal[3]
    gamma_ln: PositiveFloat
    temp0: PositiveFloat
    tempi: PositiveFloat | None
    ig: Seed
    ntp: Literal[0, 1]
    barostat: Literal[1, 2] | None
    pres0: PositiveFloat | None
    taup: PositiveFloat | None
    mcbarint: PositiveInt | None
    tol: PositiveFloat
    nscm: PositiveInt
    ntwx: PositiveInt
    ntwr: PositiveInt
    ioutfm: Literal[1]
    ntxo: Literal[2]
    iwrap: Literal[0]

    @model_validator(mode="after")
    def dynamics_consistency(self) -> Self:
        if (self.irest, self.ntx) not in ((0, 1), (1, 5)):
            raise ValueError("本实现只支持新速度(irest=0,ntx=1)或重启(1,5)")
        if (self.irest == 0) != (self.tempi is not None):
            raise ValueError("新速度需要 tempi，重启不得重指定 tempi")
        if self.ntp == 0:
            if self.ntb != 1 or any(v is not None for v in (self.barostat, self.pres0, self.taup, self.mcbarint)):
                raise ValueError("NVT 原生压力设置不一致")
        else:
            if self.ntb != 2 or self.barostat is None or self.pres0 is None:
                raise ValueError("NPT 原生压力设置不完整")
            if self.barostat == 2 and (self.mcbarint is None or self.taup is not None):
                raise ValueError("MC barostat 需要 mcbarint，不接受作为其时间常数的 taup")
            if self.barostat == 1 and (self.taup is None or self.mcbarint is not None):
                raise ValueError("Berendsen barostat 需要 taup，不接受 mcbarint")
        if max(self.ntwx, self.ntpr, self.ntwr) > self.nstlim:
            raise ValueError("本 Demo 输出周期不能超过阶段步数")
        return self


class GromacsCommon(NativeSettings):
    cutoff_scheme: Literal["Verlet"]
    nstlist: PositiveInt
    rlist: PositiveFloat
    verlet_buffer_tolerance: Literal[-1]
    coulombtype: Literal["PME"]
    coulomb_modifier: Literal["None", "Potential-shift"]
    rcoulomb: PositiveFloat
    vdwtype: Literal["Cut-off"]
    vdw_modifier: Literal["None", "Potential-shift", "force-switch"]
    rvdw: PositiveFloat
    rvdw_switch: PositiveFloat | None = None
    DispCorr: Literal["EnerPres", "no"]
    pbc: Literal["xyz"]
    constraints: Literal["none", "h-bonds"]
    pme_order: Annotated[int, Field(ge=3)]
    fourierspacing: PositiveFloat
    ewald_rtol: Annotated[float, Field(gt=0, lt=1)]

    @model_validator(mode="after")
    def cutoffs(self) -> Self:
        if self.rlist < max(self.rcoulomb, self.rvdw):
            raise ValueError("显式 rlist 不得小于 rcoulomb/rvdw")
        if self.vdw_modifier == "force-switch":
            if self.rvdw_switch is None or self.rvdw_switch >= self.rvdw:
                raise ValueError("force-switch 需要显式 0 < rvdw-switch < rvdw")
        elif self.rvdw_switch is not None:
            raise ValueError("仅 force-switch 接受 rvdw-switch")
        return self


class GromacsMinimization(GromacsCommon):
    integrator: Literal["steep"]
    nsteps: PositiveInt
    emtol: PositiveFloat
    emstep: PositiveFloat


class GromacsDynamics(GromacsCommon):
    integrator: Literal["md", "sd"]
    dt: PositiveFloat
    nsteps: PositiveInt
    tcoupl: Literal["V-rescale", "no"]
    tc_grps: Annotated[tuple[Group, ...], Field(min_length=1)]
    tau_t: Annotated[tuple[PositiveFloat, ...], Field(min_length=1)]
    ref_t: Annotated[tuple[PositiveFloat, ...], Field(min_length=1)]
    pcoupl: Literal["no", "C-rescale", "Parrinello-Rahman"]
    pcoupltype: Literal["isotropic", "semiisotropic"] | None
    tau_p: PositiveFloat | None
    ref_p: PositiveFloat | tuple[PositiveFloat, PositiveFloat] | None
    compressibility: PositiveFloat | tuple[PositiveFloat, PositiveFloat] | None
    continuation: Literal["yes", "no"]
    gen_vel: Literal["yes", "no"]
    gen_temp: PositiveFloat | None
    gen_seed: Seed | None
    ld_seed: Seed
    nstxout_compressed: PositiveInt
    nstenergy: PositiveInt
    nstlog: PositiveInt
    nstcalcenergy: PositiveInt
    nstxout: Literal[0]
    nstvout: Literal[0]
    nstfout: Literal[0]
    compressed_x_precision: PositiveFloat
    constraint_algorithm: Literal["lincs"]
    lincs_iter: PositiveInt
    lincs_order: PositiveInt
    comm_mode: Literal["Linear", "None"]
    nstcomm: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def dynamics_consistency(self) -> Self:
        if len(self.tc_grps) != len(self.tau_t) or len(self.tc_grps) != len(self.ref_t):
            raise ValueError("温度耦合组及对应参数长度不同")
        if len(set(self.tc_grps)) != len(self.tc_grps):
            raise ValueError("重复温度耦合组")
        if self.integrator == "sd" and self.tcoupl != "no":
            raise ValueError("sd 不另设温度耦合器")
        if self.integrator == "md" and self.tcoupl == "no":
            raise ValueError("本 Demo NVT/NPT 的 md 需要显式温度耦合")
        pressure = (self.pcoupltype, self.tau_p, self.ref_p, self.compressibility)
        if self.pcoupl == "no" and any(v is not None for v in pressure):
            raise ValueError("无压力耦合时不接受压力控制设置")
        if self.pcoupl != "no" and any(v is None for v in pressure):
            raise ValueError("压力耦合设置不完整")
        if self.pcoupltype == "isotropic" and any(isinstance(v, tuple) for v in (self.ref_p, self.compressibility)):
            raise ValueError("isotropic 的 ref-p 和 compressibility 必须为标量")
        if self.pcoupltype == "semiisotropic" and not all(isinstance(v, tuple) for v in (self.ref_p, self.compressibility)):
            raise ValueError("semiisotropic 的 ref-p 和 compressibility 必须各含 xy、z 两个分量")
        if self.gen_vel == "yes":
            if self.integrator != "md" or self.continuation != "no" or self.gen_temp is None or self.gen_seed is None:
                raise ValueError("速度生成需要 md、新阶段、温度与独立 gen-seed")
        elif self.gen_temp is not None or self.gen_seed is not None:
            raise ValueError("不生成速度时不得提供 gen-temp/gen-seed")
        if max(self.nstxout_compressed, self.nstenergy, self.nstlog) > self.nsteps:
            raise ValueError("输出周期不能超过阶段步数")
        if self.nstenergy % self.nstcalcenergy or self.nstlog % self.nstcalcenergy:
            raise ValueError("能量和日志周期必须是 nstcalcenergy 的整数倍")
        if (self.comm_mode == "None") != (self.nstcomm == 0):
            raise ValueError("关闭 COM 速度移除需 comm-mode=None、nstcomm=0")
        return self


def _scalar(value: int | float | str) -> str:
    return str(value)


def render_amber(settings: AmberMinimization | AmberDynamics) -> str:
    if not isinstance(settings, (AmberMinimization, AmberDynamics)):
        raise TypeError("仅接受已类型化 AMBER 控制参数")
    settings = type(settings).model_validate(settings)
    lines = ["MD Research Agent DRAFT input; scientific approval required", "&cntrl"]
    for key, value in settings.model_dump(exclude={"ewald"}).items():
        if value is not None:
            encoded = f"'{value}'" if isinstance(value, str) else _scalar(value)
            lines.append(f"  {key} = {encoded},")
    lines.extend(("/", "&ewald"))
    lines.extend(f"  {key} = {_scalar(value)}," for key, value in settings.ewald.model_dump().items() if value is not None)
    return "\n".join([*lines, "/", ""])


def render_gromacs(settings: GromacsMinimization | GromacsDynamics) -> str:
    if not isinstance(settings, (GromacsMinimization, GromacsDynamics)):
        raise TypeError("仅接受已类型化 GROMACS 控制参数")
    settings = type(settings).model_validate(settings)
    lines = ["; MD Research Agent DRAFT input; scientific approval required"]
    for key, value in settings.model_dump().items():
        if value is not None:
            encoded = " ".join(_scalar(item) for item in value) if isinstance(value, tuple) else _scalar(value)
            lines.append(f"{key.replace('_', '-')} = {encoded}")
    return "\n".join([*lines, ""])
