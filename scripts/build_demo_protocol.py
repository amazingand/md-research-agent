"""生成待批准的双引擎原生输入，不读取拓扑、不执行引擎。

生成的输入以当前源码及公开文档计算 SHA-256。
运行：python scripts/build_demo_protocol.py --output-dir examples/peptide_demo/protocol
复核：同一命令添加 --check；默认拒绝覆盖任何已有目录内容。
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from md_agent.engines.native import (  # noqa: E402 — 独立脚本先加入项目 src
    AmberDynamics, AmberEwald, AmberMinimization, GromacsDynamics, GromacsMinimization,
    render_amber, render_gromacs,
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def candidate_settings():
    """这些明确候选值来自协议草案和手册，不是库层科学默认值。"""
    ewald = dict(ew_type=0, order=4, dsum_tol=1e-5, nbflag=1, skinnb=2.0,
                 vdwmeth=1, netfrc=0, eedmeth=1, nfft1=None, nfft2=None, nfft3=None)
    amber = dict(cut=8.0, ntb=1, ntpr=100, ntc=1, ntf=1, ntr=0,
                 restraint_wt=None, restraintmask=None, ewald=AmberEwald(**ewald))
    gromacs = dict(cutoff_scheme="Verlet", nstlist=10, rlist=1.0, verlet_buffer_tolerance=-1,
                   coulombtype="PME", coulomb_modifier="None", rcoulomb=0.8,
                   vdwtype="Cut-off", vdw_modifier="None", rvdw=0.8, DispCorr="EnerPres",
                   pbc="xyz", constraints="none", pme_order=4, fourierspacing=0.1, ewald_rtol=1e-5)
    result = [
        ("amber/minimize.in", AmberMinimization(**amber, imin=1, maxcyc=5000, ncyc=5000,
                                              ntmin=2, dx0=0.01, drms=0.1)),
        ("gromacs/minimize.mdp", GromacsMinimization(**gromacs, integrator="steep", nsteps=5000,
                                                   emtol=1000.0, emstep=0.01)),
    ]
    for index, base_seed in enumerate((1101, 2201, 3301), start=1):
        for stage_index, (stage, steps) in enumerate((("nvt_adapt", 100000), ("npt_adapt", 200000),
                                                      ("nvt_production", 200000)), start=1):
            first = stage_index == 1
            pressure = stage_index == 2
            a = amber | dict(ntc=2, ntf=2, ntb=2 if pressure else 1,
                             ewald=AmberEwald(**(ewald | {"netfrc": 1})))
            am = AmberDynamics(**a, imin=0, nstlim=steps, dt=0.001, irest=0 if first else 1,
                               ntx=1 if first else 5, ntt=3, gamma_ln=0.5, temp0=282.0,
                               tempi=282.0 if first else None, ig=base_seed + stage_index * 10000,
                               ntp=1 if pressure else 0, barostat=2 if pressure else None,
                               pres0=1.0 if pressure else None, taup=None,
                               mcbarint=100 if pressure else None, tol=1e-6, nscm=1000,
                               ntwx=1000, ntwr=10000, ioutfm=1, ntxo=2, iwrap=0)
            gm = GromacsDynamics(**(gromacs | {"constraints": "h-bonds"}),
                                  integrator="sd", dt=0.001, nsteps=steps, tcoupl="no",
                                  tc_grps=("System",), tau_t=(2.0,), ref_t=(282.0,),
                                  pcoupl="C-rescale" if pressure else "no",
                                  pcoupltype="isotropic" if pressure else None,
                                  tau_p=5.0 if pressure else None, ref_p=1.0 if pressure else None,
                                  compressibility=4.5e-5 if pressure else None,
                                  continuation="no" if first else "yes", gen_vel="no",
                                  gen_temp=None, gen_seed=None, ld_seed=base_seed + stage_index * 10000 + 100000,
                                  nstxout_compressed=1000, nstenergy=100, nstlog=100, nstcalcenergy=100,
                                  nstxout=0, nstvout=0, nstfout=0, compressed_x_precision=10000.0,
                                  constraint_algorithm="lincs", lincs_iter=2, lincs_order=4,
                                  comm_mode="None", nstcomm=0)
            result.extend(((f"amber/replica-{index}/{stage}.in", am),
                           (f"gromacs/replica-{index}/{stage}.mdp", gm)))
    return result


def build_documents():
    files = {}
    settings = []
    for filename, model in candidate_settings():
        text = render_amber(model) if filename.startswith("amber/") else render_gromacs(model)
        files[filename] = text.encode("utf-8")
        settings.append(dict(path=filename, model=type(model).__name__, parameters=model.model_dump(mode="json")))
    metadata = dict(
        protocol_id="trp-cage-example-draft", status="PLANNED", approved=False,
        execution_readiness="blocked_pending_protocol_approval_and_system_validation",
        structure="examples/peptide_demo/input/1L2Y.model1.pdb", source_protocol="docs/DEMO_PROTOCOL_DRAFT.md",
        force_field_candidate="ff14SB/TIP3P; shared AMBER topology converted by ParmEd",
        target="chain A residues 2-8; full chain A 1-20 retained", settings=settings,
        required_artifacts_not_generated=["validated prmtop/inpcrd", "validated GROMACS top/gro",
                                          "atom mapping and conversion evidence", "native version/build evidence",
                                          "selected-engine system validation", "study-specific approval"],
        explicit_candidate_choices={
            "amber_pme": "order=4, dsum_tol=1e-5, grid automatically resolved from actual box; actual grid must be logged",
            "gromacs_pme": "pme-order=4, fourierspacing=0.1 nm, ewald-rtol=1e-5; not a claim of equal force accuracy",
            "gromacs_neighbor_list": "manual rlist=1.0 nm, buffer tolerance=-1, nstlist=10; validate forces and drift before production",
            "dispersion": "Amber vdwmeth=1 and GROMACS DispCorr=EnerPres; check exclusions and corrections in the selected topology",
            "potential_modifiers": "GROMACS coulomb-modifier=None and vdw-modifier=None for unshifted potentials",
            "minimization": "Amber drms=0.1 kcal/mol/Angstrom RMS gradient; GROMACS emtol=1000 kJ/mol/nm maximum force; not equivalent criteria",
            "gromacs_initial_velocities": "SD gen-vel=no: starting gro must contain no velocities, thus zero initial velocities before stochastic thermalization; differs from Amber Maxwell initialization",
            "center_of_mass": "Amber Langevin nscm=1000 resets COM coordinates, not velocities; GROMACS comm-mode=None/nstcomm=0 disables COM velocity removal",
            "constraints": "Amber SHAKE tol=1e-6; GROMACS LINCS order4/iter2 plus topology SETTLE; different algorithms",
            "restart": "Amber restart irest=1/ntx=5; GROMACS next stage needs previous full checkpoint passed to grompp; MDP alone is insufficient",
        },
        limitations=["No topology or native execution has occurred.", "All numerical candidates require protocol approval.",
                     "No numerical equivalence or scientific convergence claim.",
                     "200 ps production describes only a short observation window."])
    files["candidate_parameters.json"] = json_bytes(metadata)
    sources = ["docs/DEMO_PROTOCOL_DRAFT.md", "examples/peptide_demo/input/1L2Y.model1.pdb",
               "src/md_agent/engines/native.py", "scripts/build_demo_protocol.py"]
    manifest = dict(protocol_id=metadata["protocol_id"], status="PLANNED", simulation="NOT_RUN",
                    sources=[dict(path=path, sha256=digest((ROOT / path).read_bytes())) for path in sources],
                    files=[dict(path=path, size_bytes=len(data), sha256=digest(data)) for path, data in sorted(files.items())])
    files["manifest.json"] = json_bytes(manifest)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = build_documents()
    if args.check:
        for path, content in files.items():
            if (args.output_dir / path).read_bytes() != content:
                raise ValueError(f"草案内容或来源摘要改变：{path}")
        actual = {path.relative_to(args.output_dir).as_posix() for path in args.output_dir.rglob("*") if path.is_file()}
        if actual != set(files):
            raise ValueError("草案目录包含多余或缺失文件")
    else:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise FileExistsError("拒绝覆盖既有草案；请使用新目录或 --check")
        for path, content in files.items():
            target = args.output_dir / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    print(json.dumps(dict(status="VERIFIED_DRAFT_CONTENT" if args.check else "DRAFT_GENERATED",
                          native_files=20, total_files=len(files), simulations="NOT_RUN")))


if __name__ == "__main__":
    main()
