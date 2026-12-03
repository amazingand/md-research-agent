"""手工可复算的合成文件反例；不运行任何科学引擎。"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from md_agent.engines.native import AmberDynamics, AmberMinimization, GromacsDynamics, GromacsMinimization, render_gromacs
from md_agent.workflow.pipeline import ValidationRequest, bind_files
from md_agent.workflow.scientific import (NativeStageValidator, check_times, compare_processed_mdp,
                                         expected_frame_times, gromacs_dynamics_log, minimization_log,
                                         parse_binary_dump, reject_native_failures)

PROJECT = Path(__file__).resolve().parents[1]
CANDIDATE = json.loads((PROJECT / "examples/peptide_demo/protocol/candidate_parameters.json").read_text())


def settings(path, model):
    item = next(item for item in CANDIDATE["settings"] if item["path"] == path)
    return model.model_validate_json(json.dumps(item["parameters"]))


def dump(kind="tpr", *, count=2):
    header = (f"natoms = {count}\nnsteps = 2000\ninit-step = 0\ntinit = 0\ndt = 0.001\n"
              if kind == "tpr" else f"#atoms = {count}\nstep = 2000\nt = 2\n")
    return (header + "unrelated-force-table = inf\n"
            + "box[0]={2,0,0}\nbox[1]={0,2,0}\nbox[2]={0,0,2}\n"
            + "".join(f"x[{i}]={{{i * 0.1},0,0}}\nv[{i}]={{0.1,0.2,0.3}}\n" for i in range(count)))


class NumericalContracts(unittest.TestCase):
    def test_gromacs_fixed_width_and_average_are_distinct(self):
        labels = "".join(f"{label:>15}" for label in ("Potential", "Kinetic En.", "Total Energy", "Temperature", "Pres. DC (bar)"))
        text = f"Step Time\n2000 2.0\n{labels}\n-100 20 -80 222.794 -10\n"
        text += f"<====  A V E R A G E S  ====>\n{labels}\n-90 15 -75 171.587 -11\n"
        result = gromacs_dynamics_log(text, steps=2000, origin_ps=0, dt_ps=.001)
        self.assertEqual(result["records"][-1]["values"]["Temperature"], 222.794)
        with self.assertRaises(ValueError):
            gromacs_dynamics_log(text.replace("-100 20 -80 222.794 -10", "-100 20"), steps=2000, origin_ps=0, dt_ps=.001)

    def test_actual_cpt_flat_state_contract(self):
        text = "#atoms = 2\nstep = 2000\nt = 2\nbox[0]={2,0,0}\nbox[1]={0,2,0}\nbox[2]={0,0,2}\n"
        for key in ("x", "v"):
            text += f"{key} (6):\n" + "".join(f"{key}[{i}]= {i / 10}\n" for i in range(6))
        parsed = parse_binary_dump(text, "cpt", expected_atoms=2, require_velocities=True)
        np.testing.assert_allclose(parsed["coordinates_nm"], [[0, .1, .2], [.3, .4, .5]])
        for broken in (text.replace("x (6)", "x (5)"), text.replace("x[5]= 0.5\n", ""),
                       text + "x[5]= 0.5\n", text.replace("v[2]= 0.2", "v[2]= nan"),
                       text.replace("x[3]", "x[9]"), text + "x (6):\n"):
            with self.assertRaises(ValueError):
                parse_binary_dump(broken, "cpt", expected_atoms=2, require_velocities=True)

    def test_parameter_sentinel_does_not_hide_nonfinite_physics(self):
        sentinel = "   epsilon-rf                     = inf\n"
        self.assertEqual(len(reject_native_failures(sentinel, "gromacs")["allowed_parameter_sentinels"]), 1)
        for text in (sentinel + "Potential Energy = inf\n", sentinel + "Maximum force = nan\n",
                     "epsilon-rf = inf Potential = nan\n", "epsilon-rf = nan\n",
                     sentinel + "LINCS WARNING\n", sentinel + "Temperature = Infinity\n"):
            with self.assertRaises(ValueError):
                reject_native_failures(text, "gromacs")
        with self.assertRaises(ValueError):
            reject_native_failures(sentinel, "amber")

    def test_engine_specific_frame_window(self):
        np.testing.assert_array_equal(expected_frame_times("amber", steps=2500, stride=1000,
                                                         dt_ps=0.001, origin_ps=100), [101, 102])
        np.testing.assert_array_equal(expected_frame_times("gromacs", steps=2500, stride=1000,
                                                         dt_ps=0.001, origin_ps=0), [0, 1, 2, 2.5])

    def test_float32_time_rounding_is_not_time_offset(self):
        expected = np.array([0.1, 200.123456])
        check_times(expected.astype(np.float32), expected)
        for actual in (expected + 1, expected[:1], [float("nan"), 200.123456]):
            with self.assertRaises(ValueError):
                check_times(actual, expected)

    def test_dump_physical_whitelist_and_truncation(self):
        for kind in ("tpr", "cpt"):
            result = parse_binary_dump(dump(kind), kind, expected_atoms=2, require_velocities=True)
            self.assertEqual(result["atoms"], 2)
            for corrupted in (dump(kind).replace("x[1]={0.1,0,0}", ""),
                              dump(kind).replace("x[1]={0.1,0,0}", "x[1]={nan,0,0}"),
                              dump(kind).replace("box[2]={0,0,2}", "box[2]={0,0,0}"),
                              dump(kind).replace("v[1]={0.1,0.2,0.3}", ""),
                              dump(kind).replace("2,0,0", "1e300,0,0").replace("0,2,0", "0,1e300,0")
                              .replace("0,0,2", "0,0,1e300"),
                              dump(kind) + "x[1]={0.1,0,0}\n"):
                with self.assertRaises(ValueError):
                    parse_binary_dump(corrupted, kind, expected_atoms=2, require_velocities=True)
            with self.assertRaises(ValueError):
                parse_binary_dump(dump(kind), kind, expected_atoms=3, require_velocities=True)

    def test_processed_mdp_all_declared_parameters(self):
        model = settings("gromacs/replica-1/nvt_adapt.mdp", GromacsDynamics)
        text = render_gromacs(model) + "tinit = 0\ninit-step = 0\n"
        self.assertGreater(compare_processed_mdp(text, model)["candidate_fields_checked"], 20)
        for bad in (text.replace("ref-t = 282.0", "ref-t = 298.0"), text + "dt = 0.002\n",
                    text.replace("tinit = 0", "tinit = 200"), text.replace("tinit = 0\n", "")):
            with self.assertRaises(ValueError):
                compare_processed_mdp(bad, model)

    def test_minimization_requires_native_criterion(self):
        amber = settings("amber/minimize.in", AmberMinimization)
        gmx = settings("gromacs/minimize.mdp", GromacsMinimization)
        amber_text = " NSTEP ENERGY RMS GMAX NAME NUMBER\n 100 -100.0 0.09 0.15 CA 1\n"
        gmx_text = "Steepest Descents converged to Fmax < 1000 in 120 steps\nPotential Energy = -400\nMaximum force = 999\n"
        self.assertEqual(minimization_log(amber_text, amber)["last_step"], 100)
        self.assertEqual(minimization_log(gmx_text, gmx)["last_step"], 120)
        for text, model in ((amber_text.replace("0.09", "0.11"), amber),
                            (amber_text.replace("-100.0", "nan"), amber),
                            (amber_text + " NSTEP ENERGY RMS GMAX NAME NUMBER\n 101 -101.0\n", amber),
                            (gmx_text.replace("999", "1001"), gmx),
                            (gmx_text.replace("converged", "did not converge"), gmx)):
            with self.assertRaises(ValueError):
                minimization_log(text, model)

    def test_dynamics_logs_require_final_step_and_complete_energy(self):
        text = ""
        for step in (0, 1000, 2000):
            text += (f"           Step           Time\n           {step}           {step / 1000}\n"
                     "   Potential    Kinetic En.   Total Energy    Temperature\n"
                     "  -100.0       40.0          -60.0           282.0\n")
        self.assertEqual(len(gromacs_dynamics_log(text, steps=2000, origin_ps=0, dt_ps=0.001)["records"]), 3)
        for bad in (text.replace("2000           2.0", "1900           2.0"),
                    text.replace("282.0", "nan"), text.rsplit("282.0", 1)[0],
                    text + " Step Time\n",
                    text.replace("1000           1.0", "1000           101.0")):
            with self.assertRaises(ValueError):
                gromacs_dynamics_log(bad, steps=2000, origin_ps=0, dt_ps=0.001)


@unittest.skipUnless(importlib.util.find_spec("parmed"), "ParmEd 科学依赖未安装；纯解析测试仍运行")
class CallbackFiles(unittest.TestCase):
    def setUp(self):
        import parmed as pmd
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        system = pmd.Structure()
        for i in range(2):
            atom = pmd.Atom(name=f"C{i}", type="CT", atomic_number=6, mass=12.01, charge=0)
            atom.atom_type = pmd.AtomType("CT", 1, 12.01, 6)
            atom.atom_type.set_lj_params(0.1, 1.7)
            system.add_atom(atom, "ALA", 1)
        system.box = [20, 20, 20, 90, 90, 90]
        system.coordinates = [[0, 0, 0], [1, 0, 0]]
        system.save(str(self.root / "system.prmtop"))
        gro = "synthetic two atoms\n2\n"
        for i in range(2):
            gro += f"{1:5d}{'ALA':<5}{('C' + str(i)):>5}{i + 1:5d}{i * 0.1:8.3f}{0:8.3f}{0:8.3f}\n"
        (self.root / "start.gro").write_text(gro + "2.00000 2.00000 2.00000\n")
        self.topology = bind_files(self.root, ("system.prmtop",))[0]

    def request(self, names, model, *, engine="gromacs", phase="minimize", operation="grompp"):
        return ValidationRequest(stage_id="synthetic-stage", gate="stage_artifacts", engine=engine,
                                 phase=phase, operation=operation, replica=0 if phase == "minimize" else 1,
                                 candidate_sha256="a" * 64, manifest_sha256="b" * 64,
                                 plan_sha256="c" * 64, parameters_json=model.model_dump_json(),
                                 artifacts=bind_files(self.root, tuple(names)))

    def test_callback_reads_files_and_rejects_wrong_dump_identity(self):
        model = settings("gromacs/minimize.mdp", GromacsMinimization)
        (self.root / "run.tpr").write_bytes(b"synthetic opaque TPR placeholder; engine not executed")
        (self.root / "processed.mdp").write_text(render_gromacs(model))
        (self.root / "dump.txt").write_text(dump().replace("nsteps = 2000", f"nsteps = {model.nsteps}"))
        req = self.request(["run.tpr", "processed.mdp", "start.gro"], model)
        validator = NativeStageValidator(root=self.root, amber_topology=self.topology,
                                         source_kind="synthetic_artifacts",
                                         binary_dump_provider=lambda kind, bound: (self.root / "dump.txt", bound.sha256))
        receipt = validator(req)
        self.assertTrue(receipt.accepted, receipt.notes)
        self.assertEqual(receipt.basis, "engineering_test")
        self.assertEqual(receipt.artifacts, req.artifacts)
        saved = json.loads((self.root / json.loads(receipt.notes)["report"]).read_text())
        self.assertEqual(saved["convergence"], "not_established")
        validator.dump_provider = lambda kind, bound: (self.root / "dump.txt", "f" * 64)
        self.assertFalse(validator(req).accepted)
        (self.root / "processed.mdp").write_text(render_gromacs(model) + "; changed\n")
        self.assertFalse(validator(req).accepted)

    @unittest.skipUnless(importlib.util.find_spec("mdtraj"), "MDTraj 科学依赖未安装")
    def test_amber_actual_netcdf_and_restart_time_frames_and_final_state(self):
        import mdtraj as md
        import parmed as pmd
        model = settings("amber/replica-1/npt_adapt.in", AmberDynamics)
        model = AmberDynamics.model_validate_json(model.model_dump_json()).model_copy(update={"nstlim": 2000,
                                                                                            "ntwr": 1000})
        self.assertEqual(model.irest, 1)
        xyz = np.array([[0, 0, 0], [0.1, 0, 0]], dtype=np.float32)

        def restart(path, time, *, change=0):
            rst = pmd.amber.Rst7(natom=2)
            rst.time = time
            rst.coordinates = xyz * 10 + change
            rst.vels = np.ones((2, 3))
            rst.box = [20, 20, 20, 90, 90, 90]
            rst.write(str(self.root / path), netcdf=True)

        restart("start.rst7", 100)
        restart("final.rst7", 102)
        log = " 4. RESULTS\n"
        for step in (0, 1000, 2000):
            log += (f" NSTEP = {step} TIME(PS) = {100 + step * 0.001} TEMP(K) = 282 PRESS = 1\n"
                    " Etot = -60 EKtot = 40 EPtot = -100\n")
        log += " 5. TIMINGS\n"
        (self.root / "md.out").write_text(log)

        def trajectory(times):
            traj = md.Trajectory(np.repeat(xyz[None], len(times), axis=0), md.load_prmtop(str(self.root / "system.prmtop")),
                                 time=np.array(times), unitcell_lengths=np.full((len(times), 3), 2),
                                 unitcell_angles=np.full((len(times), 3), 90))
            traj.save_netcdf(str(self.root / "trajectory.nc"))

        trajectory([101, 102])
        validator = NativeStageValidator(root=self.root, amber_topology=self.topology,
                                         binary_dump_provider=lambda kind, bound: self.fail("AMBER 不应读取 GROMACS dump"),
                                         source_kind="synthetic_artifacts")
        names = ["start.rst7", "final.rst7", "md.out", "trajectory.nc"]

        def validate():
            return validator(self.request(names, model, engine="amber", phase="npt_adapt", operation="simulation"))

        result = validate()
        self.assertTrue(result.accepted, result.notes)
        for times in ([100, 101], [101], [101, float("nan")]):
            trajectory(times)
            self.assertFalse(validate().accepted)
        trajectory([101, 102])
        restart("final.rst7", 2)
        self.assertFalse(validate().accepted)
        restart("final.rst7", 102, change=1)
        self.assertFalse(validate().accepted)
        restart("final.rst7", 102)
        (self.root / "md.out").write_text(log.replace(" 5. TIMINGS", " SHAKE failed\n 5. TIMINGS"))
        self.assertFalse(validate().accepted)

    @unittest.skipUnless(importlib.util.find_spec("mdtraj"), "MDTraj 科学依赖未安装")
    def test_gromacs_actual_xtc_gro_and_checkpoint_dump_consistency(self):
        import mdtraj as md
        model = settings("gromacs/replica-1/nvt_adapt.mdp", GromacsDynamics).model_copy(update={"nsteps": 2000})
        (self.root / "run.tpr").write_bytes(b"synthetic TPR")
        (self.root / "md.cpt").write_bytes(b"synthetic CPT")
        (self.root / "md.edr").write_bytes(b"synthetic EDR; energy read from native text")
        (self.root / "tpr.txt").write_text(dump())
        (self.root / "cpt.txt").write_text(dump("cpt"))
        gro = "synthetic t= 2.0\n2\n"
        for i in range(2):
            gro += (f"{1:5d}{'ALA':<5}{('C' + str(i)):>5}{i + 1:5d}{i * 0.1:8.3f}{0:8.3f}{0:8.3f}"
                    f"{0.1:8.4f}{0.2:8.4f}{0.3:8.4f}\n")
        (self.root / "md.gro").write_text(gro + "2.00000 2.00000 2.00000\n")
        text = ""
        for step in (0, 1000, 2000):
            text += (f"           Step           Time\n           {step}           {step / 1000}\n"
                     "   Potential    Kinetic En.   Total Energy    Temperature\n"
                     "  -100.0       40.0          -60.0           282.0\n")
        (self.root / "md.log").write_text("epsilon-rf = inf\n" + text + "Finished mdrun\n")
        xyz = np.repeat(np.array([[[0, 0, 0], [0.1, 0, 0]]], dtype=np.float32), 3, axis=0)
        traj = md.Trajectory(xyz, md.load_prmtop(str(self.root / "system.prmtop")), time=np.array([0, 1, 2]),
                             unitcell_lengths=np.full((3, 3), 2), unitcell_angles=np.full((3, 3), 90))
        traj.save_xtc(str(self.root / "md.xtc"))
        validator = NativeStageValidator(root=self.root, amber_topology=self.topology,
                                         binary_dump_provider=lambda kind, bound: (self.root / f"{kind}.txt", bound.sha256),
                                         source_kind="synthetic_artifacts")
        names = ["run.tpr", "md.cpt", "md.edr", "md.gro", "md.log", "md.xtc"]

        def validate():
            return validator(self.request(names, model, phase="nvt_adapt", operation="simulation"))

        result = validate()
        self.assertTrue(result.accepted, result.notes)
        for broken in (dump("cpt").replace("t = 2", "t = 102"),
                       dump("cpt").replace("step = 2000", "step = 1000"),
                       dump("cpt").replace("x[1]={0.1,0,0}", "x[1]={0.2,0,0}"),
                       dump("cpt").replace("v[1]={0.1,0.2,0.3}", "v[1]={nan,0.2,0.3}")):
            (self.root / "cpt.txt").write_text(broken)
            self.assertFalse(validate().accepted)
        (self.root / "cpt.txt").write_text(dump("cpt"))
        (self.root / "md.log").write_text(text)
        self.assertFalse(validate().accepted)


if __name__ == "__main__":
    unittest.main()
