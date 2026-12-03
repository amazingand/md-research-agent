"""合成原生参数正反例，不是科学协议。"""
import unittest
import json
from pathlib import Path
import sys
from pydantic import ValidationError
from md_agent.engines.diagnostic import GromacsDiagnosticDynamics
from md_agent.engines.native import (
    AmberDynamics, AmberEwald, AmberMinimization, GromacsDynamics, GromacsMinimization,
    render_amber, render_gromacs,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_demo_protocol import build_documents, candidate_settings

EWALD = dict(ew_type=0, order=4, dsum_tol=1e-5, nbflag=1, skinnb=2.0,
             vdwmeth=1, netfrc=0, eedmeth=1, nfft1=None, nfft2=None, nfft3=None)

AMBER = dict(imin=1, maxcyc=100, ncyc=50, cut=8.0, ntb=1, ntpr=10,
             ntc=1, ntf=1, ntr=0, restraint_wt=None, restraintmask=None,
             ntmin=2, dx0=0.01, drms=0.1, ewald=AmberEwald(**EWALD))
GMX = dict(integrator="steep", nsteps=100, emtol=1000.0, emstep=0.01,
           cutoff_scheme="Verlet", nstlist=10, rlist=1.0, verlet_buffer_tolerance=-1,
           coulombtype="PME", coulomb_modifier="None", rcoulomb=0.8,
           vdwtype="Cut-off", vdw_modifier="None", rvdw=0.8,
           DispCorr="EnerPres", pbc="xyz", constraints="none", pme_order=4,
           fourierspacing=0.12, ewald_rtol=0.00001)


class NativeTests(unittest.TestCase):
    def test_explicit_diagnostic_native_output_periods(self):
        protocol = Path(__file__).resolve().parents[1] / "examples/peptide_demo/protocol/candidate_parameters.json"
        original = next(item["parameters"] for item in json.loads(protocol.read_text())["settings"]
                        if item["path"] == "gromacs/replica-1/nvt_adapt.mdp")
        model = GromacsDiagnosticDynamics.model_validate_json(json.dumps(original | {"nsteps": 2000, "nstxout": 10, "nstfout": 10}))
        self.assertIn("nstfout = 10", render_gromacs(model))
        for field in ("nstxout", "nstvout", "nstfout"):
            for invalid in (-1, 2001, True, 1.5, "10"):
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValidationError):
                    GromacsDiagnosticDynamics.model_validate_json(json.dumps(model.model_dump(mode="json") | {field: invalid}))

    def test_minimization_native_text(self):
        a = render_amber(AmberMinimization(**AMBER))
        g = render_gromacs(GromacsMinimization(**GMX))
        self.assertIn("maxcyc = 100,", a)
        self.assertTrue(a.endswith("/\n"))
        self.assertNotIn("restraint", a)
        self.assertIn("verlet-buffer-tolerance = -1", g)
        self.assertIn("rlist = 1.0", g)
        self.assertIn("rcoulomb = 0.8", g)

    def test_invalid_combinations(self):
        for change in ({"ntb": True}, {"maxcyc": 49}, {"cut": "8"}, {"cut": float("nan")}, {"ntf": 2}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                AmberMinimization(**(AMBER | change))
        with self.assertRaises(ValidationError):
            GromacsMinimization(**(GMX | {"rlist": 0.7}))

    def test_text_injection(self):
        for mask in ("':1\n/\n&cntrl", ":1\nquit", ":1'", "\":1"):
            with self.subTest(mask=mask), self.assertRaises(ValidationError):
                AmberMinimization(**(AMBER | dict(ntr=1, restraintmask=mask, restraint_wt=1.0)))

    def test_roundtrip_tampering_and_precision(self):
        model = AmberMinimization(**AMBER)
        self.assertEqual(render_amber(model), render_amber(AmberMinimization.model_validate_json(model.model_dump_json())))
        with self.assertRaises(ValidationError):
            render_amber(model.model_copy(update={"maxcyc": 0}))
        value = 0.12345678901234567
        text = render_gromacs(GromacsMinimization(**(GMX | {"emstep": value})))
        self.assertEqual(float(text.split("emstep = ")[1].splitlines()[0]), value)

    def test_ewald_namelist_and_grid(self):
        text = render_amber(AmberMinimization(**AMBER))
        self.assertEqual(text.count("&cntrl"), 1)
        self.assertEqual(text.count("&ewald"), 1)
        self.assertNotIn("ewald =", text)
        self.assertIn("dsum_tol = 1e-05", text)
        self.assertNotIn("nfft1", text)
        with self.assertRaises(ValidationError):
            AmberEwald(**(EWALD | {"nfft1": 32}))
        with self.assertRaises(ValidationError):
            AmberMinimization(**(AMBER | {"ewald": AmberEwald(**(EWALD | {"netfrc": 1}))}))

    def test_all_scientific_fields_required(self):
        for model in (AmberMinimization, AmberDynamics, AmberEwald, GromacsMinimization, GromacsDynamics):
            conditional = {"rvdw_switch"} if issubclass(model, (GromacsMinimization, GromacsDynamics)) else set()
            self.assertEqual({name for name, field in model.model_fields.items() if not field.is_required()}, conditional)

    def test_force_switch_requires_explicit_valid_interval(self):
        values = GMX | dict(vdw_modifier="force-switch", rlist=1.2, rcoulomb=1.2,
                            rvdw=1.2, rvdw_switch=1.0, DispCorr="no")
        model = GromacsMinimization(**values)
        text = render_gromacs(model)
        self.assertIn("vdw-modifier = force-switch\n", text)
        self.assertIn("rvdw-switch = 1.0\n", text)
        self.assertEqual(text, render_gromacs(GromacsMinimization.model_validate_json(model.model_dump_json())))
        for invalid in (None, 0.0, -1.0, 1.2, 1.3, True, "1.0", float("nan"), float("inf")):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                GromacsMinimization(**(values | {"rvdw_switch": invalid}))
        for modifier in ("None", "Potential-shift"):
            with self.subTest(modifier=modifier), self.assertRaises(ValidationError):
                GromacsMinimization(**(values | {"vdw_modifier": modifier}))
        with self.assertRaises(ValidationError):
            render_gromacs(model.model_copy(update={"rvdw_switch": 1.2}))
        self.assertNotIn("rvdw-switch", render_gromacs(GromacsMinimization(**GMX)))

    def test_semiisotropic_pressure_rendering_and_json_roundtrip(self):
        isotropic = dict(candidate_settings())["gromacs/replica-1/npt_adapt.mdp"]
        values = isotropic.model_dump() | dict(pcoupltype="semiisotropic", ref_p=(1.0, 1.5),
                                               compressibility=(4.5e-5, 4.6e-5))
        model = GromacsDynamics(**values)
        text = render_gromacs(model)
        self.assertIn("pcoupltype = semiisotropic\n", text)
        self.assertIn("ref-p = 1.0 1.5\n", text)
        self.assertIn("compressibility = 4.5e-05 4.6e-05\n", text)
        self.assertEqual(model, GromacsDynamics.model_validate_json(model.model_dump_json()))
        self.assertEqual(text, render_gromacs(GromacsDynamics.model_validate_json(model.model_dump_json())))
        self.assertIn("pcoupltype = isotropic\n", render_gromacs(isotropic))
        self.assertIn("ref-p = 1.0\n", render_gromacs(isotropic))

    def test_pressure_shape_type_and_nonfinite_rejected(self):
        isotropic = dict(candidate_settings())["gromacs/replica-1/npt_adapt.mdp"]
        values = isotropic.model_dump() | dict(pcoupltype="semiisotropic", ref_p=(1.0, 1.0),
                                               compressibility=(4.5e-5, 4.5e-5))
        for field in ("ref_p", "compressibility"):
            for invalid in (None, 1.0, (), (1.0,), (1.0, 1.0, 1.0), [1.0, 1.0], "1 1",
                            (True, 1.0), ("1", 1.0), (0.0, 1.0), (-1.0, 1.0),
                            (float("nan"), 1.0), (1.0, float("inf"))):
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValidationError):
                    GromacsDynamics(**(values | {field: invalid}))
            with self.subTest(field=field, mode="isotropic"), self.assertRaises(ValidationError):
                GromacsDynamics(**(isotropic.model_dump() | {field: (1.0, 1.0)}))
        for change in ({"pcoupl": "no"}, {"pcoupltype": "anisotropic"}, {"tau_p": (1.0, 1.0)}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                GromacsDynamics(**(values | change))
        model = GromacsDynamics(**values)
        with self.assertRaises(ValidationError):
            render_gromacs(model.model_copy(update={"ref_p": 1.0}))

    def test_all_generated_stages_roundtrip(self):
        stages = candidate_settings()
        self.assertEqual(len(stages), 20)
        self.assertEqual(len({path for path, _ in stages}), 20)
        for path, model in stages:
            parsed = type(model).model_validate_json(model.model_dump_json())
            renderer = render_amber if path.startswith("amber") else render_gromacs
            self.assertEqual(renderer(model), renderer(parsed))
            self.assertIn("DRAFT", renderer(model))

    def test_stage_duration_output_and_distinct_seeds(self):
        seeds = []
        for path, model in candidate_settings():
            if "minimize" in path:
                continue
            expected = 100.0 if "nvt_adapt" in path else 200.0
            if isinstance(model, AmberDynamics):
                self.assertEqual(model.nstlim * model.dt, expected)
                self.assertEqual(model.ntwx * model.dt, 1.0)
                self.assertEqual(model.ntpr * model.dt, 0.1)
                seeds.append(model.ig)
            else:
                self.assertEqual(model.nsteps * model.dt, expected)
                self.assertEqual(model.nstxout_compressed * model.dt, 1.0)
                self.assertEqual(model.nstenergy * model.dt, 0.1)
                seeds.append(model.ld_seed)
        self.assertEqual(len(set(seeds)), 18)

    def test_mc_barostat_has_interval_not_taup(self):
        model = next(model for path, model in candidate_settings() if path == "amber/replica-1/npt_adapt.in")
        text = render_amber(model)
        self.assertIn("mcbarint = 100", text)
        self.assertNotIn("taup", text)
        for change in ({"mcbarint": None}, {"taup": 2.0}, {"ntb": 1}, {"barostat": 1}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                render_amber(model.model_copy(update=change))

    def test_velocity_and_restart_semantics(self):
        settings = dict(candidate_settings())
        first = settings["amber/replica-1/nvt_adapt.in"]
        self.assertEqual((first.irest, first.ntx, first.tempi), (0, 1, 282.0))
        restart = settings["amber/replica-1/nvt_production.in"]
        self.assertEqual((restart.irest, restart.ntx, restart.tempi), (1, 5, None))
        gmx = settings["gromacs/replica-1/nvt_adapt.mdp"]
        self.assertEqual((gmx.integrator, gmx.gen_vel, gmx.gen_seed, gmx.continuation), ("sd", "no", None, "no"))
        for change in ({"gen_vel": "yes", "gen_seed": 999, "gen_temp": 282.0}, {"tcoupl": "V-rescale"}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                render_gromacs(gmx.model_copy(update=change))

    def test_invalid_native_dynamics(self):
        settings = dict(candidate_settings())
        a = settings["amber/replica-1/nvt_adapt.in"]
        g = settings["gromacs/replica-1/nvt_adapt.mdp"]
        for change in ({"irest": 1}, {"ig": -1}, {"dt": float("nan")}, {"ntp": 1}, {"ntwx": 100001}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                render_amber(a.model_copy(update=change))
        for change in ({"ref_t": (282.0, 290.0)}, {"rlist": 0.7}, {"tc_grps": ("System\nquit",)},
                       {"nstenergy": 101}, {"comm_mode": "Linear"}, {"ld_seed": 0}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                render_gromacs(g.model_copy(update=change))

    def test_boolean_literal_bypass_is_rejected(self):
        a = AmberMinimization(**AMBER)
        for change in ({"imin": True}, {"ntb": True}, {"ntr": False}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                render_amber(a.model_copy(update=change))
        with self.assertRaises(ValidationError):
            render_amber(a.model_copy(update={"ewald": a.ewald.model_copy(update={"nbflag": True})}))

    def test_draft_manifest_complete_and_stable(self):
        first = build_documents()
        self.assertEqual(first, build_documents())
        self.assertEqual(len(first), 22)
        meta = json.loads(first["candidate_parameters.json"])
        manifest = json.loads(first["manifest.json"])
        self.assertFalse(meta["approved"])
        self.assertEqual(meta["status"], "PLANNED")
        self.assertEqual(len(manifest["files"]), 21)
        self.assertEqual(manifest["simulation"], "NOT_RUN")
        self.assertIn("validated prmtop/inpcrd", meta["required_artifacts_not_generated"])
