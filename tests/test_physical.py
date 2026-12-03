"""纯合成结构与日志反例；这些样例不是模拟结果或科学阈值建议。"""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from pydantic import ValidationError

from md_agent.analysis.physical import (
    PhysicalRange, TrajectoryExpectations, read_amber_mdout, read_gromacs_xvg,
    validate_native_series, validate_trajectory,
)


def expectations(**changes):
    args = dict(expected_atoms=2, expected_frames=3, periodic=False)
    args.update(changes)
    return TrajectoryExpectations(**args)


def amber_record(step, time, temperature=300, pressure=1):
    press = "" if pressure is None else f" PRESS = {pressure}"
    return (f" NSTEP = {step} TIME(PS) = {time} TEMP(K) = {temperature}{press}\n"
            " Etot = -1.0D+02 EKtot = 2.0D+01 EPtot = -1.2D+02\n"
            " BOND = 1.0 ANGLE = 2.0\n\n")


class PhysicalTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.xyz = np.zeros((3, 2, 3))
        self.times = np.array([5., 6., 8.])
        self.boxes = np.repeat(np.diag([2., 3., 4.])[None, ...], 3, axis=0)

    def run_check(self, **changes):
        args = dict(xyz_nm=self.xyz, times_ps=self.times, expectations=expectations())
        args.update(changes)
        return validate_trajectory(**args)

    def test_good_arrays_irregular_time_and_explicit_duration(self):
        result = self.run_check(expectations=expectations(expected_duration_ps=3., duration_tolerance_ps=0.))
        self.assertEqual(result.status, "passed")
        self.assertEqual(result.observations["observed_duration_ps"], 3.)
        self.assertEqual(result.convergence, "not_established")
        self.assertEqual(result.scientific_conclusion, "not_established")
        self.assertEqual(result.provenance["xyz_nm"]["sha256"], sha256(self.xyz.tobytes()).hexdigest())
        json.dumps(result.model_dump(mode="json"), allow_nan=False)

    def test_missing_expectations_and_invalid_tolerance_rejected(self):
        for changes in ({"expected_frames": None}, {"expected_duration_ps": 3.},
                        {"duration_tolerance_ps": 0.}, {"expected_atoms": True},
                        {"expected_duration_ps": 3., "duration_tolerance_ps": -1.}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                expectations(**changes)

    def test_counts_and_duration_fail_independently(self):
        for changes, failed in (({"expected_atoms": 3}, "atom_count"),
                                ({"expected_frames": 4}, "frame_count"),
                                ({"expected_duration_ps": 8., "duration_tolerance_ps": 0.}, "duration")):
            with self.subTest(changes=changes):
                result = self.run_check(expectations=expectations(**changes))
                self.assertEqual(result.status, "failed")
                self.assertIn(failed, [c.name for c in result.checks if not c.passed])

    def test_coordinate_shapes_types_and_nonfinite_fail(self):
        bad = [np.zeros((3, 2)), np.zeros((0, 2, 3)), np.full((3, 2, 3), np.nan),
               np.full((3, 2, 3), np.inf), np.zeros((3, 2, 3), dtype=bool),
               np.full((3, 2, 3), "0"), [[1, 2], [3]], np.ones((3, 2, 3), dtype=complex)]
        for xyz in bad:
            with self.subTest(shape=np.shape(xyz) if isinstance(xyz, np.ndarray) else "ragged"):
                result = self.run_check(xyz_nm=xyz)
                self.assertEqual(result.status, "failed")
                json.dumps(result.model_dump(mode="json"), allow_nan=False)

    def test_time_shape_finiteness_and_order_fail(self):
        for times in ([0., 1.], [0., 1., 1.], [2., 1., 0.], [0., np.nan, 2.], [[0., 1., 2.]],
                      [-1.7e308, 0., 1.7e308]):
            with self.subTest(times=times):
                self.assertEqual(self.run_check(times_ps=times).status, "failed")

    def test_duration_only_and_explicit_tolerance(self):
        self.assertEqual(self.run_check(expectations=expectations(expected_frames=None,
                         expected_duration_ps=3.01, duration_tolerance_ps=.02)).status, "passed")

    def test_periodic_box_determinant_and_shape(self):
        args = {"expectations": expectations(periodic=True), "box_vectors_nm": self.boxes}
        result = self.run_check(**args)
        self.assertEqual(result.status, "passed")
        self.assertAlmostEqual(result.observations["min_volume_nm3"], 24.)
        left_handed = self.boxes.copy()
        left_handed[1, 0] *= -1
        for boxes in (None, np.zeros_like(self.boxes), left_handed, self.boxes[0],
                      np.full_like(self.boxes, np.inf)):
            with self.subTest(boxes="none" if boxes is None else boxes.shape):
                self.assertEqual(self.run_check(**(args | {"box_vectors_nm": boxes})).status, "failed")

    def test_nonperiodic_rejects_box_and_no_input_mutation(self):
        before = self.xyz.copy()
        self.assertEqual(self.run_check(box_vectors_nm=self.boxes).status, "failed")
        np.testing.assert_array_equal(self.xyz, before)


class PhysicalNativeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "sample.txt"

    def write(self, content):
        self.path.write_text(content, encoding="utf-8")
        return self.path

    def amber(self, records=None):
        return read_amber_mdout(self.write(" 4.  RESULTS\n" + (records if records is not None else
                                 amber_record(0, 0) + amber_record(10, 1))))

    def xvg(self, content="@ title \"synthetic\"\n# explicit units in caller\n0 300 -100\n1 301 -101\n"):
        return read_gromacs_xvg(self.write(content), columns=("Time", "Temperature", "Potential"),
                                units=("ps", "K", "kJ/mol"))

    def test_amber_native_semantics_summary_and_provenance(self):
        text = ("header\n 4. RESULTS\n" + amber_record(0, 0) + amber_record(10, 1)
                + "      A V E R A G E S   O V E R 10 STEPS\n" + amber_record(5, .5)
                + "      R M S  F L U C T U A T I O N S\n" + amber_record(0, 0)
                + " 5. TIMINGS\n")
        series = read_amber_mdout(self.write(text))
        self.assertEqual(len(series.rows), 2)
        self.assertEqual(series.line_numbers, (3, 7))
        self.assertEqual(series.units[series.columns.index("Etot")], "kcal/mol")
        self.assertEqual(series.rows[0][series.columns.index("EPtot")], -120.)
        self.assertEqual(series.source.sha256, sha256(self.path.read_bytes()).hexdigest())
        result = validate_native_series(series, ranges=(PhysicalRange(field="TEMP(K)", unit="K", minimum=299., maximum=301.),
                                                        PhysicalRange(field="PRESS", unit="bar", minimum=0., maximum=2.)))
        self.assertEqual(result.status, "passed")
        self.assertEqual(result.convergence, "not_established")

    def test_amber_nonfinite_overflow_missing_and_duplicate_rejected(self):
        base = amber_record(0, 0)
        for content in (base.replace("300", "nan"), base.replace("-1.0D+02", "********"),
                        base.replace("EKtot = 2.0D+01", ""), base + " TEMP(K) = 300\n",
                        amber_record(1.5, 0), amber_record(-1, 0),
                        base + amber_record(10, 1).replace(" PRESS = 1", "")):
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.amber(content)

    def test_amber_minimization_or_concatenation_rejected(self):
        for text in ("NSTEP ENERGY RMS\n1 -100 2\n", amber_record(0, 0),
                     " 4. RESULTS\n" + amber_record(0, 0) + " 4. RESULTS\n" + amber_record(10, 1)):
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_amber_mdout(self.write(text))

    def test_amber_optional_pressure_is_not_invented(self):
        series = self.amber(amber_record(0, 0, pressure=None) + amber_record(10, 1, pressure=None))
        self.assertNotIn("PRESS", series.columns)
        result = validate_native_series(series, ranges=(PhysicalRange(field="PRESS", unit="bar", minimum=0., maximum=2.),))
        self.assertEqual(result.status, "failed")

    def test_xvg_explicit_columns_units_and_headers(self):
        series = self.xvg()
        self.assertEqual(series.line_numbers, (3, 4))
        self.assertEqual(len(series.headers), 2)
        self.assertEqual(series.units, ("ps", "K", "kJ/mol"))
        result = validate_native_series(series, ranges=(PhysicalRange(field="Potential", unit="kJ/mol", minimum=-101., maximum=-100.),))
        self.assertEqual(result.status, "passed")
        self.assertEqual(result.provenance["unit_source"], "caller_declaration")
        json.dumps(result.model_dump(mode="json"), allow_nan=False)

    def test_xvg_nonfinite_ragged_nonnumeric_multiset_empty_rejected(self):
        for text in ("0 nan -100\n", "0 300\n", "0 300 -100\n&\n1 300 -100\n",
                     "# header only\n", "", "0 300 -100 # inline\n", "0 300 ***\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.xvg(text)

    def test_xvg_invalid_unit_and_duplicate_columns_rejected(self):
        self.write("0 300\n")
        for columns, units in ((("Time", "Temperature"), ("ns", "K")), (("Time", "Time"), ("ps", "K")),
                               (("Time", "Temperature"), ("ps",))):
            with self.subTest(columns=columns, units=units), self.assertRaises(ValueError):
                read_gromacs_xvg(self.path, columns=columns, units=units)

    def test_range_failure_units_missing_and_rules_required(self):
        series = self.xvg()
        for rule in (PhysicalRange(field="Temperature", unit="K", minimum=299., maximum=300.),
                     PhysicalRange(field="Potential", unit="kcal/mol", minimum=-102., maximum=-99.),
                     PhysicalRange(field="Pressure", unit="bar", minimum=-1., maximum=1.)):
            with self.subTest(rule=rule):
                self.assertEqual(validate_native_series(series, ranges=(rule,)).status, "failed")
        with self.assertRaises(ValueError):
            validate_native_series(series, ranges=())
        rule = PhysicalRange(field="Temperature", unit="K", minimum=299., maximum=301.)
        with self.assertRaises(ValueError):
            validate_native_series(series, ranges=(rule, rule))
        for minimum, maximum in ((2., 1.), (float("nan"), 2.), (1., float("inf"))):
            with self.subTest(minimum=minimum, maximum=maximum), self.assertRaises(ValidationError):
                PhysicalRange(field="Temperature", unit="K", minimum=minimum, maximum=maximum)

    def test_series_time_or_step_regression_fails(self):
        rule = PhysicalRange(field="TEMP(K)", unit="K", minimum=299., maximum=301.)
        for records in (amber_record(0, 0) + amber_record(10, 0), amber_record(0, 1) + amber_record(10, 0),
                        amber_record(10, 0) + amber_record(0, 1)):
            with self.subTest(records=records):
                self.assertEqual(validate_native_series(self.amber(records), ranges=(rule,)).status, "failed")
        series = self.xvg("1 300 -100\n0 301 -101\n")
        self.assertEqual(validate_native_series(series, ranges=(PhysicalRange(field="Temperature", unit="K", minimum=299., maximum=302.),)).status, "failed")


if __name__ == "__main__":
    unittest.main()
