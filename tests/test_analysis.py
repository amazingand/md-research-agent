"""确定性参考与反例，不把这些合成数组当成 MD 轨迹结果。"""

import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from md_agent.analysis import (
    align_coordinates, analyze_coordinates, block_statistics, compare_replicas,
    contact_frequencies, radius_of_gyration, rmsd, rmsf,
)


REFERENCE = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])


def report(**updates):
    args = dict(xyz_nm=np.stack([REFERENCE, REFERENCE]), times_ps=[0., 1.],
                atom_indices=[0, 1, 2, 3], alignment_indices=[0, 1, 2, 3],
                masses_dalton=[1., 2., 3., 4.], contact_cutoff_nm=1.1,
                block_size_frames=1, pbc_treatment="nonperiodic")
    args.update(updates)
    return analyze_coordinates(**args)


class AnalysisTests(unittest.TestCase):
    def test_alignment_removes_rotation_and_translation(self):
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        moved = REFERENCE @ rotation + [3., -2., 7.]
        fitted = align_coordinates([REFERENCE, moved], REFERENCE, alignment_indices=[0, 1, 2, 3])
        assert_allclose(fitted, np.stack([REFERENCE, REFERENCE]), atol=1e-14)

    def test_mass_weighted_fit_and_no_mutation(self):
        xyz = np.stack([REFERENCE + 4, REFERENCE + 8])
        before = xyz.copy()
        aligned = align_coordinates(xyz, REFERENCE, alignment_indices=[0, 1, 2], masses_dalton=[1, 2, 3, 4])
        assert_allclose(aligned, np.stack([REFERENCE, REFERENCE]), atol=1e-13)
        assert_allclose(xyz, before)

    def test_reflection_is_not_permitted(self):
        mirror = REFERENCE * [-1, 1, 1]
        aligned = align_coordinates([mirror], REFERENCE, alignment_indices=[0, 1, 2, 3])
        self.assertGreater(rmsd(aligned, REFERENCE)[0], 0.1)

    def test_rmsd_hand_calculation(self):
        xyz = np.array([[[0., 0., 0.], [2., 0., 0.]]])
        assert_allclose(rmsd(xyz, np.zeros((2, 3))), [np.sqrt(2)])
        assert_allclose(rmsd(xyz, np.zeros((2, 3)), masses_dalton=[1., 3.]), [np.sqrt(3)])

    def test_rmsf_hand_calculation(self):
        xyz = np.array([[[0., 0., 0.], [2., 0., 0.]], [[2., 0., 0.], [2., 0., 0.]]])
        assert_allclose(rmsf(xyz), [1., 0.])

    def test_mass_weighted_rg_uses_center_of_mass(self):
        xyz = [[[0., 0., 0.], [2., 0., 0.]]]
        assert_allclose(radius_of_gyration(xyz, masses_dalton=[1., 3.]), [np.sqrt(0.75)])
        assert_allclose(radius_of_gyration(np.asarray(xyz) + 20, masses_dalton=[1., 3.]), [np.sqrt(0.75)])

    def test_contacts_hand_calculation_strict_boundary(self):
        xyz = [[[0., 0., 0.], [0.5, 0., 0.]], [[0., 0., 0.], [1., 0., 0.]]]
        assert_allclose(contact_frequencies(xyz, cutoff_nm=1.0), [[0, 0.5], [0.5, 0]])

    def test_block_standard_error_reference(self):
        actual = block_statistics([0., 0., 2., 2., 4., 4., 6., 6.], block_size_frames=2)
        assert_allclose(actual["block_means"], [0., 2., 4., 6.])
        self.assertAlmostEqual(actual["standard_error"], np.sqrt(20 / 3) / 2)
        self.assertEqual(actual["mean"], 3.)
        self.assertEqual(actual["half_mean_difference"], 4.)
        self.assertAlmostEqual(actual["block_lag1_correlation"], 1.)
        self.assertEqual(actual["convergence"], "not_established")

    def test_block_remainder_disclosed(self):
        actual = block_statistics(np.arange(9.), block_size_frames=2)
        self.assertEqual(actual["frames_dropped_for_stderr"], 1)
        self.assertEqual(actual["mean"], 4.)
        self.assertEqual(actual["block_mean_mean"], 3.5)

    def test_short_and_constant_series_do_not_establish_convergence(self):
        for values, block in (([1., 1.], 1), ([1.], 10), (np.ones(100), 5)):
            result = block_statistics(values, block_size_frames=block)
            self.assertEqual(result["convergence"], "not_established")
            if len(values) // block < 4:
                self.assertIsNone(result["standard_error"])
                self.assertEqual(result["status"], "insufficient_blocks")

    def test_replica_weighting_not_frame_pooling(self):
        result = compare_replicas({"r1": [0., 0.], "r2": [4.]}, independence_rationale="synthetic independent runs")
        self.assertEqual(result["mean_of_replica_means"], 2.)
        self.assertEqual(result["between_replica_standard_error"], 2.)
        self.assertEqual(result["replica_frame_counts"], {"r1": 2, "r2": 1})
        self.assertEqual(result["convergence"], "not_established")

    def test_single_replica_is_insufficient(self):
        result = compare_replicas({"r1": [1., 2.]}, independence_rationale="only one run")
        self.assertIsNone(result["between_replica_standard_error"])
        self.assertEqual(result["status"], "insufficient_replicas")

    def test_analysis_summary_is_json_and_preserves_units_selection(self):
        result = report(atom_indices=[1, 2], alignment_indices=[0, 1, 2])
        encoded = json.dumps(result, allow_nan=False)
        self.assertEqual(json.loads(encoded)["units"], {"length": "nm", "time": "ps", "mass": "dalton"})
        self.assertEqual(result["atom_indices"], [1, 2])
        self.assertEqual(len(result["rmsf_nm"]), 2)
        assert_allclose(result["rmsd_nm"], 0, atol=1e-14)
        self.assertEqual(result["convergence"], "not_established")

    def test_rejects_shape_nonfinite_strings_and_bools(self):
        for value in ([], np.zeros((3, 3)), np.zeros((1, 2, 2)), np.full((1, 2, 3), np.nan),
                      np.full((1, 2, 3), np.inf), np.full((1, 2, 3), "1"), np.ones((1, 2, 3), dtype=bool)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                rmsd(value, np.zeros((2, 3)))

    def test_rejects_bad_mass_and_reference(self):
        for masses in ([0, 1], [-1, 1], [1], [1, np.nan], [True, True], None):
            with self.subTest(masses=masses), self.assertRaises(ValueError):
                radius_of_gyration([[[0, 0, 0], [1, 0, 0]]], masses_dalton=masses)
        with self.assertRaises(ValueError):
            align_coordinates([REFERENCE], np.zeros((3, 3)), alignment_indices=[0, 1, 2])

    def test_rejects_ambiguous_alignment(self):
        for selected in ([0, 1], [0, 0, 1], [-1, 1, 2], [0., 1., 2.], [0, 1, 10], []):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                align_coordinates([REFERENCE], REFERENCE, alignment_indices=selected)
        collinear = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        with self.assertRaises(ValueError):
            align_coordinates([collinear], collinear, alignment_indices=[0, 1, 2])

    def test_rejects_bad_time_sampling_and_unresolved_pbc(self):
        for times in ([0], [1, 0], [1, 1], [0, np.nan]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                report(times_ps=times)
        with self.assertRaises(ValueError):
            report(xyz_nm=[REFERENCE] * 3, times_ps=[0, 1, 3])
        with self.assertRaises(ValueError):
            report(pbc_treatment="raw_periodic")

    def test_float32_uniform_times_allow_only_storage_quantization(self):
        times = (np.arange(10) * 0.1 + 100).astype(np.float32)
        actual = report(xyz_nm=[REFERENCE] * 10, times_ps=times)
        metadata = actual["time_grid_validation"]
        self.assertEqual(metadata["storage_dtype"], "float32")
        self.assertLess(metadata["max_grid_residual_ps"], metadata["max_rounding_bound_ps"])
        self.assertLess(metadata["max_rounding_bound_ps"], 1e-5)
        for dtype in (np.float32, np.float64):
            irregular = (np.arange(10) * 0.1 + 100).astype(dtype)
            irregular[5] += 0.001
            with self.subTest(dtype=dtype), self.assertRaises(ValueError):
                report(xyz_nm=[REFERENCE] * 10, times_ps=irregular)

    def test_float64_time_precision_not_silently_relaxed_to_float32(self):
        times = np.arange(10) * 0.1 + 100
        result = report(xyz_nm=[REFERENCE] * 10, times_ps=times)
        self.assertEqual(result["time_grid_validation"]["storage_dtype"], "float64")
        times[5] += 1e-8
        with self.assertRaises(ValueError):
            report(xyz_nm=[REFERENCE] * 10, times_ps=times)

    def test_rejects_bad_contact_and_block_parameters(self):
        for value in (0, -1, float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                contact_frequencies([REFERENCE], cutoff_nm=value)
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                block_statistics([1., 2.], block_size_frames=value)

    def test_rejects_invalid_replica_inputs(self):
        for mapping in ({}, {"": [1]}, {"r1": []}, {"r1": [np.inf]}, {"r1": [[1.]]}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                compare_replicas(mapping, independence_rationale="synthetic")
        with self.assertRaises(ValueError):
            compare_replicas({"r1": [1]}, independence_rationale=" ")


if __name__ == "__main__":
    unittest.main()
