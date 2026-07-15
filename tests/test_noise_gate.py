from __future__ import annotations

import unittest

import numpy as np

from algorithms import (
    DynamicNoiseAnalyzer,
    NoiseGateResult,
    detect_all_peaks,
    run_detection_pipeline,
)
from config import AppConfig, DynamicNoiseConfig, PeakDetectConfig


class NoiseGateTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20260715)
        self.x = np.linspace(0.0, 10.0, 2001)

    def _normal_peak(self, center=5.0, height=3.0, sigma=0.12):
        return height * np.exp(-0.5 * ((self.x - center) / sigma) ** 2)

    def test_normal_wide_peak_is_protected_not_marked_as_noise(self):
        y = self.rng.normal(0.0, 0.02, len(self.x)) + self._normal_peak()
        gate = DynamicNoiseAnalyzer(DynamicNoiseConfig()).prefilter(self.x, y)
        apex = int(np.argmax(y))

        self.assertTrue(gate.protected_peak_mask[apex])
        self.assertFalse(gate.artifact_mask[apex])
        self.assertFalse(gate.artifact_mask[apex - 10:apex + 11].any())

    def test_positive_and_negative_impulses_are_marked_and_repaired(self):
        y = self.rng.normal(0.0, 0.02, len(self.x)) + self._normal_peak()
        positive_idx, negative_idx = 350, 1550
        y[positive_idx] += 6.0
        y[negative_idx] -= 5.0

        gate = DynamicNoiseAnalyzer(DynamicNoiseConfig()).prefilter(self.x, y)

        self.assertTrue(gate.artifact_mask[positive_idx])
        self.assertTrue(gate.artifact_mask[negative_idx])
        self.assertGreaterEqual(len(gate.artifacts), 2)
        polarities = {event.polarity for event in gate.artifacts}
        self.assertEqual(polarities, {"positive", "negative"})
        self.assertLess(abs(gate.y_clean[positive_idx]), 0.2)
        self.assertLess(abs(gate.y_clean[negative_idx]), 0.2)

    def test_formal_peak_detection_runs_after_gate_and_excludes_impulse(self):
        y = self.rng.normal(0.0, 0.015, len(self.x)) + self._normal_peak(height=2.0)
        impulse_idx = 420
        y[impulse_idx] += 8.0
        cfg = AppConfig()
        cfg.preprocess.smooth_window = 9
        cfg.peak.positive_height = 3.0
        cfg.peak.positive_prominence = 2.0
        cfg.peak.negative_height = 3.0
        cfg.peak.negative_prominence = 2.0

        result = run_detection_pipeline(self.x, y, cfg)
        detected = result.detection["peak_indices"]
        normal_apex = int(np.argmin(np.abs(self.x - 5.0)))

        self.assertTrue(result.gate.artifact_mask[impulse_idx])
        self.assertFalse(np.any(np.abs(detected - impulse_idx) <= 2))
        self.assertTrue(np.any(np.abs(detected - normal_apex) <= 5))

    def test_low_snr_narrow_fluctuation_is_marked_before_detection(self):
        n = len(self.x)
        center = 700
        idx = np.arange(n)
        y = 0.04 * np.exp(-0.5 * ((idx - center) / 1.8) ** 2)
        sigma = np.full(n, 0.02)
        zeros = np.zeros(n, dtype=bool)
        gate = NoiseGateResult(y.copy(), zeros.copy(), zeros.copy(), sigma, [])
        cfg = DynamicNoiseConfig()

        screened = DynamicNoiseAnalyzer(cfg).screen_noise_fluctuations(
            self.x, y, sigma, gate, PeakDetectConfig())

        self.assertTrue(screened.artifact_mask[center])
        event = next(event for event in screened.artifacts
                     if event.artifact_type == "noise_fluctuation")
        self.assertLess(event.snr, event.snr_threshold)

    def test_protected_wide_peak_is_not_dropped_only_because_of_snr(self):
        n = len(self.x)
        center = 900
        idx = np.arange(n)
        y = 0.04 * np.exp(-0.5 * ((idx - center) / 12.0) ** 2)
        sigma = np.full(n, 0.02)
        protected = np.zeros(n, dtype=bool)
        protected[center - 40:center + 41] = True
        peak_cfg = PeakDetectConfig(enable_negative=False)

        unprotected = detect_all_peaks(
            self.x, y, peak_cfg, noise=0.02, noise_profile=sigma,
            min_snr=3.0)
        protected_result = detect_all_peaks(
            self.x, y, peak_cfg, noise=0.02, noise_profile=sigma,
            protected_mask=protected, min_snr=3.0)

        self.assertEqual(len(unprotected["peak_indices"]), 0)
        self.assertTrue(np.any(np.abs(protected_result["peak_indices"] - center) <= 1))

    def test_final_features_have_finite_dynamic_snr(self):
        y = self.rng.normal(0.0, 0.02, len(self.x)) + self._normal_peak()
        cfg = AppConfig()
        result = run_detection_pipeline(self.x, y, cfg)

        self.assertTrue(result.features)
        np.testing.assert_allclose(
            result.noise_model.detection_threshold,
            result.noise_model.snr_threshold * result.sigma_local,
        )
        self.assertGreaterEqual(
            float(result.noise_model.snr_threshold.min()),
            cfg.dna.adaptive_snr_min)
        self.assertLessEqual(
            float(result.noise_model.snr_threshold.max()),
            cfg.dna.adaptive_snr_max)
        self.assertTrue(set(result.noise_model.filter_window).issubset({11, 21, 31}))
        for feature in result.features:
            self.assertGreater(feature["local_noise"], 0.0)
            self.assertTrue(np.isfinite(feature["snr"]))
            self.assertGreaterEqual(feature["snr"], 0.0)
            self.assertLessEqual(feature["peak_start_idx"], feature["peak_index"])
            self.assertLess(feature["peak_index"], feature["peak_end_idx"])
            self.assertLessEqual(feature["peak_start_x"], feature["x_position"])
            self.assertLessEqual(feature["x_position"], feature["peak_end_x"])

    def test_snr_multiplier_tracks_relative_local_noise(self):
        cfg = DynamicNoiseConfig()
        sigma = np.array([0.5, 1.0, 2.0])
        model = DynamicNoiseAnalyzer(cfg).build_noise_model(sigma)

        self.assertLess(model.snr_threshold[0], model.snr_threshold[1])
        self.assertLess(model.snr_threshold[1], model.snr_threshold[2])
        self.assertAlmostEqual(model.snr_threshold[1], cfg.predetection_snr)
        np.testing.assert_allclose(
            model.detection_threshold, model.snr_threshold * sigma)

    def test_predetection_exclusions_are_not_instrument_warnings(self):
        y = self.rng.normal(0.0, 0.02, len(self.x)) + self._normal_peak()
        result = run_detection_pipeline(self.x, y, AppConfig())

        self.assertGreater(len(result.gate.artifacts), 0)
        self.assertEqual(result.anomaly.warnings, [])
        self.assertEqual(result.anomaly.instrument_status, "Normal")

    def test_endpoint_filter_artifact_is_ignored_by_instrument_diagnostics(self):
        cfg = DynamicNoiseConfig()
        analyzer = DynamicNoiseAnalyzer(cfg)
        n = len(self.x)
        peak_mask = np.zeros(n, dtype=bool)
        residual = np.zeros(n)
        y = np.zeros(n)
        y[0] = 10.0
        residual[0] = 10.0

        endpoint = analyzer._detect_anomalies(
            y, peak_mask, sigma_global=0.02, residual=residual)
        self.assertFalse(endpoint.spike_mask.any())

        y[500] = 10.0
        residual[500] = 10.0
        interior = analyzer._detect_anomalies(
            y, peak_mask, sigma_global=0.02, residual=residual)
        self.assertTrue(interior.spike_mask[500])


if __name__ == "__main__":
    unittest.main()
