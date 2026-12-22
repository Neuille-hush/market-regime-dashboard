"""Unit tests for the pure-NumPy model layer.

Run from the repository root:

    python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

from datetime import datetime, timedelta
import itertools
import math
import unittest

import numpy as np

from model import (
    BarAggregator,
    MarkovRegime,
    OHLCBar,
)


def make_bar(ts: datetime, volatility: float, close: float = 100.0,
             tick_count: int = 1) -> OHLCBar:
    """Create a bar with a known (high - low) / close range."""
    bar = OHLCBar(ts, close)
    half = close * volatility / 2.0
    bar.high = close + half
    bar.low = close - half
    bar.close = close
    bar.tick_count = tick_count
    return bar


def simulate_bars(n: int = 400, seed: int = 7) -> list[OHLCBar]:
    """Generate a persistent 3-regime synthetic series."""
    rng = np.random.default_rng(seed)
    A = np.array(
        [
            [0.96, 0.03, 0.01],
            [0.04, 0.92, 0.04],
            [0.01, 0.04, 0.95],
        ]
    )
    # True log-vol means and standard deviations.
    mus = np.array([math.log(0.0005), math.log(0.002), math.log(0.006)])
    sigmas = np.array([0.30, 0.35, 0.40])
    state = 0
    start = datetime(2026, 1, 5, 14, 30, 0)
    bars = []
    for i in range(n):
        state = int(rng.choice(3, p=A[state]))
        vol = math.exp(mus[state] + sigmas[state] * rng.standard_normal())
        bars.append(make_bar(start + timedelta(seconds=5 * i), vol))
    return bars


class OHLCBarTests(unittest.TestCase):
    def test_update_and_volatility(self):
        bar = OHLCBar(datetime(2026, 1, 1, 12, 0, 0), 100.0)
        bar.update(101.0)
        bar.update(99.0)
        bar.update(100.5)
        self.assertEqual(bar.open, 100.0)
        self.assertEqual(bar.high, 101.0)
        self.assertEqual(bar.low, 99.0)
        self.assertEqual(bar.close, 100.5)
        self.assertEqual(bar.tick_count, 4)
        self.assertAlmostEqual(bar.volatility, 2.0 / 100.5)


class BarAggregatorTests(unittest.TestCase):
    def test_bucket_alignment_and_rollover(self):
        agg = BarAggregator(5, max_bars=10)
        t0 = datetime(2026, 1, 1, 12, 0, 0)

        self.assertEqual(agg.add_tick(100.0, t0 + timedelta(seconds=1.2)), [])
        self.assertIsNotNone(agg.current)
        self.assertEqual(agg.current.timestamp, t0)
        agg.add_tick(102.0, t0 + timedelta(seconds=2.0))
        agg.add_tick(99.0, t0 + timedelta(seconds=4.9))
        self.assertEqual(agg.current.high, 102.0)
        self.assertEqual(agg.current.low, 99.0)
        self.assertEqual(agg.current.tick_count, 3)

        completed = agg.add_tick(101.0, t0 + timedelta(seconds=5.05))
        self.assertEqual(len(completed), 1)
        old = completed[0]
        self.assertEqual(old.timestamp, t0)
        self.assertEqual(old.open, 100.0)
        self.assertEqual(old.close, 99.0)
        self.assertEqual(old.tick_count, 3)
        self.assertEqual(agg.current.timestamp, t0 + timedelta(seconds=5))
        self.assertEqual(agg.current.open, 101.0)
        self.assertEqual(len(agg.bars), 1)

    def test_poll_finalizes_and_empty_buckets_are_skipped(self):
        agg = BarAggregator(5, max_bars=10)
        t0 = datetime(2026, 1, 1, 12, 0, 0)
        agg.add_tick(100.0, t0 + timedelta(seconds=0.1))
        self.assertEqual(agg.poll(t0 + timedelta(seconds=4.9)), [])

        completed = agg.poll(t0 + timedelta(seconds=5.0))
        self.assertEqual(len(completed), 1)
        self.assertIsNone(agg.current)
        self.assertEqual(len(agg.bars), 1)

        # No ticks during 12:00:05 .. 12:00:15: no fake flat bars.
        self.assertEqual(agg.poll(t0 + timedelta(seconds=15.5)), [])
        self.assertEqual(len(agg.bars), 1)

        # Next tick starts a fresh bar at its own bucket start.
        agg.add_tick(105.0, t0 + timedelta(seconds=17.3))
        self.assertEqual(agg.current.timestamp, t0 + timedelta(seconds=15))
        self.assertEqual(agg.current.open, 105.0)

    def test_invalid_prices_ignored_and_maxlen_enforced(self):
        agg = BarAggregator(5, max_bars=2)
        t0 = datetime(2026, 1, 1, 12, 0, 0)
        self.assertEqual(agg.add_tick(0.0, t0), [])
        self.assertEqual(agg.add_tick(-1.0, t0), [])
        self.assertEqual(agg.add_tick(float("nan"), t0), [])
        self.assertIsNone(agg.current)

        for i in range(4):
            agg.add_tick(100.0 + i, t0 + timedelta(seconds=5 * i))
        agg.poll(t0 + timedelta(seconds=25))
        self.assertEqual(len(agg.bars), 2)
        self.assertEqual(agg.bars[0].open, 102.0)
        self.assertEqual(agg.bars[1].open, 103.0)

    def test_seed_replace_window(self):
        agg = BarAggregator(5, max_bars=5)
        t0 = datetime(2026, 1, 1, 12, 0, 0)
        bars = [make_bar(t0 + timedelta(seconds=5 * i), 0.001) for i in range(3)]
        agg.seed(bars)
        self.assertEqual(len(agg.bars), 3)
        self.assertIsNone(agg.current)


class ForwardBackwardTests(unittest.TestCase):
    def test_log_likelihood_matches_brute_force_enumeration(self):
        """Check forward filtering against direct summation over all paths."""
        model = MarkovRegime()
        A = np.array(
            [
                [0.70, 0.20, 0.10],
                [0.15, 0.70, 0.15],
                [0.10, 0.20, 0.70],
            ]
        )
        means = np.array([-7.0, -6.0, -5.0])
        stds = np.array([0.4, 0.5, 0.6])
        pi = np.array([0.5, 0.3, 0.2])
        x = np.array([-7.1, -5.9, -5.2, -6.2])
        observed = np.array([True, True, True, True])

        _, _, loglik = model._forward_backward(x, observed, A, means, stds, pi)

        # Direct enumeration of the 3^4 hidden paths.
        log_emit = model._log_emissions(x, observed, means, stds)
        log_pi = np.log(pi)
        log_A = np.log(A)
        total = -math.inf
        for path in itertools.product(range(3), repeat=len(x)):
            lp = log_pi[path[0]] + log_emit[0, path[0]]
            for t in range(1, len(x)):
                lp += log_A[path[t - 1], path[t]] + log_emit[t, path[t]]
            total = np.logaddexp(total, lp)
        self.assertAlmostEqual(loglik, total, places=10)

    def test_missing_observation_matches_brute_force(self):
        model = MarkovRegime()
        A = np.array(
            [
                [0.70, 0.20, 0.10],
                [0.15, 0.70, 0.15],
                [0.10, 0.20, 0.70],
            ]
        )
        means = np.array([-7.0, -6.0, -5.0])
        stds = np.array([0.4, 0.5, 0.6])
        pi = np.array([0.5, 0.3, 0.2])
        x = np.array([-7.1, 0.0, -5.2, 0.0, -6.2])
        observed = np.array([True, False, True, False, True])

        _, _, loglik = model._forward_backward(x, observed, A, means, stds, pi)

        log_emit = model._log_emissions(x, observed, means, stds)
        log_pi = np.log(pi)
        log_A = np.log(A)
        total = -math.inf
        for path in itertools.product(range(3), repeat=len(x)):
            lp = log_pi[path[0]] + log_emit[0, path[0]]
            for t in range(1, len(x)):
                lp += log_A[path[t - 1], path[t]] + log_emit[t, path[t]]
            total = np.logaddexp(total, lp)

        self.assertAlmostEqual(loglik, total, places=10)

        # Sanity: inserting an unobserved bar must not add emission evidence.
        empty_row = model._log_emissions(np.zeros(1), np.array([False]), means, stds)
        self.assertTrue(np.allclose(empty_row, 0.0))

    def test_xi_and_gamma_are_normalized(self):
        model = MarkovRegime()
        rng = np.random.default_rng(1)
        n = 30
        x = rng.normal(-6.5, 0.8, size=n)
        observed = np.ones(n, dtype=bool)
        observed[5] = False
        A = model.DEFAULT_TRANSITION
        gamma, xi_sum, ll = model._forward_backward(
            x, observed, A, model.emission_means, model.emission_stds,
            np.full(3, 1 / 3),
        )
        self.assertTrue(np.isfinite(ll))
        self.assertTrue(np.allclose(gamma.sum(axis=1), 1.0, atol=1e-10))
        # Expected counts come from T-1 transitions, so row sums should total T-1.
        self.assertAlmostEqual(float(xi_sum.sum()), n - 1, places=8)
        self.assertTrue(np.all(xi_sum >= 0))


class MarkovRegimeTests(unittest.TestCase):
    def test_defaults_are_valid_distributions(self):
        model = MarkovRegime()
        self.assertEqual(model.transition_matrix.shape, (3, 3))
        self.assertTrue(np.allclose(model.transition_matrix.sum(axis=1), 1.0))
        self.assertTrue(np.allclose(model.state_probs.sum(), 1.0))
        self.assertTrue(np.all(model.emission_stds > 0))

    def test_log_normal_defaults_preserve_moments(self):
        raw_mean = MarkovRegime._DEFAULT_RAW_MEANS
        raw_std = MarkovRegime._DEFAULT_RAW_STDS
        means, stds = MarkovRegime._lognormal_params_from_moments(raw_mean, raw_std)
        recovered_mean = np.exp(means + 0.5 * stds ** 2)
        recovered_std = recovered_mean * np.sqrt(np.exp(stds ** 2) - 1.0)
        self.assertTrue(np.allclose(recovered_mean, raw_mean))
        self.assertTrue(np.allclose(recovered_std, raw_std))

    def test_filter_prefers_nearby_regime_and_sums_to_one(self):
        model = MarkovRegime()
        low_vol = math.exp(model.emission_means[0])
        high_vol = math.exp(model.emission_means[2])

        state, probs = model.update_volatility(high_vol)
        # First update from uniform: HIGH prior is still 1/3 (sticky prior makes
        # the uniform prior slightly favour the middle after transitions), so
        # check the likelihood effect over repeated observations.
        for _ in range(10):
            state, probs = model.update_volatility(high_vol)
        self.assertEqual(state, 2)
        self.assertGreater(probs[2], 0.9)
        self.assertAlmostEqual(float(probs.sum()), 1.0)

        for _ in range(25):
            state, probs = model.update_volatility(low_vol)
        self.assertEqual(state, 0)
        self.assertGreater(probs[0], 0.5)
        self.assertAlmostEqual(float(probs.sum()), 1.0)

    def test_extreme_observation_does_not_produce_nan(self):
        model = MarkovRegime()
        state, probs = model.update_volatility(1e6)
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=10)
        self.assertIn(state, (0, 1, 2))

    def test_missing_observation_only_propagates_transition(self):
        model = MarkovRegime()
        model.state_probs = np.array([0.7, 0.2, 0.1])
        expected = model.transition_matrix.T @ model.state_probs
        state, probs = model.update_volatility(0.0)
        self.assertTrue(np.allclose(probs, expected))
        self.assertEqual(state, int(np.argmax(expected)))
        self.assertAlmostEqual(float(probs.sum()), 1.0)

    def test_update_bar_sets_regime(self):
        model = MarkovRegime()
        bar = make_bar(datetime(2026, 1, 1), 0.0002)
        state = model.update_bar(bar)
        self.assertEqual(bar.regime, state)

    def test_calibration_failure_keeps_parameters_untouched(self):
        model = MarkovRegime()
        before_A = model.transition_matrix.copy()
        before_means = model.emission_means.copy()
        bars = [make_bar(datetime(2026, 1, 1), 0.001) for _ in range(5)]
        report = model.calibrate(bars)
        self.assertFalse(report.success)
        self.assertEqual(report.n_observations, 5)
        self.assertTrue(np.allclose(model.transition_matrix, before_A))
        self.assertTrue(np.allclose(model.emission_means, before_means))
        self.assertFalse(model.is_calibrated)

    def test_calibration_recovers_three_regimes(self):
        bars = simulate_bars(500, seed=11)
        model = MarkovRegime()
        report = model.calibrate(bars)

        self.assertTrue(report.success, report.message)
        self.assertTrue(report.converged, report.message)
        self.assertTrue(model.is_calibrated)
        self.assertGreater(report.n_observations, 400)
        self.assertTrue(np.isfinite(report.log_likelihood))

        # Transition matrix is still 3x3 and stochastic.
        self.assertEqual(model.transition_matrix.shape, (3, 3))
        self.assertTrue(np.allclose(model.transition_matrix.sum(axis=1), 1.0))
        self.assertTrue(np.all(model.transition_matrix >= 0))
        self.assertTrue(np.all(np.diag(model.transition_matrix) > 0.6))

        # States are ordered LOW < MED < HIGH in median volatility.
        medians = model.emission_medians
        self.assertLess(medians[0], medians[1])
        self.assertLess(medians[1], medians[2])

        # Recovered typical levels should be in the right ballpark of truth.
        truth = np.array([0.0005, 0.002, 0.006])
        self.assertTrue(np.all(np.abs(np.log(medians / truth)) < 0.35),
                        (medians, truth))
        self.assertTrue(np.all(model.emission_stds >= model.MIN_LOG_STD))

        # Filtering on a clearly high-vol observation should identify HIGH.
        state, probs = model.update_volatility(0.02)
        self.assertEqual(state, 2)
        self.assertGreater(probs[2], probs[0])

    def test_calibration_handles_zero_vol_bars_without_fourth_state(self):
        bars = simulate_bars(250, seed=3)
        # Sprinkle in zero-volatility bars, including runs of them.
        for i in range(10, len(bars), 17):
            bars[i].high = bars[i].close
            bars[i].low = bars[i].close
        for i in (50, 51, 52):
            bars[i].high = bars[i].close
            bars[i].low = bars[i].close

        model = MarkovRegime()
        report = model.calibrate(bars)
        self.assertTrue(report.success, report.message)
        self.assertEqual(model.transition_matrix.shape, (3, 3))
        self.assertTrue(np.allclose(model.transition_matrix.sum(axis=1), 1.0))
        self.assertTrue(np.all(np.isfinite(model.emission_means)))
        self.assertTrue(np.all(np.isfinite(model.emission_stds)))
        self.assertLess(report.n_observations, report.n_bars)

    def test_degenerate_constant_volatility_does_not_crash(self):
        bars = [make_bar(datetime(2026, 1, 1), 0.001) for _ in range(60)]
        model = MarkovRegime()
        report = model.calibrate(bars)
        self.assertTrue(report.success, report.message)
        self.assertTrue(np.allclose(model.transition_matrix.sum(axis=1), 1.0))
        self.assertTrue(np.all(model.emission_stds >= model.MIN_LOG_STD))
        state, probs = model.update_volatility(0.001)
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=10)

    def test_calibration_accepts_dict_bars(self):
        bars = simulate_bars(80, seed=5)
        dicts = [
            {"h": b.high, "l": b.low, "c": b.close} for b in bars
        ]
        model = MarkovRegime()
        report = model.calibrate(dicts)
        self.assertTrue(report.success, report.message)

    def test_calibrated_filter_remains_stable(self):
        bars = simulate_bars(300, seed=13)
        model = MarkovRegime()
        report = model.calibrate(bars)
        self.assertTrue(report.success, report.message)
        for bar in bars[-100:]:
            state = model.update_bar(bar)
            self.assertIn(state, (0, 1, 2))
            self.assertTrue(np.all(np.isfinite(model.state_probs)))
            self.assertAlmostEqual(float(model.state_probs.sum()), 1.0, places=10)
            self.assertAlmostEqual(float(model.state_probs.sum()), 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
