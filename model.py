"""Core bar aggregation and Markov regime-switching model.

This module has no GUI, broker, or plotting dependencies.  Everything here can
be unit-tested with NumPy alone.

Model summary
-------------
The market regime is a 3-state hidden Markov chain (LOW / MED / HIGH
volatility).  Each state emits a log-normal bar volatility, implemented as a
Gaussian emission distribution on ``log(volatility)``:

    log(volatility) | regime = k  ~  Normal(mu_k, sigma_k^2)

Using log-volatility keeps the emission distribution on the positive domain
and reduces the influence of extreme right-tail ranges.  Filtering is done in
log space so a large volatility shock cannot underflow every likelihood to
zero.

Calibration uses Baum-Welch / EM, initialised with deterministic 1-D k-means
(quantile starting centres).  Bars with zero volatility are treated as
*missing observations*, not as a fourth state: they still advance the Markov
chain, but contribute no emission likelihood.  The transition matrix therefore
remains exactly 3 x 3.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import math
from typing import Iterable, Sequence

import numpy as np

REGIME_NAMES: tuple[str, str, str] = ("LOW", "MED", "HIGH")
REGIME_COLORS: tuple[str, str, str] = ("#3fb950", "#d29922", "#f85149")
REGIME_BG_COLORS: tuple[str, str, str] = ("#1a3d1a", "#3d3319", "#3d1a1a")


# =============================================================================
# OHLC BAR AND AGGREGATION
# =============================================================================
class OHLCBar:
    """One OHLC bar.  ``timestamp`` is the start of the bar's time bucket."""

    __slots__ = ("timestamp", "open", "high", "low", "close", "tick_count", "regime")

    def __init__(self, timestamp: datetime, open_price: float):
        self.timestamp = timestamp
        self.open = float(open_price)
        self.high = float(open_price)
        self.low = float(open_price)
        self.close = float(open_price)
        self.tick_count = 1
        self.regime = 0

    def update(self, price: float) -> None:
        price = float(price)
        if price > self.high:
            self.high = price
        if price < self.low:
            self.low = price
        self.close = price
        self.tick_count += 1

    @property
    def volatility(self) -> float:
        """Bar high-low range as a fraction of the close price."""
        if self.close <= 0:
            return 0.0
        return (self.high - self.low) / self.close


class BarAggregator:
    """Build time-aligned OHLC bars from ticks.

    Bars are aligned to wall-clock buckets, e.g. for 5-second bars the bucket
    starts are 12:00:00, 12:00:05, 12:00:10, ...  Empty buckets (no ticks) do
    not create synthetic flat bars.

    This class is intentionally single-threaded: in the dashboard it is only
    touched from Tk's main thread after ticks are drained from a queue.
    """

    def __init__(self, bar_seconds: float, max_bars: int):
        if bar_seconds <= 0:
            raise ValueError("bar_seconds must be positive")
        if max_bars <= 0:
            raise ValueError("max_bars must be positive")
        self.bar_seconds = float(bar_seconds)
        self.max_bars = int(max_bars)
        self.bars: deque[OHLCBar] = deque(maxlen=self.max_bars)
        self.current: OHLCBar | None = None
        self._current_bucket: int | None = None
        self.completed_count = 0

    def _bucket(self, ts: datetime) -> tuple[int, datetime]:
        index = math.floor(ts.timestamp() / self.bar_seconds)
        start = datetime.fromtimestamp(index * self.bar_seconds)
        return index, start

    def add_tick(self, price: float, ts: datetime | None = None) -> list[OHLCBar]:
        """Add a trade tick and return any bar(s) completed by it.

        The first tick in a new bucket closes the previous bar.  If several
        buckets were skipped (quiet period / feed gap), only the previous
        non-empty bar is closed and the new bar starts at the current bucket;
        empty buckets are not fabricated.
        """
        try:
            price = float(price)
        except (TypeError, ValueError):
            return []
        if not math.isfinite(price) or price <= 0:
            return []
        if ts is None:
            ts = datetime.now()

        bucket_index, bucket_start = self._bucket(ts)
        completed: list[OHLCBar] = []

        if self.current is None:
            self.current = OHLCBar(bucket_start, price)
            self._current_bucket = bucket_index
            return completed

        if self._current_bucket is not None and bucket_index > self._current_bucket:
            bar = self._finalize_current()
            if bar is not None:
                completed.append(bar)
            self.current = OHLCBar(bucket_start, price)
            self._current_bucket = bucket_index
        else:
            # Same bucket, or a clock adjustment moved backwards: keep updating.
            self.current.update(price)
        return completed

    def poll(self, now: datetime | None = None) -> list[OHLCBar]:
        """Close the current bar if its bucket has elapsed.

        Called periodically by the UI clock.  Returns a one-element list when a
        bar was closed, otherwise an empty list.  If no tick arrives after the
        close, ``current`` stays ``None`` until the next tick starts a new bar.
        """
        if self.current is None or self._current_bucket is None:
            return []
        if now is None:
            now = datetime.now()
        bucket_index, _ = self._bucket(now)
        if bucket_index > self._current_bucket:
            bar = self._finalize_current()
            return [bar] if bar is not None else []
        return []

    def _finalize_current(self) -> OHLCBar | None:
        bar = self.current
        self.current = None
        self._current_bucket = None
        if bar is None:
            return None
        self.bars.append(bar)
        self.completed_count += 1
        return bar

    def seed(self, bars: Iterable[OHLCBar]) -> None:
        """Replace the completed-bar window with historical bars."""
        self.bars.clear()
        self.bars.extend(bars)
        self.current = None
        self._current_bucket = None

    def clear(self) -> None:
        self.bars.clear()
        self.current = None
        self._current_bucket = None
        self.completed_count = 0

    def snapshot(self) -> tuple[list[OHLCBar], OHLCBar | None]:
        """Return copies of the container lists (bar objects are shared)."""
        return list(self.bars), self.current


# =============================================================================
# MARKOV REGIME MODEL
# =============================================================================
@dataclass(frozen=True)
class CalibrationReport:
    """Result of fitting the regime model to historical bars."""

    success: bool
    message: str
    n_bars: int = 0
    n_observations: int = 0
    iterations: int = 0
    converged: bool = False
    log_likelihood: float = float("nan")


def _logsumexp(a: np.ndarray, axis: int | None = None, keepdims: bool = False):
    """Numerically stable log(sum(exp(a))) with optional axis."""
    a = np.asarray(a, dtype=float)
    if axis is None:
        m = float(np.max(a))
        if not math.isfinite(m):
            return m
        return m + math.log(float(np.sum(np.exp(a - m))))

    m = np.max(a, axis=axis, keepdims=True)
    finite = np.isfinite(m)
    m_safe = np.where(finite, m, 0.0)
    s = np.sum(np.exp(a - m_safe), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        out = m_safe + np.log(s)
    out = np.where(finite, out, m)
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def _bar_volatility(bar) -> float:
    """Extract volatility from an OHLCBar or a historical-bar dictionary."""
    if isinstance(bar, dict):
        try:
            high = float(bar["high"] if "high" in bar else bar["h"])
            low = float(bar["low"] if "low" in bar else bar["l"])
            close = float(bar["close"] if "close" in bar else bar["c"])
        except (KeyError, TypeError, ValueError):
            return 0.0
        return (high - low) / close if close > 0 else 0.0
    try:
        return float(bar.volatility)
    except (AttributeError, TypeError, ValueError):
        return 0.0


class MarkovRegime:
    """3-state hidden Markov model over log-volatility.

    State 0 = LOW, state 1 = MED, state 2 = HIGH.  After calibration the
    states are ordered by increasing expected log-volatility.
    """

    N_STATES = 3
    MIN_CALIBRATION_OBSERVATIONS = 20
    MAX_EM_ITERATIONS = 100
    EM_TOLERANCE = 1e-7
    MIN_LOG_STD = 0.05

    # Prior transition counts (like pseudo-observations).  This gently favours
    # staying in the same regime and makes LOW <-> HIGH direct jumps less likely.
    TRANSITION_PRIOR = np.array(
        [
            [1.20, 0.15, 0.05],
            [0.15, 1.00, 0.15],
            [0.05, 0.15, 1.20],
        ],
        dtype=float,
    )
    PI_PRIOR = np.full(3, 0.10, dtype=float)

    # Sensible fallback parameters, expressed in raw volatility terms and
    # converted to log-normal parameters below.  These are only used until the
    # model is calibrated, or if calibration is declined for lack of history.
    DEFAULT_TRANSITION = np.array(
        [
            [0.90, 0.08, 0.02],
            [0.10, 0.80, 0.10],
            [0.02, 0.08, 0.90],
        ],
        dtype=float,
    )
    _DEFAULT_RAW_MEANS = np.array([0.0005, 0.002, 0.005], dtype=float)
    _DEFAULT_RAW_STDS = np.array([0.0003, 0.001, 0.003], dtype=float)

    def __init__(self):
        self.n_states = self.N_STATES
        self.colors = REGIME_COLORS
        self.bg_colors = REGIME_BG_COLORS

        self.transition_matrix = self.DEFAULT_TRANSITION.copy()
        means, stds = self._lognormal_params_from_moments(
            self._DEFAULT_RAW_MEANS, self._DEFAULT_RAW_STDS
        )
        self.emission_means = means
        self.emission_stds = stds

        self.state_probs = np.full(self.n_states, 1.0 / self.n_states, dtype=float)
        self.current_state = 0
        self.is_calibrated = False
        self.calibration_report: CalibrationReport | None = None

    # ------------------------------------------------------------------ maths
    @staticmethod
    def _lognormal_params_from_moments(
        means: np.ndarray, stds: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert raw mean/std of volatility into Normal(log(vol)) params.

        If X is log-normal with log(X) ~ N(mu, sigma^2):
            CV^2 = exp(sigma^2) - 1
            E[X] = exp(mu + sigma^2 / 2)
        """
        means = np.asarray(means, dtype=float)
        stds = np.asarray(stds, dtype=float)
        var_log = np.log1p((stds / means) ** 2)
        mean_log = np.log(means) - 0.5 * var_log
        return mean_log, np.sqrt(var_log)

    @property
    def emission_medians(self) -> np.ndarray:
        """Median raw volatility for each regime (exp of log-vol means)."""
        return np.exp(self.emission_means)

    @staticmethod
    def _log_gaussian(x: float, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
        """Vector of log N(x; mean_k, std_k) for all regimes."""
        z = (x - means) / stds
        return -0.5 * z * z - np.log(stds) - 0.5 * math.log(2.0 * math.pi)

    def _log_emissions(
        self,
        obs: np.ndarray,
        observed: np.ndarray,
        means: np.ndarray,
        stds: np.ndarray,
    ) -> np.ndarray:
        """T x K matrix of log emission densities; missing bars emit 0 (=1)."""
        n = len(obs)
        log_emit = np.zeros((n, self.n_states), dtype=float)
        if np.any(observed):
            x = obs[observed][:, None]
            log_emit[observed] = (
                -0.5 * ((x - means[None, :]) / stds[None, :]) ** 2
                - np.log(stds[None, :])
                - 0.5 * math.log(2.0 * math.pi)
            )
        return log_emit

    def _forward_backward(
        self,
        obs: np.ndarray,
        observed: np.ndarray,
        A: np.ndarray,
        means: np.ndarray,
        stds: np.ndarray,
        pi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Log-space forward-backward for EM.

        Returns
        -------
        gamma : (T, K) posterior state probabilities P(state_t | obs_1:T)
        xi_sum : (K, K) expected transition counts sum_t P(s_t=i, s_{t+1}=j | obs)
        log_likelihood : log P(obs_1:T)
        """
        n = len(obs)
        k = self.n_states
        tiny = 1e-300
        log_pi = np.log(np.maximum(pi, tiny))
        log_A = np.log(np.maximum(A, tiny))
        log_emit = self._log_emissions(obs, observed, means, stds)

        # Forward pass, normalising each row and accumulating the evidence.
        log_alpha = np.empty((n, k), dtype=float)
        first = log_pi + log_emit[0]
        norm = float(_logsumexp(first))
        log_alpha[0] = first - norm
        log_likelihood = norm
        for t in range(1, n):
            acc = _logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)
            cur = log_emit[t] + acc
            norm = float(_logsumexp(cur))
            log_alpha[t] = cur - norm
            log_likelihood += norm

        # Backward pass.  Normalising each row is safe: constants cancel when
        # gamma and xi are normalised below.
        log_beta = np.zeros((n, k), dtype=float)
        for t in range(n - 2, -1, -1):
            future = log_emit[t + 1] + log_beta[t + 1]
            cur = _logsumexp(log_A + future[None, :], axis=1)
            norm = float(_logsumexp(cur))
            log_beta[t] = cur - norm

        log_gamma = log_alpha + log_beta
        log_gamma -= _logsumexp(log_gamma, axis=1, keepdims=True)
        gamma = np.exp(log_gamma)
        gamma /= gamma.sum(axis=1, keepdims=True)

        xi_sum = np.zeros((k, k), dtype=float)
        for t in range(n - 1):
            future = log_emit[t + 1] + log_beta[t + 1]
            log_xi = log_alpha[t][:, None] + log_A + future[None, :]
            log_xi -= float(_logsumexp(log_xi))
            xi_sum += np.exp(log_xi)

        return gamma, xi_sum, float(log_likelihood)

    # ------------------------------------------------------------- public API
    def reset_state(self) -> None:
        """Reset the filtered belief state (parameters are left untouched)."""
        self.state_probs = np.full(self.n_states, 1.0 / self.n_states, dtype=float)
        self.current_state = 0

    @staticmethod
    def _volatility_to_obs(volatility: float) -> float | None:
        """Return log-volatility, or None when the observation is missing."""
        try:
            vol = float(volatility)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(vol) or vol <= 0:
            return None
        return math.log(vol)

    def _filter(self, volatility: float, bar: OHLCBar | None = None) -> int:
        """One Bayesian filtering step with a possibly missing observation."""
        prior = self.transition_matrix.T @ self.state_probs
        prior = np.maximum(prior, 1e-300)
        prior /= prior.sum()

        obs = self._volatility_to_obs(volatility)
        if obs is None:
            # Zero-volatility bar: advance the chain, but do not invent an
            # emission observation.
            posterior = prior
        else:
            log_lik = self._log_gaussian(
                obs, self.emission_means, self.emission_stds
            )
            log_post = np.log(prior) + log_lik
            finite = np.isfinite(log_post)
            if not np.any(finite):
                posterior = prior
            else:
                m = float(np.max(log_post[finite]))
                shifted = np.where(finite, log_post - m, -np.inf)
                posterior = np.exp(shifted)
                total = float(posterior.sum())
                posterior = posterior / total if total > 0 else prior

        self.state_probs = posterior
        self.current_state = int(np.argmax(posterior))
        if bar is not None:
            bar.regime = self.current_state
        return self.current_state

    def update_bar(self, bar: OHLCBar) -> int:
        """Update the filter with one completed bar and assign its regime."""
        return self._filter(bar.volatility, bar)

    def get_regime(self, bars: Sequence[OHLCBar]) -> int:
        """Backward-compatible helper: update using the most recent bar."""
        if not bars:
            return self.current_state
        return self.update_bar(bars[-1])

    def update_volatility(self, volatility: float) -> tuple[int, np.ndarray]:
        """Update from a raw volatility number (useful for tests/analysis)."""
        state = self._filter(volatility, None)
        return state, self.state_probs.copy()

    # ------------------------------------------------------------ calibration
    def calibrate(self, bars: Iterable[OHLCBar | dict]) -> CalibrationReport:
        """Fit transition and log-normal emission parameters with EM.

        Zero-volatility bars stay in the timeline.  They add no emission
        likelihood, but forward-backward still sums over their possible hidden
        states and transition probabilities.  This is the mathematically clean
        alternative to either labelling them LOW or dropping them (which would
        create false adjacency between their neighbours).
        """
        bars = list(bars)
        n_bars = len(bars)
        vols = np.array([_bar_volatility(b) for b in bars], dtype=float)
        observed = np.isfinite(vols) & (vols > 0)
        n_obs = int(observed.sum())

        if n_obs < self.MIN_CALIBRATION_OBSERVATIONS:
            report = CalibrationReport(
                success=False,
                message=(
                    f"need at least {self.MIN_CALIBRATION_OBSERVATIONS} "
                    f"positive-volatility bars, got {n_obs} of {n_bars}"
                ),
                n_bars=n_bars,
                n_observations=n_obs,
            )
            self.calibration_report = report
            return report

        obs = np.zeros(n_bars, dtype=float)
        obs[observed] = np.log(vols[observed])
        x_valid = obs[observed]

        # --- Initialisation: 1-D k-means on log-volatility ------------------
        # Quantile centres are a deterministic starting point.  A plain
        # 33/67 percentile split is too easily contaminated when regimes are
        # uneven or persistent (the top bucket can contain two true regimes),
        # which can trap EM in a poor local optimum.
        global_mean = float(np.mean(x_valid))
        global_std = max(float(np.std(x_valid)), self.MIN_LOG_STD)
        centers = np.percentile(x_valid, [100.0 / 6.0, 50.0, 500.0 / 6.0])
        valid_labels = np.argmin(
            np.abs(x_valid[:, None] - centers[None, :]), axis=1
        ).astype(int)
        for _ in range(50):
            distances = np.abs(x_valid[:, None] - centers[None, :])
            valid_labels = np.argmin(distances, axis=1).astype(int)
            new_centers = centers.copy()
            for k in range(self.n_states):
                vals = x_valid[valid_labels == k]
                if len(vals) > 0:
                    new_centers[k] = float(np.mean(vals))
                elif len(x_valid) > 0:
                    # Re-seed an empty cluster at the worst-explained point.
                    new_centers[k] = float(x_valid[int(np.argmax(np.min(distances, axis=1)))])
            if np.allclose(new_centers, centers, atol=1e-12):
                break
            centers = new_centers

        # Put cluster labels in ascending log-volatility order.
        order = np.argsort(centers, kind="stable")
        centers = centers[order]
        remap = np.empty(self.n_states, dtype=int)
        remap[order] = np.arange(self.n_states)
        valid_labels = remap[valid_labels]

        # labels keeps the full timeline; -1 marks an unobserved bar.  It is a
        # mask, never a fourth state, and only observed-adjacent pairs are
        # counted for initial transition estimates.
        labels = np.full(n_bars, -1, dtype=int)
        labels[observed] = valid_labels

        means = centers.copy()
        stds = np.empty(self.n_states, dtype=float)
        for k in range(self.n_states):
            vals = x_valid[valid_labels == k]
            if len(vals) >= 2:
                stds[k] = max(float(np.std(vals)), self.MIN_LOG_STD)
            else:
                stds[k] = global_std

        counts = np.zeros((self.n_states, self.n_states), dtype=float)
        for t in range(1, n_bars):
            prev_label = int(labels[t - 1])
            curr_label = int(labels[t])
            if prev_label >= 0 and curr_label >= 0:
                counts[prev_label, curr_label] += 1.0
        A = counts + self.TRANSITION_PRIOR
        A /= A.sum(axis=1, keepdims=True)
        pi = np.full(self.n_states, 1.0 / self.n_states, dtype=float)

        # --- EM / Baum-Welch ------------------------------------------------
        prev_ll = -math.inf
        converged = False
        iterations = 0
        for iteration in range(1, self.MAX_EM_ITERATIONS + 1):
            iterations = iteration
            gamma, xi_sum, ll = self._forward_backward(
                obs, observed, A, means, stds, pi
            )

            # M-step for emissions: only observed bars contribute.
            w = gamma[observed]                       # (n_obs, K)
            w_sum = w.sum(axis=0)
            new_means = means.copy()
            new_stds = stds.copy()
            positive = w_sum > 1e-12
            if np.any(positive):
                wp = w[:, positive]
                ws = w_sum[positive]
                xp = x_valid[:, None]
                new_means[positive] = (wp * xp).sum(axis=0) / ws
                diff = xp - new_means[positive][None, :]
                var = (wp * diff * diff).sum(axis=0) / ws
                new_stds[positive] = np.maximum(
                    np.sqrt(np.maximum(var, 1e-12)), self.MIN_LOG_STD
                )

            new_pi = gamma[0] + self.PI_PRIOR
            new_pi /= new_pi.sum()

            new_A = xi_sum + self.TRANSITION_PRIOR
            new_A /= new_A.sum(axis=1, keepdims=True)

            delta = max(
                float(np.max(np.abs(new_means - means))),
                float(np.max(np.abs(new_stds - stds))),
                float(np.max(np.abs(new_A - A))),
                float(np.max(np.abs(new_pi - pi))),
            )
            means, stds, A, pi = new_means, new_stds, new_A, new_pi

            if (
                iteration > 1
                and abs(ll - prev_ll) <= self.EM_TOLERANCE * (1.0 + abs(prev_ll))
                and delta <= 1e-5
            ):
                converged = True
                break
            prev_ll = ll

        # Final evaluation with the fitted parameters.
        gamma, xi_sum, final_ll = self._forward_backward(
            obs, observed, A, means, stds, pi
        )

        # Relabel states consistently by increasing mean log-volatility.  The
        # transition matrix and initial distribution must be permuted with the
        # emissions; this was a latent inconsistency in the old code.
        order = np.argsort(means, kind="stable")
        means = means[order]
        stds = stds[order]
        A = A[np.ix_(order, order)]
        pi = pi[order]

        self.transition_matrix = A
        self.emission_means = means
        self.emission_stds = stds
        self.is_calibrated = True
        self.reset_state()

        medians = np.exp(means) * 100.0
        report = CalibrationReport(
            success=True,
            message=(
                f"EM fit on {n_obs} observed bars in {iterations} iterations; "
                f"median range LOW {medians[0]:.3f}% / MED {medians[1]:.3f}% / "
                f"HIGH {medians[2]:.3f}%"
            ),
            n_bars=n_bars,
            n_observations=n_obs,
            iterations=iterations,
            converged=converged,
            log_likelihood=final_ll,
        )
        self.calibration_report = report
        return report
