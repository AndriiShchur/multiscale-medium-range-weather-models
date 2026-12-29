"""Calendar-distance dependent Gaussian multiplier inference for paired errors.

Shao (2010), doi:10.1198/jasa.2009.tm08744, supplies the dependent-wild
bootstrap framework. This implementation uses linearised smooth statistics,
quadratic-spectral (primary) and Bartlett covariance kernels, actual elapsed
time and fixed calendar-quarter centring. It never concatenates observations.
"""

from __future__ import annotations

from statistics import NormalDist
import numpy as np

NORMAL_975 = NormalDist().inv_cdf(0.975)


def temporal_kernel(times, bandwidth_days=14, kernel="quadratic_spectral"):
    times = np.asarray(times, dtype=np.int64)
    if times.ndim != 1 or not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Times must be one-dimensional, unique and increasing")
    if bandwidth_days <= 0:
        raise ValueError("Bandwidth must be positive")
    x = (times[:, None] - times[None, :]).astype(float) / (bandwidth_days * 86400)
    if kernel == "bartlett":
        return np.maximum(1 - np.abs(x), 0)
    if kernel != "quadratic_spectral":
        raise ValueError("Unknown multiplier covariance kernel")
    z = 6 * np.pi * x / 5
    result = np.ones_like(x)
    mask = np.abs(z) > 1e-4
    result[mask] = 3 * (np.sin(z[mask]) / z[mask] - np.cos(z[mask])) / z[mask] ** 2
    # Stable series around zero avoids cancellation at very short distances.
    result[~mask] = 1 - z[~mask] ** 2 / 10 + z[~mask] ** 4 / 280
    return result


def centre_scores(scores, strata=None):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        scores = scores[:, None]
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite influence score")
    result = scores.copy()
    labels = np.zeros(len(scores), dtype=int) if strata is None else np.asarray(strata)
    if labels.shape != (len(scores),):
        raise ValueError("Strata must match origins")
    for value in np.unique(labels):
        selected = labels == value
        result[selected] -= result[selected].mean(axis=0)
    return result


def metric_and_influence(absolute, squared, counts, metric):
    absolute, squared, counts = map(lambda x: np.asarray(x, dtype=float), (absolute, squared, counts))
    if absolute.shape != squared.shape or absolute.shape != counts.shape:
        raise ValueError("Sufficient-statistic shapes differ")
    if np.any(counts <= 0) or np.any(absolute < 0) or np.any(squared < 0):
        raise ValueError("Invalid sufficient statistics")
    mean_count = counts.mean(axis=0)
    if metric == "MAE":
        point = absolute.sum(axis=0) / counts.sum(axis=0)
        return point, (absolute - counts * point) / mean_count
    if metric != "RMSE":
        raise ValueError("Unknown error metric")
    mse = squared.sum(axis=0) / counts.sum(axis=0)
    point = np.sqrt(mse)
    if np.any(point <= 0):
        raise ValueError("RMSE linearisation requires a positive population error estimate")
    return point, (squared - counts * mse) / (2 * point * mean_count)


def paired_scores(left, right, metric):
    """Inputs [origins,3] have absolute totals, squared totals and counts."""
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 3:
        raise ValueError("Expected paired [origins,3] arrays")
    if not np.array_equal(left[:, 2], right[:, 2]):
        raise ValueError("Paired verification counts differ")
    method, mscore = metric_and_influence(*left.T, metric)
    reference, rscore = metric_and_influence(*right.T, metric)
    if reference <= 0:
        raise ValueError("Skill requires positive reference error")
    difference = method - reference
    skill = 100 * (1 - method / reference)
    dscore = mscore - rscore
    sscore = -100 * mscore / reference + 100 * method * rscore / reference**2
    return dict(
        error_method=float(method),
        error_reference=float(reference),
        difference_method_minus_reference=float(difference),
        skill_pct=float(skill),
    ), np.column_stack([dscore, sscore])


def standard_errors(scores, covariance, strata=None):
    centred = centre_scores(scores, strata)
    variance = np.sum(centred * (covariance @ centred), axis=0) / len(centred) ** 2
    if np.min(variance) < -1e-12:
        raise ValueError("Negative multiplier variance")
    return np.sqrt(np.maximum(variance, 0)), centred


def interval(point, standard_error):
    # Exact conditional Gaussian quantiles of the linearised DWB score.
    # There is no Monte Carlo quantile error and no model-seed operation.
    half = NORMAL_975 * standard_error
    return float(point - half), float(point + half)


def gaussian_reference_critical(covariance, strata, *, draws=100000, seed=20261204):
    """Fixed-design, fixed-bandwidth Gaussian pivotal calibration.

    The reference pivot is sqrt(n)*mean(Z) /
    sqrt((PZ)' K (PZ)/n), with IID standard normal Z and quarter-demeaning
    projection P. The numerator and projected denominator are independent.
    Diagonalising PKP gives an efficient exact finite-design simulation.
    This addresses variance-estimation/centring effects, not just location
    bias. It is a fixed-b-inspired extension, not a theorem for weather data.
    """
    labels = np.asarray(strata)
    n = len(labels)
    if covariance.shape != (n, n):
        raise ValueError("Covariance/strata mismatch")
    projected = centre_scores(covariance, labels)
    projected = centre_scores(projected.T, labels).T
    projected = (projected + projected.T) / 2
    eigen = np.linalg.eigvalsh(projected)
    if eigen.min() < -1e-8:
        raise ValueError("Projected covariance is not PSD")
    eigen = eigen[eigen > 1e-10]
    rng = np.random.default_rng(seed)
    pieces = []
    for first in range(0, draws, 2000):
        count = min(2000, draws - first)
        denominator = np.sqrt((rng.normal(size=(count, len(eigen))) ** 2) @ eigen / n)
        pieces.append(np.abs(rng.normal(size=count)) / denominator)
    absolute_pivots = np.concatenate(pieces)
    critical = float(np.quantile(absolute_pivots, 0.95))
    return critical, dict(
        reference_draws=draws,
        reference_rng_seed=seed,
        nonzero_projected_eigenvalues=len(eigen),
        expected_reference_variance_estimate=float(eigen.sum() / n),
        effective_reference_degrees_of_freedom=float(eigen.sum() ** 2 / (eigen @ eigen)),
        critical_value=critical,
        guard_97_5_critical_value=float(np.quantile(absolute_pivots, 0.975)),
        normal_critical_value=NORMAL_975,
    )
