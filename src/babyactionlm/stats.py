"""Paired significance tests for comparing two models on the same eval rows.

`mcnemar` and `paired_bootstrap` take two per-row score vectors in the same row order
(usually 0/1 correctness). `two_level_bootstrap` takes two (seeds x rows) score
matrices; with one seed per model it is the plain paired row bootstrap. `make_results` uses
`mcnemar` and `two_level_bootstrap`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class McNemarResult:
    """b = rows only model A got right, c = rows only model B got right."""

    b: int
    c: int
    p_value: float


def mcnemar(a: Sequence[int], b: Sequence[int], *, exact: bool = True) -> McNemarResult:
    """Two-sided McNemar test on paired 0/1 correctness vectors.

    The exact version is a binomial test on the disagreeing rows and works for any count.
    With `exact=False` it uses the chi-squared statistic with continuity correction.
    """
    if len(a) != len(b):
        raise ValueError(f"paired vectors must have the same length, got {len(a)} and {len(b)}")
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    if n == 0:
        return McNemarResult(only_a, only_b, 1.0)
    if exact:
        tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
        p_value = min(1.0, 2 * tail)
    else:
        chi2 = max(0, abs(only_a - only_b) - 1) ** 2 / n
        p_value = math.erfc(math.sqrt(chi2 / 2))
    return McNemarResult(only_a, only_b, p_value)


@dataclass(frozen=True)
class BootstrapResult:
    """Observed mean difference (A - B) and its percentile confidence interval."""

    diff: float
    ci_low: float
    ci_high: float


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> BootstrapResult:
    """Paired bootstrap CI for mean(a) - mean(b), resampling eval rows with replacement."""
    if len(a) != len(b):
        raise ValueError(f"paired vectors must have the same length, got {len(a)} and {len(b)}")
    if not a:
        raise ValueError("paired_bootstrap needs at least one row")
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    resampled = diffs[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(resampled, [alpha, 1 - alpha])
    return BootstrapResult(float(diffs.mean()), float(low), float(high))


@dataclass(frozen=True)
class TwoLevelResult:
    """Observed mean difference (A - B), its percentile CI and a two-sided bootstrap p-value."""

    diff: float
    ci_low: float
    ci_high: float
    p_value: float


def _resampled_means(scores: np.ndarray, rows: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Return the mean score per resample: the mean of the drawn seeds over the drawn rows.

    ``scores`` is (seeds x rows). ``rows`` and ``seeds`` hold one line of drawn indices per resample.
    """
    per_seed = scores[:, rows].mean(axis=2)
    picked = np.take_along_axis(per_seed.T, seeds, axis=1)
    return picked.mean(axis=1)


def two_level_bootstrap(
    a: Sequence[Sequence[float]] | np.ndarray,
    b: Sequence[Sequence[float]] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
    batch_size: int = 1_000,
) -> TwoLevelResult:
    """Paired bootstrap over eval rows and training seeds for mean(A) - mean(B).

    `a` and `b` are (seeds x rows) score matrices on the same rows in the same order. Each
    resample draws the rows once (shared by both models, which keeps the pairing) and draws
    each model's seeds with replacement, so seed-to-seed spread widens the interval. With
    one seed per model this is the plain paired row bootstrap.

    p = 2 * min(share of resampled differences <= 0, share >= 0), with the +1 correction
    so it is never exactly 0, capped at 1.
    """
    sa, sb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if sa.ndim != 2 or sb.ndim != 2 or sa.shape[1] != sb.shape[1]:
        raise ValueError(f"need (seeds x rows) matrices on the same rows, got {sa.shape} and {sb.shape}")
    if sa.shape[1] == 0:
        raise ValueError("two_level_bootstrap needs at least one row")
    n_rows = sa.shape[1]
    rng = np.random.default_rng(seed)
    diffs = []
    for start in range(0, n_resamples, batch_size):
        size = min(batch_size, n_resamples - start)
        rows = rng.integers(0, n_rows, size=(size, n_rows))
        seeds_a = rng.integers(0, sa.shape[0], size=(size, sa.shape[0]))
        seeds_b = rng.integers(0, sb.shape[0], size=(size, sb.shape[0]))
        diffs.append(_resampled_means(sa, rows, seeds_a) - _resampled_means(sb, rows, seeds_b))
    resampled = np.concatenate(diffs)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(resampled, [alpha, 1 - alpha])
    tail = min(np.sum(resampled <= 0), np.sum(resampled >= 0))
    p_value = min(1.0, 2 * (tail + 1) / (n_resamples + 1))
    return TwoLevelResult(float(sa.mean() - sb.mean()), float(low), float(high), float(p_value))
