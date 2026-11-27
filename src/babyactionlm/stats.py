"""Paired significance tests for comparing two models on the same eval rows.

`mcnemar` and `paired_bootstrap` take two per-row score vectors in the same row order
(usually 0/1 correctness).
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
