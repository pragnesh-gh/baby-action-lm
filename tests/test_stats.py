import pytest

from babyactionlm.stats import mcnemar, paired_bootstrap


def _paired(b, c, both_right=30, both_wrong=20):
    """Per-row 0/1 vectors with b rows only A got right and c rows only B got right."""
    a = [1] * b + [0] * c + [1] * both_right + [0] * both_wrong
    other = [0] * b + [1] * c + [1] * both_right + [0] * both_wrong
    return a, other


def test_mcnemar_exact_ticket_example():
    result = mcnemar(*_paired(40, 15))
    assert (result.b, result.c) == (40, 15)
    assert 0.0005 < result.p_value < 0.002


def test_mcnemar_with_continuity_correction_ticket_example():
    # chi2 = (|40 - 15| - 1)^2 / 55 = 10.47 -> p = 0.0012
    assert mcnemar(*_paired(40, 15), exact=False).p_value == pytest.approx(0.00121, abs=1e-4)


def test_mcnemar_no_disagreement_gives_p_one():
    assert mcnemar([1, 0, 1], [1, 0, 1]).p_value == 1.0


def test_mcnemar_rejects_unpaired_vectors():
    with pytest.raises(ValueError):
        mcnemar([1, 0], [1])


def test_bootstrap_ci_of_identical_models_is_zero():
    a = [1, 0, 1, 1, 0] * 20
    result = paired_bootstrap(a, a, n_resamples=500, seed=1)
    assert (result.diff, result.ci_low, result.ci_high) == (0.0, 0.0, 0.0)


def test_bootstrap_ci_brackets_the_observed_difference_and_is_reproducible():
    a, b = _paired(40, 15)
    first = paired_bootstrap(a, b, n_resamples=2000, seed=7)
    assert first.diff == pytest.approx(25 / 105)
    assert 0 < first.ci_low < first.diff < first.ci_high
    assert paired_bootstrap(a, b, n_resamples=2000, seed=7) == first


def test_bootstrap_rejects_empty_vectors():
    with pytest.raises(ValueError):
        paired_bootstrap([], [])


def test_mcnemar_continuity_correction_gives_p_one_when_disagreements_balance():
    assert mcnemar(*_paired(1, 1), exact=False).p_value == 1.0
