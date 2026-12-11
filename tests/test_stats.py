import pytest

from babyactionlm.stats import mcnemar, paired_bootstrap, two_level_bootstrap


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


def test_one_seed_bootstrap_ci_brackets_the_observed_difference_and_is_reproducible():
    a, b = _paired(40, 15)
    first = two_level_bootstrap([a], [b], n_resamples=2000, seed=7)
    assert first.diff == pytest.approx(25 / 105)
    assert 0 < first.ci_low < first.diff < first.ci_high
    assert two_level_bootstrap([a], [b], n_resamples=2000, seed=7) == first


def test_mcnemar_continuity_correction_gives_p_one_when_disagreements_balance():
    assert mcnemar(*_paired(1, 1), exact=False).p_value == 1.0


def test_bootstrap_rejects_empty_rows():
    with pytest.raises(ValueError):
        two_level_bootstrap([[]], [[]])


def test_two_level_bootstrap_observed_diff_is_mean_over_seeds_and_rows():
    a = [[1, 1, 0, 0], [1, 0, 0, 0]]  # mean 0.375
    b = [[0, 0, 0, 1]]  # one seed, mean 0.25
    assert two_level_bootstrap(a, b, n_resamples=200).diff == pytest.approx(0.125)


def test_two_level_bootstrap_identical_models_give_zero_ci_and_p_one():
    a = [[1, 0, 1, 1, 0] * 20] * 3
    result = two_level_bootstrap(a, a, n_resamples=500)
    assert (result.diff, result.ci_low, result.ci_high, result.p_value) == (0.0, 0.0, 0.0, 1.0)


def test_two_level_bootstrap_clear_difference_is_significant():
    result = two_level_bootstrap([[1] * 200] * 3, [[0] * 200] * 3, n_resamples=999)
    assert (result.ci_low, result.ci_high) == (1.0, 1.0)
    assert result.p_value == pytest.approx(2 / 1000)


def test_two_level_bootstrap_resamples_seeds_so_seed_spread_widens_the_ci():
    # Model A: one seed solves everything, the other nothing. Model B: half the rows, both seeds.
    # Resampling seeds puts A's mean at 0, 0.5 or 1, so the CI must reach about -0.5 and +0.5;
    # a rows-only bootstrap of the seed mean would give a CI of exactly 0.
    a = [[1] * 100, [0] * 100]
    b = [[1, 0] * 50, [1, 0] * 50]
    result = two_level_bootstrap(a, b, n_resamples=2000)
    assert result.diff == pytest.approx(0.0)
    assert result.ci_low < -0.4 and result.ci_high > 0.4
    assert result.p_value > 0.5


def test_two_level_bootstrap_rejects_different_row_counts():
    with pytest.raises(ValueError):
        two_level_bootstrap([[1, 0]], [[1, 0, 1]])
