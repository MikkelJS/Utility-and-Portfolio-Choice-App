import numpy as np
import pytest

from src.portfolio import (
    mean_variance_alpha,
    optimal_alpha,
    portfolio_expected_utility,
    portfolio_wealth,
)
from src.utility import cara_utility, crra_utility

RETURNS = [1.25, 0.85]
PROBS = [0.5, 0.5]
RF = 1.02


def test_portfolio_wealth_formula():
    # alpha = 0.5: W1 = 1.02 + 0.5 * (R - 1.02)
    assert portfolio_wealth(0.5, 1, RETURNS, RF) == pytest.approx([1.135, 0.935])


def test_alpha_zero_is_risk_free():
    assert portfolio_wealth(0, 2, RETURNS, RF) == pytest.approx([2.04, 2.04])


def test_optimum_beats_neighbours():
    best = optimal_alpha(1, RETURNS, PROBS, RF, crra_utility, 2)
    eu_best = portfolio_expected_utility(best, 1, RETURNS, PROBS, RF, crra_utility, 2)
    for a in [best - 0.05, best + 0.05]:
        assert eu_best >= portfolio_expected_utility(
            a, 1, RETURNS, PROBS, RF, crra_utility, 2
        )


def test_no_risk_premium_means_no_risky_investment():
    # E[R] = 1.02 = Rf
    assert optimal_alpha(
        1, [1.22, 0.82], PROBS, RF, crra_utility, 2, bounds=(-1, 1)
    ) == pytest.approx(0, abs=1e-4)


def test_alpha_falls_with_risk_aversion():
    alphas = [
        optimal_alpha(1, RETURNS, PROBS, RF, crra_utility, g) for g in [1, 2, 5, 10]
    ]
    assert np.all(np.diff(alphas) < 0)


def test_crra_alpha_independent_of_wealth():
    a1 = optimal_alpha(1, RETURNS, PROBS, RF, crra_utility, 2)
    a10 = optimal_alpha(10, RETURNS, PROBS, RF, crra_utility, 2)
    assert a1 == pytest.approx(a10, abs=1e-4)


def test_cara_amount_independent_of_wealth():
    amount1 = optimal_alpha(1, RETURNS, PROBS, RF, cara_utility, 2, bounds=(0, 5)) * 1
    amount4 = optimal_alpha(4, RETURNS, PROBS, RF, cara_utility, 2, bounds=(0, 5)) * 4
    assert amount1 == pytest.approx(amount4, abs=1e-3)


def test_mean_variance_formula_crra():
    # (1.05 - 1.02) / (2 * 0.04) = 0.375
    assert mean_variance_alpha(1, RETURNS, PROBS, RF, crra_utility, 2) == pytest.approx(
        0.375
    )


def test_mean_variance_close_to_numerical():
    numerical = optimal_alpha(1, RETURNS, PROBS, RF, crra_utility, 5)
    approx = mean_variance_alpha(1, RETURNS, PROBS, RF, crra_utility, 5)
    assert approx == pytest.approx(numerical, rel=0.05)


def test_infeasible_bounds_raise():
    # alpha above 6 makes wealth negative in the bad state
    with pytest.raises(ValueError):
        optimal_alpha(1, RETURNS, PROBS, RF, crra_utility, 2, bounds=(7, 20))


def test_cara_amount_correct_at_large_wealth():
    # a * W0 = 800 would underflow without the rescaling in portfolio_expected_utility
    amount_small = (
        optimal_alpha(10, RETURNS, PROBS, RF, cara_utility, 0.4, bounds=(0, 1)) * 10
    )
    amount_large = (
        optimal_alpha(2000, RETURNS, PROBS, RF, cara_utility, 0.4, bounds=(0, 1)) * 2000
    )
    assert amount_large == pytest.approx(amount_small, rel=1e-3)


@pytest.mark.parametrize("wealth", [1, 10_000, 1_000_000])
@pytest.mark.parametrize("gamma", [2, 5, 10])
def test_crra_alpha_matches_closed_form_at_large_wealth(wealth, gamma):
    # Two equally likely states: the first-order condition gives
    # alpha* = Rf * (k - 1) / (up + k * down) with k = (up / down)^(1 / gamma)
    returns = [1.28, 0.88]
    up, down = returns[0] - RF, RF - returns[1]
    k = (up / down) ** (1 / gamma)
    expected = RF * (k - 1) / (up + k * down)
    assert optimal_alpha(
        wealth, returns, PROBS, RF, crra_utility, gamma
    ) == pytest.approx(expected, abs=1e-4)
