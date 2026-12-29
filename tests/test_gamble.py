import numpy as np
import pytest

from src.gamble import (
    arrow_pratt_risk_premium,
    certainty_equivalent,
    expected_utility,
    expected_value,
    risk_premium,
    validate_gamble,
    variance,
)
from src.utility import cara_utility, crra_utility, quad_utility

OUTCOMES = [1, 3]
PROBS = [0.5, 0.5]


# --- Basic statistics -------------------------------------------------------


def test_expected_value_fifty_fifty():
    assert expected_value(OUTCOMES, PROBS) == pytest.approx(2.0)


def test_variance_fifty_fifty():
    assert variance(OUTCOMES, PROBS) == pytest.approx(1.0)


def test_expected_utility_log():
    assert expected_utility(OUTCOMES, PROBS, crra_utility, 1) == pytest.approx(
        0.5 * np.log(3)
    )


# --- Certainty equivalent and risk premium ----------------------------------


def test_certainty_equivalent_log_is_sqrt_3():
    assert certainty_equivalent(OUTCOMES, PROBS, crra_utility, 1) == pytest.approx(
        np.sqrt(3)
    )


def test_certainty_equivalent_solves_definition():
    # u(CE) must equal E[u(x)] for every utility type
    for u, param in [(crra_utility, 2), (cara_utility, 2), (quad_utility, 0.1)]:
        ce = certainty_equivalent(OUTCOMES, PROBS, u, param)
        assert u(ce, param) == pytest.approx(
            expected_utility(OUTCOMES, PROBS, u, param)
        )


def test_certainty_equivalent_below_expected_value():
    # Jensen's inequality: a risk-averse investor values the gamble below E[x]
    for u, param in [(crra_utility, 2), (cara_utility, 2), (quad_utility, 0.1)]:
        assert certainty_equivalent(OUTCOMES, PROBS, u, param) < expected_value(
            OUTCOMES, PROBS
        )


def test_certainty_equivalent_falls_with_risk_aversion():
    ces = [
        certainty_equivalent(OUTCOMES, PROBS, crra_utility, g) for g in [0.5, 1, 2, 5]
    ]
    assert np.all(np.diff(ces) < 0)


def test_risk_premium_vanishes_as_gamma_goes_to_zero():
    assert risk_premium(OUTCOMES, PROBS, crra_utility, 0.001) == pytest.approx(
        0, abs=1e-3
    )


def test_risk_premium_zero_for_sure_outcome():
    assert risk_premium([2, 2], PROBS, crra_utility, 2) == pytest.approx(0, abs=1e-12)


def test_arrow_pratt_close_for_small_gamble():
    small = [1.9, 2.1]
    exact = risk_premium(small, PROBS, crra_utility, 2)
    approx = arrow_pratt_risk_premium(small, PROBS, crra_utility, 2)
    assert approx == pytest.approx(exact, rel=0.01)


# --- Errors -----------------------------------------------------------------


def test_probabilities_must_sum_to_one():
    with pytest.raises(ValueError):
        validate_gamble(OUTCOMES, [0.5, 0.6])


def test_probabilities_must_be_non_negative():
    with pytest.raises(ValueError):
        validate_gamble(OUTCOMES, [1.5, -0.5])


def test_lengths_must_match():
    with pytest.raises(ValueError):
        validate_gamble([1, 2, 3], PROBS)


def test_empty_gamble_rejected():
    with pytest.raises(ValueError):
        validate_gamble([], [])


def test_floating_point_probabilities_accepted():
    outcomes, _ = validate_gamble([1, 2, 3], [0.1, 0.2, 0.7])
    assert len(outcomes) == 3


def test_cara_certainty_equivalent_shifts_with_wealth():
    # CARA: adding a constant to every outcome adds the same constant to the CE (no wealth effect),
    # even at wealth levels where -exp(-a*W) underflows to zero
    ce_small = certainty_equivalent([9, 11], PROBS, cara_utility, 0.4)
    ce_large = certainty_equivalent([1999, 2001], PROBS, cara_utility, 0.4)
    assert ce_large - 1990 == pytest.approx(ce_small)


@pytest.mark.parametrize("gamma", [2, 6, 10])
def test_crra_certainty_equivalent_scales_with_wealth(gamma):
    # CRRA: multiplying every outcome by a constant multiplies the CE by the same constant,
    # even at wealth levels where W^(1 - gamma) is lost to rounding
    ce_small = certainty_equivalent([0.5, 1.5], PROBS, crra_utility, gamma)
    ce_large = certainty_equivalent([5_000, 15_000], PROBS, crra_utility, gamma)
    assert ce_large / 10_000 == pytest.approx(ce_small)
