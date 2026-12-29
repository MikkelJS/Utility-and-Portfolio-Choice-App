import numpy as np
import pytest

from src.utility import (
    absolute_risk_aversion,
    cara_utility,
    crra_utility,
    quad_utility,
    relative_risk_aversion,
)

wealth = [0.5, 1, 2, 5]


# --- Utility values ---------------------------------------------------------


def test_crra_value_gamma_2():
    # (2^(1-2) - 1) / (1-2) = 0.5
    assert crra_utility(2, 2) == pytest.approx(0.5)


def test_crra_gamma_1_is_log():
    assert crra_utility(wealth, 1) == pytest.approx(np.log(wealth))


def test_crra_gamma_near_1_approaches_log():
    assert crra_utility(wealth, 0.9999) == pytest.approx(
        crra_utility(wealth, 1), abs=1e-3
    )


def test_cara_value():
    assert cara_utility(1, 2) == pytest.approx(-np.exp(-2))


def test_quad_value():
    assert quad_utility(1, 0.1) == pytest.approx(0.9)


def test_utility_is_increasing_in_wealth():
    for u, param in [(crra_utility, 2), (cara_utility, 2), (quad_utility, 0.05)]:
        values = u(wealth, param)
        assert np.all(np.diff(values) > 0)


def test_crra_rejects_non_positive_risk_aversion():
    with pytest.raises(ValueError):
        crra_utility(1, -1)


def test_quad_rejects_non_positive_b():
    with pytest.raises(ValueError):
        quad_utility(1, -0.1)


# --- Risk aversion ----------------------------------------------------------


def test_crra_rra_constant_across_wealth():
    assert relative_risk_aversion(wealth, crra_utility, 2) == pytest.approx(
        [2, 2, 2, 2]
    )


def test_crra_ara_falls_with_wealth():
    ara = absolute_risk_aversion(wealth, crra_utility, 2)
    assert np.all(np.diff(ara) < 0)


def test_cara_ara_constant_across_wealth():
    assert absolute_risk_aversion(wealth, cara_utility, 2) == pytest.approx(
        [2, 2, 2, 2]
    )


def test_quad_ara_rises_with_wealth():
    ara = absolute_risk_aversion(wealth, quad_utility, 0.05)
    assert np.all(np.diff(ara) > 0)


# --- Errors -----------------------------------------------------------------


def test_crra_rejects_non_positive_wealth():
    with pytest.raises(ValueError):
        crra_utility([1, -1], 2)


def test_cara_rejects_non_positive_risk_aversion():
    with pytest.raises(ValueError):
        cara_utility(1, 0)


def test_quad_rejects_wealth_at_or_above_bliss_point():
    # bliss point = 1 / (2 * 0.2) = 2.5
    with pytest.raises(ValueError):
        quad_utility(2.5, 0.2)
    with pytest.raises(ValueError):
        quad_utility(3, 0.2)


def test_risk_aversion_rejects_invalid_input():
    with pytest.raises(ValueError):
        absolute_risk_aversion(3, quad_utility, 0.2)
