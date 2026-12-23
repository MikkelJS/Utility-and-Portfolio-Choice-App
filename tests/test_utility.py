import pytest
from src.utility import crra_utility, cara_utility, quad_utility, absolute_risk_aversion, relative_risk_aversion


def test_CRRA_with_risk_aversion_2():
    assert relative_risk_aversion(1, crra_utility, 2) == 2


