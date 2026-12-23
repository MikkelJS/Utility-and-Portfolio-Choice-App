import pytest
from src.gamble import expected_value, validate_gamble


def test_expected_value_fifty_fifty():
    assert expected_value([1, 3], [0.5, 0.5]) == pytest.approx(2.0)


def test_probabilities_must_sum_to_one():
    with pytest.raises(ValueError):
        validate_gamble([1, 3], [0.5, 0.6])