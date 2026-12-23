import numpy as np

def validate_gamble(outcomes, probabilities):
    outcomes = np.asarray(outcomes, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(outcomes) == 0: 
        raise ValueError("Gamble must have at least one outcome")
    if len(outcomes) != len(probabilities):
        raise ValueError("Outcomes and probabilities must have same number of elements")
    if np.any(probabilities < 0):
        raise ValueError("Probabilities must be non-negative")
    if  not np.isclose(np.sum(probabilities), 1):
        raise ValueError("Probabilities must sum to 1")
    return outcomes, probabilities


def expected_value(outcomes, probabilities):
    outcomes, probabilities = validate_gamble(outcomes, probabilities)
    return np.sum(outcomes * probabilities)


def expected_utility(outcomes, probabilities, utility_function, param):
    outcomes, probabilities = validate_gamble(outcomes, probabilities)
    utilities = utility_function(outcomes, param)  # u(x_i) for every outcome
    return np.sum(probabilities * utilities)