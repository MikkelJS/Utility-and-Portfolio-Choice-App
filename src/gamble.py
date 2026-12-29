import numpy as np

from src.utility import absolute_risk_aversion, cara_utility, crra_utility, quad_utility


def validate_gamble(outcomes, probabilities):
    """Validates the inputs for a gamble.
    Parameters:
        outcomes (list or np.ndarray): The possible wealth outcomes of the gamble.
        probabilities (list or np.ndarray): The probability of each outcome (must sum to 1).
    Returns:
        tuple: A tuple containing the validated outcomes and probabilities as np.ndarrays.
    Raises:
        ValueError: If the gamble is invalid (e.g., empty, mismatched lengths, negative probabilities, or probabilities not summing to 1).
    """
    outcomes = np.asarray(outcomes, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(outcomes) == 0:
        raise ValueError("Gamble must have at least one outcome")
    if len(outcomes) != len(probabilities):
        raise ValueError("Outcomes and probabilities must have same number of elements")
    if np.any(probabilities < 0):
        raise ValueError("Probabilities must be non-negative")
    if not np.isclose(np.sum(probabilities), 1):
        raise ValueError("Probabilities must sum to 1")
    return outcomes, probabilities


def expected_value(outcomes, probabilities):
    """Calculates the expected value E[x] of a gamble.
    Parameters:
        outcomes (list or np.ndarray): The possible wealth outcomes of the gamble.
        probabilities (list or np.ndarray): The probability of each outcome (must sum to 1).
    Returns:
        float: The expected value of the gamble.
    Raises:
        ValueError: If the gamble is invalid.
    """
    outcomes, probabilities = validate_gamble(outcomes, probabilities)
    return np.sum(outcomes * probabilities)


def expected_utility(outcomes, probabilities, utility_function, param):
    """Calculates the expected utility E[u(x)] of a gamble.
    Parameters:
        outcomes (list or np.ndarray): The possible wealth outcomes of the gamble.
        probabilities (list or np.ndarray): The probability of each outcome (must sum to 1).
        utility_function (callable): The utility function to use (crra_utility, cara_utility, or quad_utility).
        param (float): The utility parameter (gamma for CRRA, a for CARA, b for quadratic).
    Returns:
        float: The expected utility of the gamble.
    Raises:
        ValueError: If the gamble or an outcome is invalid for the utility function.
    """
    outcomes, probabilities = validate_gamble(outcomes, probabilities)
    utilities = utility_function(outcomes, param)  # u(x_i) for every outcome
    return np.sum(probabilities * utilities)


# Certainty Equivalent and Risk premium
def inverse_utility(utility, utility_function, param):
    """Calculates the inverse of a utility function, returning the wealth level corresponding to a given utility value.
    Parameters:
        utility (float or np.ndarray): The utility value(s) for which to find the corresponding wealth level(s).
        utility_function (callable): The utility function to use (crra_utility, cara_utility, or quad_utility).
        param (float): The utility parameter (gamma for CRRA, a for CARA, b for quadratic).
    Returns:
        float or np.ndarray: The wealth level(s) corresponding to the given utility value(s).
    Raises:
        ValueError: If the utility value is invalid for the utility function.
    """
    utility = np.asarray(utility, dtype=float)
    if utility_function is crra_utility:
        if np.isclose(param, 1):
            return np.exp(utility)  # inverse of ln(W)
        return (utility * (1 - param) + 1) ** (
            1 / (1 - param)
        )  # inverse of (W^(1-g) - 1)/(1-g)
    elif utility_function is cara_utility:
        return -np.log(-utility) / param  # inverse of -exp(-aW)
    elif utility_function is quad_utility:
        return (1 - np.sqrt(1 - 4 * param * utility)) / (
            2 * param
        )  # root of bW^2 - W + u = 0 below the bliss point
    else:
        raise ValueError("No recognized utility function")


def certainty_equivalent(outcomes, probabilities, utility_function, param):
    """Calculates the certainty equivalent CE of a gamble, defined by u(CE) = E[u(x)].
    Parameters:
        outcomes (list or np.ndarray): The possible wealth outcomes of the gamble.
        probabilities (list or np.ndarray): The probability of each outcome (must sum to 1).
        utility_function (callable): The utility function to use (crra_utility, cara_utility or quad_utility).
        param (float): The utility parameter (gamma for CRRA, a for CARA, b for quadratic).
    Returns:
        float: The certainty equivalent of the gamble.
    Raises:
        ValueError: If the gamble or an outcome is invalid for the utility function.
    """
    if utility_function is cara_utility:
        # -exp(-a*W) underflows to 0 for large a*W (above ~700), which would make the CE infinite.
        # CARA is translation invariant, so we shift all outcomes by the smallest one first:
        # CE = x_min - ln(E[exp(-a * (x - x_min))]) / a   (mathematically identical, numerically safe)
        outcomes, probabilities = validate_gamble(outcomes, probabilities)
        utility_function(outcomes, param)  # run the usual input checks
        shift = outcomes.min()
        return float(
            shift
            - np.log(np.sum(probabilities * np.exp(-param * (outcomes - shift))))
            / param
        )

    if utility_function is crra_utility:
        # W^(1-gamma) vanishes next to the -1 in the utility function when W is large and gamma > 1.
        # CRRA is scale invariant, so we measure outcomes relative to E[x] and scale the CE back:
        # CE(x) = E[x] * CE(x / E[x])   (mathematically identical, numerically safe)
        outcomes, probabilities = validate_gamble(outcomes, probabilities)
        utility_function(outcomes, param)  # run the usual input checks
        scale = expected_value(outcomes, probabilities)
        eu = expected_utility(outcomes / scale, probabilities, utility_function, param)
        return float(scale * inverse_utility(eu, utility_function, param))

    eu = expected_utility(outcomes, probabilities, utility_function, param)
    return float(inverse_utility(eu, utility_function, param))


def variance(outcomes, probabilities):
    """Calculates the variance Var(x) = E[(x - E[x])^2] of a gamble.
    Parameters:
        outcomes (list or np.ndarray): The possible wealth outcomes of the gamble.
        probabilities (list or np.ndarray): The probability of each outcome (must sum to 1).
    Returns:
        float: The variance of the gamble.
    Raises:
        ValueError: If the gamble is invalid.
    """
    outcomes, probabilities = validate_gamble(outcomes, probabilities)
    mean = np.sum(probabilities * outcomes)
    return np.sum(probabilities * (outcomes - mean) ** 2)


def risk_premium(outcomes, probabilities, utility_function, param):
    """Calculates the exact risk premium E[x] - CE of a gamble.
    Parameters:
        outcomes (list or np.ndarray): The possible wealth outcomes of the gamble.
        probabilities (list or np.ndarray): The probability of each outcome (must sum to 1).
        utility_function (callable): The utility function to use (crra_utility, cara_utility or quad_utility).
        param (float): The utility parameter (gamma for CRRA, a for CARA, b for quadratic).
    Returns:
        float: The amount the investor would give up to avoid the risk.
    Raises:
        ValueError: If the gamble or an outcome is invalid for the utility function.
    """
    ev = expected_value(outcomes, probabilities)
    ce = certainty_equivalent(outcomes, probabilities, utility_function, param)
    return ev - ce


def arrow_pratt_risk_premium(outcomes, probabilities, utility_function, param):
    """Approximates the risk premium with Arrow-Pratt: RP ≈ 0.5 * ARA(E[x]) * Var(x).
    Parameters:
        outcomes (list or np.ndarray): The possible wealth outcomes of the gamble.
        probabilities (list or np.ndarray): The probability of each outcome (must sum to 1).
        utility_function (callable): The utility function to use (crra_utility, cara_utility or quad_utility).
        param (float): The utility parameter (gamma for CRRA, a for CARA, b for quadratic).
    Returns:
        float: The approximate risk premium.
    Raises:
        ValueError: If the gamble is invalid, or E[x] is invalid for the utility function.
    """
    ev = expected_value(outcomes, probabilities)
    var = variance(outcomes, probabilities)
    ara = absolute_risk_aversion(ev, utility_function, param)
    return float(0.5 * ara * var)
