import numpy as np

# CRRA utility function
def crra_utility(wealth, risk_aversion):
    """Calculates the CRRA utility for given wealth and risk aversion.
    Parameters:
        wealth (float or np.ndarray): The initial wealth level (must be positive).
        risk_aversion (float): The risk aversion parameter.
    Returns:
        float or np.ndarray: The calculated CRRA utility value.
    Raises:
        ValueError: If wealth is non-positive 
    """
    wealth = np.asarray(wealth, dtype=float)
    if np.any(wealth <= 0):
        raise ValueError("Wealth must be positive for CRRA utility.")
    if risk_aversion == 1:
        return np.log(wealth)
    else:
        return (wealth ** (1 - risk_aversion) - 1) / (1 - risk_aversion)
    
# CARA utility function
def cara_utility(wealth, risk_aversion):
    """Calculates the CARA utility for given wealth and risk aversion.
    Parameters:
        wealth (float or np.ndarray): The initial wealth level (must be positive).
        risk_aversion (float): The risk aversion parameter.
    Returns:
        float or np.ndarray: The calculated CARA utility value.
    Raises:
        ValueError: If wealth is non-positive or risk aversion is non-positive
    """
    wealth = np.asarray(wealth, dtype=float)
    if np.any(wealth <= 0):
        raise ValueError("Wealth must be positive for this app.")
    if risk_aversion <= 0:
        raise ValueError("Risk aversion must be positive for CARA utility.")
    else:
        return -np.exp(- risk_aversion * wealth)

# Quadratic utility function
def quad_utility(wealth, b):
    """ Calculates the Quadratic utility for given wealth and parameter b.
    Parameters:
        wealth (float or np.ndarray): The initial wealth level.
        b (float or np.ndarray): The parameter for the quadratic utility function.
    Returns:
        float or np.ndarray: The calculated Quadratic utility value.
    Raises:
        ValueError: If wealth is greater than 1/(2*b) or if wealth is non-positive
    """
    wealth = np.asarray(wealth, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.any(wealth > (1 / (2 * b))):
        raise ValueError("Wealth must be less than or equal to 1/(2*b) for Quadratic utility.")
    if np.any(wealth <= 0):
        raise ValueError("Wealth must be positive for Quadratic utility.")
    else:
        return wealth - b * (wealth ** 2)

if __name__ == "__main__":
    # Example usage
    wealth = np.array([1, 2, 3])
    risk_aversion = 2
    b = 0.02

    print("CRRA Utility:", crra_utility(wealth, risk_aversion))
    print("CARA Utility:", cara_utility(wealth, risk_aversion))
    print("Quadratic Utility:", quad_utility(wealth, b))

