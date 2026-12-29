import numpy as np
from scipy.optimize import minimize_scalar

from src.gamble import expected_utility, expected_value, validate_gamble, variance
from src.utility import cara_utility, crra_utility, relative_risk_aversion


def portfolio_wealth(alpha, wealth, returns, risk_free):
    """Calculates end-of-period wealth W1 = W0 * [Rf + alpha * (R - Rf)] in each state.
    Parameters:
        alpha (float): Share of wealth invested in the risky asset.
        wealth (float): Initial wealth W0 (must be positive).
        returns (list or np.ndarray): Gross return of the risky asset in each state, e.g. 1.25 for +25%.
        risk_free (float): Gross risk-free return, e.g. 1.02 for 2%.
    Returns:
        np.ndarray: End-of-period wealth in each state.
    Raises:
        ValueError: If initial wealth is not positive.
    """
    if wealth <= 0:
        raise ValueError("Initial wealth must be positive.")
    returns = np.asarray(returns, dtype=float)
    return wealth * (risk_free + alpha * (returns - risk_free))


def portfolio_expected_utility(
    alpha, wealth, returns, probabilities, risk_free, utility_function, param
):
    """Calculates the expected utility E[u(W1)] of investing a share alpha in the risky asset.
    For CARA, the result is rescaled by the positive constant exp(a * W0 * Rf) to avoid numerical underflow
    when a * W0 is large. For CRRA, wealth is measured relative to W0, because W1^(1 - gamma) is lost to
    rounding when W0 is large. Neither changes which alpha is best.
    Parameters:
        alpha (float): Share of wealth invested in the risky asset.
        wealth (float): Initial wealth W0 (must be positive).
        returns (list or np.ndarray): Gross return of the risky asset in each state.
        probabilities (list or np.ndarray): Probability of each state (must sum to 1).
        risk_free (float): Gross risk-free return.
        utility_function (callable): The utility function to use (crra_utility, cara_utility or quad_utility).
        param (float): The utility parameter (gamma for CRRA, a for CARA, b for quadratic).
    Returns:
        float: Expected utility of end-of-period wealth (normalised for CARA and CRRA, see above).
    Raises:
        ValueError: If the inputs are invalid, or if end-of-period wealth is invalid for the utility function.
    """
    outcomes = portfolio_wealth(alpha, wealth, returns, risk_free)
    if utility_function is cara_utility:
        outcomes, probabilities = validate_gamble(outcomes, probabilities)
        cara_utility(outcomes, param)  # run the usual input checks
        # -exp(-a*W1) = exp(-a*W0*Rf) * (-exp(-a*(W1 - W0*Rf))): drop the constant first factor
        return np.sum(probabilities * -np.exp(-param * (outcomes - wealth * risk_free)))
    if utility_function is crra_utility:
        outcomes = outcomes / wealth  # W1 / W0: a positive affine change of utility
    return expected_utility(outcomes, probabilities, utility_function, param)


def optimal_alpha(
    wealth, returns, probabilities, risk_free, utility_function, param, bounds=(0, 1)
):
    """Finds the share alpha in the risky asset that maximises expected utility.
    Parameters:
        wealth (float): Initial wealth W0 (must be positive).
        returns (list or np.ndarray): Gross return of the risky asset in each state.
        probabilities (list or np.ndarray): Probability of each state (must sum to 1).
        risk_free (float): Gross risk-free return.
        utility_function (callable): The utility function to use (crra_utility, cara_utility or quad_utility).
        param (float): The utility parameter (gamma for CRRA, a for CARA, b for quadratic).
        bounds (tuple): Lowest and highest allowed alpha. (0, 1) means no short selling and no leverage.
    Returns:
        float: The optimal share alpha*.
    Raises:
        ValueError: If the gamble is invalid, or no alpha within the bounds is feasible.
    """
    validate_gamble(returns, probabilities)

    def negative_expected_utility(alpha):
        # scipy can only minimise, so we minimise minus expected utility
        try:
            return -portfolio_expected_utility(
                alpha,
                wealth,
                returns,
                probabilities,
                risk_free,
                utility_function,
                param,
            )
        except ValueError:
            # this alpha gives wealth the utility function rejects (e.g. W1 <= 0): rule it out
            return np.inf

    # Step 1: coarse grid search, which also skips alphas that make wealth infeasible
    grid = np.linspace(bounds[0], bounds[1], 201)
    values = np.array([negative_expected_utility(a) for a in grid])
    if np.all(np.isinf(values)):
        raise ValueError("No feasible alpha within the bounds.")
    best = int(np.argmin(values))

    # Step 2: refine between the grid points on either side of the best one
    low = grid[max(best - 1, 0)]
    high = grid[min(best + 1, len(grid) - 1)]
    # xatol: how precisely to pin down alpha. Relative to the bracket, so tiny optimal shares
    # (e.g. a CARA investor with large wealth) are found just as accurately as large ones.
    result = minimize_scalar(
        negative_expected_utility,
        bounds=(low, high),
        method="bounded",
        options={"xatol": (high - low) * 1e-6},
    )
    if not np.isfinite(result.fun) or result.fun > values[best]:
        return float(grid[best])  # refinement failed: fall back to the best grid point
    return float(result.x)


def mean_variance_alpha(
    wealth, returns, probabilities, risk_free, utility_function, param
):
    """Approximates the optimal share with the mean-variance rule alpha* = (E[R] - Rf) / (RRA(W0) * Var(R)).
    For CRRA, RRA = gamma, so this is the familiar (E[R] - Rf) / (gamma * sigma^2).
    Parameters:
        wealth (float): Initial wealth W0 (must be positive).
        returns (list or np.ndarray): Gross return of the risky asset in each state.
        probabilities (list or np.ndarray): Probability of each state (must sum to 1).
        risk_free (float): Gross risk-free return.
        utility_function (callable): The utility function to use (crra_utility, cara_utility or quad_utility).
        param (float): The utility parameter (gamma for CRRA, a for CARA, b for quadratic).
    Returns:
        float: The approximate optimal share alpha* (no bounds applied).
    Raises:
        ValueError: If the inputs are invalid for the utility function.
    """
    excess_return = expected_value(returns, probabilities) - risk_free
    var = variance(returns, probabilities)
    rra = relative_risk_aversion(wealth, utility_function, param)
    return float(excess_return / (rra * var))


def alpha_vs_parameter(
    params, wealth, returns, probabilities, risk_free, utility_function, bounds=(0, 1)
):
    """Computes the numerical and the mean-variance alpha* for a range of utility parameters (for plotting).
    Parameters:
        params (list or np.ndarray): Utility parameters to loop over, e.g. gamma from 0.5 to 10.
        wealth, returns, probabilities, risk_free, utility_function, bounds: As in optimal_alpha.
    Returns:
        tuple of np.ndarray: (numerical alpha*, mean-variance alpha*), one value per parameter.
    """
    numerical = [
        optimal_alpha(
            wealth, returns, probabilities, risk_free, utility_function, p, bounds
        )
        for p in params
    ]
    approx = [
        mean_variance_alpha(
            wealth, returns, probabilities, risk_free, utility_function, p
        )
        for p in params
    ]
    return np.array(numerical), np.array(approx)
