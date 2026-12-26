import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from src.utility import crra_utility, cara_utility, quad_utility
from src.gamble import (
    expected_value,
    expected_utility,
    certainty_equivalent,
    risk_premium,
    arrow_pratt_risk_premium,
)
from src.portfolio import (
    portfolio_expected_utility,
    optimal_alpha,
    mean_variance_alpha,
    alpha_vs_parameter,
)


def plot_gamble(outcomes, probabilities, utility_function, param):
    """Draws u(W) with the gamble's chord, E[x], CE and the risk premium. Returns a matplotlib figure."""
    low, high = min(outcomes), max(outcomes)
    ev = expected_value(outcomes, probabilities)
    eu = expected_utility(outcomes, probabilities, utility_function, param)
    ce = certainty_equivalent(outcomes, probabilities, utility_function, param)

    # Wealth range for the curve: a bit wider than the gamble, but always valid for the utility function
    spread = max(high - low, 0.2)
    w_min = max(low - 0.4 * spread, 0.01)
    w_max = high + 0.4 * spread
    if utility_function is quad_utility:
        w_max = min(w_max, 0.999 / (2 * param))  # stay below the bliss point
    w = np.linspace(w_min, w_max, 300)
    u = utility_function(w, param)
    u_low, u_high = utility_function(np.array([low, high]), param)
    u_ev = float(utility_function(ev, param))

    # Zoom the y-axis on the gamble, so a steep curve at low wealth doesn't squash the picture
    u_range = max(u_high - u_low, 1e-6)
    y_min, y_max = u_low - 0.35 * u_range, u_high + 0.2 * u_range

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_ylim(y_min, y_max)
    ax.plot(w, u, linewidth=2, label="Utility u(W)")
    ax.plot([low, high], [u_low, u_high], color="grey", linestyle="--", label="Chord between outcomes")
    ax.scatter([low, high], [u_low, u_high], color="black", zorder=3)
    ax.scatter([ev], [u_ev], color="tab:green", zorder=3, label="u(E[x]), utility of the sure amount")
    ax.scatter([ev], [eu], color="tab:red", zorder=3, label="E[u(x)], utility of the gamble")
    ax.scatter([ce], [eu], color="tab:purple", zorder=3, label="Certainty equivalent")
    ax.hlines(eu, ce, ev, color="tab:purple", linestyle=":")
    ax.vlines([ce, ev], y_min, eu, color="lightgrey", linestyle=":")

    # Double arrow marking the risk premium E[x] - CE, below the chord
    y_arrow = u_low - 0.15 * u_range
    ax.annotate("", xy=(ce, y_arrow), xytext=(ev, y_arrow), arrowprops=dict(arrowstyle="<->", color="tab:purple"))
    ax.text((ce + ev) / 2, y_arrow, "Risk premium", ha="center", va="top", color="tab:purple")

    ax.set_xlabel("Wealth W")
    ax.set_ylabel("Utility u(W)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig

def plot_expected_utility_vs_alpha(wealth, returns, probabilities, risk_free, utility_function, param,
                                   bounds, best_alpha):
    """Draws E[u(W1)] against the risky share alpha and marks the optimum. Returns a matplotlib figure."""
    alphas = np.linspace(bounds[0], bounds[1], 200)
    values = []
    for a in alphas:
        try:
            values.append(portfolio_expected_utility(a, wealth, returns, probabilities,
                                                     risk_free, utility_function, param))
        except ValueError:
            values.append(np.nan)  # infeasible alpha (e.g. wealth <= 0): leave a gap in the line
    values = np.array(values)
    best_value = portfolio_expected_utility(best_alpha, wealth, returns, probabilities,
                                            risk_free, utility_function, param)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(alphas, values, linewidth=2)
    ax.scatter([best_alpha], [best_value], color="tab:red", zorder=3, label=f"Optimum α* = {best_alpha:.3f}")
    ax.axvline(best_alpha, color="tab:red", linestyle=":", linewidth=1)
    # Zoom on the feasible part near the top, so the curvature is visible
    finite = values[np.isfinite(values)]
    spread = max(finite.max() - np.percentile(finite, 10), 1e-9)
    ax.set_ylim(finite.max() - 1.1 * spread, finite.max() + 0.1 * spread)
    ax.set_xlabel("Share in risky asset α")
    ax.set_ylabel("Expected utility E[u(W₁)]")
    ax.legend(loc="lower center", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_alpha_vs_parameter(params, numerical, approx, current_param, current_alpha, param_label):
    """Draws the numerical and mean-variance alpha* against the utility parameter. Returns a matplotlib figure."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(params, numerical, linewidth=2, label="Numerical α*")
    ax.plot(params, approx, linestyle="--", linewidth=2, label="Mean-variance approximation")
    ax.scatter([current_param], [current_alpha], color="tab:red", zorder=3, label="Your investor")
    upper = max(np.nanmax(numerical), 1.0)
    ax.set_ylim(min(0, np.nanmin(numerical)) - 0.05, upper * 1.3)
    ax.set_xlabel(param_label)
    ax.set_ylabel("Optimal share α*")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


st.set_page_config(page_title="Utility and Portfolio Choice", layout="wide")

st.title("Utility and Portfolio Choice")
st.write(
    "Pick a utility function and a risk-aversion level in the sidebar. "
    "The tabs show how that investor values risk and how much they invest in a risky asset."
)

# --- Sidebar: the investor ---------------------------------------------------
st.sidebar.header("Investor")

utility_name = st.sidebar.selectbox("Utility function", ["CRRA", "CARA", "Quadratic"])

# Map the name the user picks to the function in src/utility.py
UTILITY_FUNCTIONS = {
    "CRRA": crra_utility,
    "CARA": cara_utility,
    "Quadratic": quad_utility,
}
utility_function = UTILITY_FUNCTIONS[utility_name]

# Each utility type has its own parameter, with its own label and sensible range (min, max, default, step)
PARAMETERS = {
    "CRRA": ("Relative risk aversion γ", 0.1, 10.0, 2.0, 0.1),
    "CARA": ("Absolute risk aversion a", 0.1, 10.0, 2.0, 0.1),
    "Quadratic": ("Quadratic parameter b", 0.01, 0.2, 0.05, 0.01),
}
param_label, param_min, param_max, param_default, param_step = PARAMETERS[utility_name]
param = st.sidebar.slider(param_label, param_min, param_max, param_default, step=param_step)

wealth = st.sidebar.number_input("Initial wealth W₀", min_value=0.1, value=1.0, step=0.1)

# --- Main area: one tab per part of the app -----------------------------------
tab_gamble, tab_portfolio, tab_compare = st.tabs(
    ["Utility and gamble", "Portfolio choice", "Compare risk aversion"]
)

with tab_gamble:
    st.subheader("Utility and gamble")
    st.write(
        "The investor faces a gamble: win or lose **h** around their wealth W₀. "
        "How much is that gamble worth to them as a sure amount?"
    )

    col_h, col_p = st.columns(2)
    with col_h:
        h = st.slider("Gamble size h", 0.0, round(0.95 * wealth, 2), round(0.5 * wealth, 2), step=0.01)
    with col_p:
        p = st.slider("Probability of winning p", 0.0, 1.0, 0.5, step=0.01)

    outcomes = [wealth - h, wealth + h]
    probabilities = [1 - p, p]

    try:
        ev = expected_value(outcomes, probabilities)
        ce = certainty_equivalent(outcomes, probabilities, utility_function, param)
        rp = risk_premium(outcomes, probabilities, utility_function, param)
        rp_ap = arrow_pratt_risk_premium(outcomes, probabilities, utility_function, param)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Expected value E[x]", f"{ev:.4f}")
        m2.metric("Certainty equivalent", f"{ce:.4f}")
        m3.metric("Risk premium (exact)", f"{rp:.4f}")
        m4.metric("Arrow-Pratt approx.", f"{rp_ap:.4f}")

        st.pyplot(plot_gamble(outcomes, probabilities, utility_function, param))
        st.caption(
            "Because u is concave, the chord lies below the curve: the gamble's expected utility (red) "
            "is lower than the utility of its expected value (green). The certainty equivalent is the "
            "sure wealth with the same utility as the gamble, and the risk premium is the gap to E[x]."
        )
    except ValueError as e:
        st.error(f"These inputs aren't valid for {utility_name} utility: {e}")

with tab_portfolio:
    st.subheader("Portfolio choice")
    st.write(
        "The investor splits wealth W₀ between a risk-free asset and a risky asset, "
        "putting a share **α** in the risky one. Which α maximises expected utility?"
    )

    col_mu, col_sigma, col_rf = st.columns(3)
    with col_mu:
        mu = st.number_input("Expected return of risky asset (%)", value=5.0, step=0.5) / 100
    with col_sigma:
        sigma = st.number_input("Volatility of risky asset (%)", min_value=1.0, value=20.0, step=1.0) / 100
    with col_rf:
        rf = st.number_input("Risk-free rate (%)", value=2.0, step=0.5) / 100

    allow_leverage = st.checkbox("Allow short selling and leverage (α between −2 and 3)")
    bounds = (-2.0, 3.0) if allow_leverage else (0.0, 1.0)

    # Two equally likely states with the chosen mean and volatility: R = 1 + μ ± σ (gross returns)
    returns = [1 + mu + sigma, 1 + mu - sigma]
    probabilities = [0.5, 0.5]
    risk_free = 1 + rf
    st.caption(
        f"Model: the risky asset returns {returns[0] - 1:+.1%} or {returns[1] - 1:+.1%} with equal probability. "
        "That matches the expected return and volatility you chose."
    )

    try:
        best_alpha = optimal_alpha(wealth, returns, probabilities, risk_free, utility_function, param, bounds)
        mv_alpha = mean_variance_alpha(wealth, returns, probabilities, risk_free, utility_function, param)

        m1, m2, m3 = st.columns(3)
        m1.metric("Optimal share α*", f"{best_alpha:.3f}")
        m2.metric("Mean-variance approx.", f"{mv_alpha:.3f}")
        m3.metric("Amount in risky asset α*·W₀", f"{best_alpha * wealth:.3f}")

        plot_left, plot_right = st.columns(2)
        with plot_left:
            st.markdown("**Expected utility for each α**")
            st.pyplot(plot_expected_utility_vs_alpha(wealth, returns, probabilities, risk_free,
                                                     utility_function, param, bounds, best_alpha))
        with plot_right:
            st.markdown(f"**Optimal α* across {param_label.lower()}**")
            params = np.linspace(param_min, param_max, 30)
            numerical, approx = alpha_vs_parameter(params, wealth, returns, probabilities, risk_free,
                                                   utility_function, bounds)
            st.pyplot(plot_alpha_vs_parameter(params, numerical, approx, param, best_alpha, param_label))

        st.caption(
            "The mean-variance rule α* ≈ (E[R] − Rf) / (RRA · σ²) uses only the mean and variance. "
            "It is close to the numerical optimum when positions are small, and it ignores the bounds on α. "
            "Try CARA and change W₀: the share α* falls, but the amount α*·W₀ stays the same."
        )
    except ValueError as e:
        st.error(f"These inputs aren't valid for {utility_name} utility: {e}")

with tab_compare:
    st.subheader("Compare risk aversion")
    st.info("Task 23: ARA and RRA against wealth for CRRA vs CARA.")