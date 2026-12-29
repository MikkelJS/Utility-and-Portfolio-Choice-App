import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.gamble import (
    arrow_pratt_risk_premium,
    certainty_equivalent,
    expected_value,
    risk_premium,
)
from src.portfolio import (
    alpha_vs_parameter,
    mean_variance_alpha,
    optimal_alpha,
    portfolio_expected_utility,
)
from src.utility import (
    absolute_risk_aversion,
    cara_utility,
    crra_utility,
    quad_utility,
    relative_risk_aversion,
)

# Map the name the user picks to the function in src/utility.py
UTILITY_FUNCTIONS = {
    "CRRA": crra_utility,
    "CARA": cara_utility,
    "Quadratic": quad_utility,
}

# Formulas shown in the "Show the maths" sections: (utility, ARA, RRA, valid range) per utility type
FORMULAS = {
    "CRRA": (
        r"u(W) = \frac{W^{1-\gamma} - 1}{1-\gamma} \quad (\ln W \text{ if } \gamma = 1)",
        r"A(W) = -\frac{u''(W)}{u'(W)} = \frac{\gamma}{W}",
        r"R(W) = W \cdot A(W) = \gamma",
        r"W > 0",
    ),
    "CARA": (
        r"u(W) = -e^{-aW}",
        r"A(W) = -\frac{u''(W)}{u'(W)} = a",
        r"R(W) = W \cdot A(W) = aW",
        r"a > 0",
    ),
    "Quadratic": (
        r"u(W) = W - bW^2",
        r"A(W) = -\frac{u''(W)}{u'(W)} = \frac{2b}{1 - 2bW}",
        r"R(W) = W \cdot A(W) = \frac{2bW}{1 - 2bW}",
        r"0 < W < \frac{1}{2b} \text{ (below the bliss point)}",
    ),
}


# --- Cached calculations -------------------------------------------------------
# Streamlit reruns the whole script on every slider move. These heavier optimisations are cached,
# so they only rerun when their own inputs change (e.g. moving the gamble slider in Tab 1 doesn't redo them).


@st.cache_data(show_spinner=False)
def cached_alpha_vs_parameter(
    utility_name, params, wealth, returns, probabilities, risk_free, bounds
):
    return alpha_vs_parameter(
        np.array(params),
        wealth,
        list(returns),
        list(probabilities),
        risk_free,
        UTILITY_FUNCTIONS[utility_name],
        bounds,
    )


@st.cache_data(show_spinner=False)
def cached_optimal_amounts(
    utility_name, param, wealth_levels, returns, probabilities, risk_free, bounds
):
    u = UTILITY_FUNCTIONS[utility_name]
    return [
        optimal_alpha(
            w, list(returns), list(probabilities), risk_free, u, param, bounds
        )
        * w
        for w in wealth_levels
    ]


def plot_gamble(outcomes, probabilities, utility_function, param):
    """Draws u(W) with the gamble's chord, E[x], CE and the risk premium. Returns a matplotlib figure.

    Utility is rescaled so that u(low outcome) = 0 and u(high outcome) = 1. A positive affine
    transformation a + b*u describes exactly the same preferences, so the picture keeps its meaning,
    and it stays readable when raw utility values are tiny (e.g. CARA at high wealth).
    """
    outcomes = np.asarray(outcomes, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    low, high = outcomes.min(), outcomes.max()
    ev = expected_value(outcomes, probabilities)
    ce = certainty_equivalent(outcomes, probabilities, utility_function, param)

    def raw_utility(w):
        if utility_function is cara_utility:
            return -np.exp(
                -param * (np.asarray(w, dtype=float) - low)
            )  # shifted: avoids underflow
        return utility_function(w, param)

    u_low, u_high = float(raw_utility(low)), float(raw_utility(high))
    scale = u_high - u_low if u_high > u_low else 1.0

    def u_scaled(w):
        return (raw_utility(w) - u_low) / scale

    # Wealth range for the curve: a bit wider than the gamble, but always valid for the utility function
    spread = max(high - low, 0.2 * max(abs(ev), 1e-9))
    w_min = max(low - 0.4 * spread, 0.01 * max(low, 1e-9))
    w_max = high + 0.4 * spread
    if utility_function is quad_utility:
        w_max = min(w_max, 0.999 / (2 * param))  # stay below the bliss point
    w = np.linspace(w_min, w_max, 300)
    u = u_scaled(w)
    eu = float(np.sum(probabilities * u_scaled(outcomes)))
    u_ev = float(u_scaled(ev))

    y_min, y_max = -0.35, 1.2

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_ylim(y_min, y_max)
    ax.plot(w, u, linewidth=2, label="Utility u(W)")
    ax.plot(
        [low, high],
        [0, 1],
        color="grey",
        linestyle="--",
        label="Chord between outcomes",
    )
    ax.scatter([low, high], [0, 1], color="black", zorder=3)
    ax.scatter(
        [ev],
        [u_ev],
        color="tab:green",
        zorder=3,
        label="u(E[x]), utility of the sure amount",
    )
    ax.scatter(
        [ev], [eu], color="tab:red", zorder=3, label="E[u(x)], utility of the gamble"
    )
    ax.scatter([ce], [eu], color="tab:purple", zorder=3, label="Certainty equivalent")
    ax.hlines(eu, ce, ev, color="tab:purple", linestyle=":")
    ax.vlines([ce, ev], y_min, eu, color="lightgrey", linestyle=":")

    # Double arrow marking the risk premium E[x] - CE, below the chord
    y_arrow = -0.15
    ax.annotate(
        "",
        xy=(ce, y_arrow),
        xytext=(ev, y_arrow),
        arrowprops={"arrowstyle": "<->", "color": "tab:purple"},
    )
    ax.text(
        (ce + ev) / 2,
        y_arrow - 0.03,
        "Risk premium",
        ha="center",
        va="top",
        color="tab:purple",
    )

    ax.set_xlabel("Wealth W")
    ax.set_ylabel("Utility (rescaled: low outcome = 0, high outcome = 1)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_expected_utility_vs_alpha(
    wealth,
    returns,
    probabilities,
    risk_free,
    utility_function,
    param,
    bounds,
    best_alpha,
):
    """Draws E[u(W1)] against the risky share alpha and marks the optimum. Returns a matplotlib figure."""
    alphas = np.linspace(bounds[0], bounds[1], 200)
    values = []
    for a in alphas:
        try:
            values.append(
                portfolio_expected_utility(
                    a,
                    wealth,
                    returns,
                    probabilities,
                    risk_free,
                    utility_function,
                    param,
                )
            )
        except ValueError:
            values.append(
                np.nan
            )  # infeasible alpha (e.g. wealth <= 0): leave a gap in the line
    values = np.array(values)
    best_value = portfolio_expected_utility(
        best_alpha, wealth, returns, probabilities, risk_free, utility_function, param
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(alphas, values, linewidth=2)
    ax.scatter(
        [best_alpha],
        [best_value],
        color="tab:red",
        zorder=3,
        label=f"Optimum α* = {best_alpha:.3f}",
    )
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


def plot_alpha_vs_parameter(
    params, numerical, approx, current_param, current_alpha, param_label
):
    """Draws the numerical and mean-variance alpha* against the utility parameter. Returns a matplotlib figure."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(params, numerical, linewidth=2, label="Numerical α*")
    ax.plot(
        params, approx, linestyle="--", linewidth=2, label="Mean-variance approximation"
    )
    ax.scatter(
        [current_param],
        [current_alpha],
        color="tab:red",
        zorder=3,
        label="Your investor",
    )
    upper = max(np.nanmax(numerical), 1.0)
    ax.set_ylim(min(0, np.nanmin(numerical)) - 0.05, upper * 1.3)
    ax.set_xlabel(param_label)
    ax.set_ylabel("Optimal share α*")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_curves_vs_wealth(curves, ylabel, title):
    """Draws one line per utility type against wealth. `curves` maps a label to (wealth, values)."""
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for label, (w, values) in curves.items():
        ax.plot(w, values, linewidth=2, label=label)
    ax.set_xlabel("Wealth W")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.set_ylim(bottom=0)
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

utility_function = UTILITY_FUNCTIONS[utility_name]

wealth = st.sidebar.number_input(
    "Initial wealth W₀", min_value=0.1, value=1.0, step=0.1
)
st.sidebar.caption(f"W₀ = {wealth:,.2f}")

# Each utility type has its own parameter, with its own label and sensible range (min, max, default, step).
# CARA's a and quadratic's b are measured per unit of wealth, so their ranges scale with W₀:
# a = 2 is sensible when W₀ = 1, but with W₀ = 1000 it would mean a relative risk aversion of 2000.
PARAMETERS = {
    "CRRA": ("Relative risk aversion γ", 0.1, 10.0, 2.0, 0.1),
    "CARA": (
        "Absolute risk aversion a",
        0.1 / wealth,
        10.0 / wealth,
        2.0 / wealth,
        0.1 / wealth,
    ),
    "Quadratic": (
        "Quadratic parameter b",
        0.01 / wealth,
        0.2 / wealth,
        0.05 / wealth,
        0.01 / wealth,
    ),
}
param_label, param_min, param_max, param_default, param_step = PARAMETERS[utility_name]
decimals = max(2, int(np.ceil(-np.log10(param_step))) + 1)
param = st.sidebar.slider(
    param_label,
    param_min,
    param_max,
    param_default,
    step=param_step,
    format=f"%.{decimals}f",
)

# Show what the parameter means at the investor's own wealth level
try:
    rra_at_w0 = float(relative_risk_aversion(wealth, utility_function, param))
    st.sidebar.caption(
        f"Relative risk aversion at W₀: **{rra_at_w0:.2f}** (realistic values are roughly 1–10)."
    )
except ValueError as e:
    st.sidebar.error(str(e))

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

    # Largest gamble that keeps both outcomes valid: wealth stays positive, and for quadratic
    # utility the good outcome stays below the bliss point 1/(2b)
    h_max = 0.95 * wealth
    if utility_function is quad_utility:
        h_max = min(h_max, 0.99 / (2 * param) - wealth)

    col_h, col_p = st.columns(2)
    with col_h:
        h = st.slider(
            "Gamble size h", 0.0, round(h_max, 2), round(0.5 * h_max, 2), step=0.01
        )
    with col_p:
        p = st.slider("Probability of winning p", 0.0, 1.0, 0.5, step=0.01)

    outcomes = [wealth - h, wealth + h]
    probabilities = [1 - p, p]

    try:
        ev = expected_value(outcomes, probabilities)
        ce = certainty_equivalent(outcomes, probabilities, utility_function, param)
        rp = risk_premium(outcomes, probabilities, utility_function, param)
        rp_ap = arrow_pratt_risk_premium(
            outcomes, probabilities, utility_function, param
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Expected value E[x]", f"{ev:,.2f}")
        m2.metric("Certainty equivalent", f"{ce:,.2f}")
        m3.metric("Risk premium (exact)", f"{rp:,.2f}")
        m4.metric("Arrow-Pratt approx.", f"{rp_ap:,.2f}")

        st.pyplot(plot_gamble(outcomes, probabilities, utility_function, param))
        st.caption(
            "Because u is concave, the chord lies below the curve: the gamble's expected utility (red) "
            "is lower than the utility of its expected value (green). The certainty equivalent is the "
            "sure wealth with the same utility as the gamble, and the risk premium is the gap to E[x]."
        )
    except ValueError as e:
        st.error(f"These inputs aren't valid for {utility_name} utility: {e}")

    with st.expander("Show the maths"):
        u_formula, ara_formula, rra_formula, valid = FORMULAS[utility_name]
        st.markdown(f"**{utility_name} utility**, valid for ${valid}$:")
        st.latex(u_formula)
        st.markdown("**The gamble**: outcome $x_i$ with probability $p_i$.")
        st.latex(r"E[x] = \sum_i p_i x_i \qquad E[u(x)] = \sum_i p_i \, u(x_i)")
        st.markdown(
            "**Certainty equivalent**: the sure wealth that gives the same utility as the gamble. "
            "**Risk premium**: how much expected value the investor gives up to avoid the risk."
        )
        st.latex(r"u(CE) = E[u(x)] \qquad \pi = E[x] - CE")
        st.markdown(
            "**Arrow-Pratt approximation**: a second-order Taylor expansion of $u$ around $E[x]$, "
            "so it is accurate for small gambles and drifts off for large ones."
        )
        st.latex(r"\pi \approx \tfrac{1}{2} \, A(E[x]) \, \mathrm{Var}(x)")
        st.latex(ara_formula)

with tab_portfolio:
    st.subheader("Portfolio choice")
    st.write(
        "The investor splits wealth W₀ between a risk-free asset and a risky asset, "
        "putting a share **α** in the risky one. Which α maximises expected utility?"
    )

    col_mu, col_sigma, col_rf = st.columns(3)
    with col_mu:
        mu = (
            st.number_input("Expected return of risky asset (%)", value=5.0, step=0.5)
            / 100
        )
    with col_sigma:
        sigma = (
            st.number_input(
                "Volatility of risky asset (%)", min_value=1.0, value=20.0, step=1.0
            )
            / 100
        )
    with col_rf:
        rf = st.number_input("Risk-free rate (%)", value=2.0, step=0.5) / 100

    allow_leverage = st.checkbox(
        "Allow short selling and leverage (α between −2 and 3)"
    )
    bounds = (-2.0, 3.0) if allow_leverage else (0.0, 1.0)

    # Two equally likely states with the chosen mean and volatility: R = 1 + μ ± σ (gross returns)
    returns = [1 + mu + sigma, 1 + mu - sigma]
    if mu <= rf:
        st.info(
            "The risky asset has no risk premium (expected return ≤ risk-free rate), so a risk-averse investor "
            "doesn't want it: α* is 0, or negative if short selling is allowed."
        )
    probabilities = [0.5, 0.5]
    risk_free = 1 + rf
    st.caption(
        f"Model: the risky asset returns {returns[0] - 1:+.1%} or {returns[1] - 1:+.1%} with equal probability. "
        "That matches the expected return and volatility you chose."
    )

    try:
        if returns[1] <= 0:
            raise ValueError(
                "with this volatility the bad state loses more than 100% of the investment, which isn't possible. "
                "Lower the volatility or raise the expected return."
            )
        best_alpha = optimal_alpha(
            wealth, returns, probabilities, risk_free, utility_function, param, bounds
        )
        mv_alpha = mean_variance_alpha(
            wealth, returns, probabilities, risk_free, utility_function, param
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Optimal share α*", f"{best_alpha:.3f}")
        m2.metric("Mean-variance approx.", f"{mv_alpha:.3f}")
        m3.metric("Amount in risky asset α*·W₀", f"{best_alpha * wealth:,.2f}")

        plot_left, plot_right = st.columns(2)
        with plot_left:
            st.markdown("**Expected utility for each α**")
            st.pyplot(
                plot_expected_utility_vs_alpha(
                    wealth,
                    returns,
                    probabilities,
                    risk_free,
                    utility_function,
                    param,
                    bounds,
                    best_alpha,
                )
            )
        with plot_right:
            st.markdown(f"**Optimal α* across {param_label.lower()}**")
            params = np.linspace(param_min, param_max, 30)
            numerical, approx = cached_alpha_vs_parameter(
                utility_name,
                tuple(params),
                wealth,
                tuple(returns),
                tuple(probabilities),
                risk_free,
                bounds,
            )
            st.pyplot(
                plot_alpha_vs_parameter(
                    params, numerical, approx, param, best_alpha, param_label
                )
            )

        st.caption(
            "The mean-variance rule α* ≈ (E[R] − Rf) / (RRA · σ²) uses only the mean and variance. "
            "It is close to the numerical optimum when positions are small, and it ignores the bounds on α. "
            "Try CARA and change W₀: the share α* falls, but the amount α*·W₀ stays the same."
        )
    except ValueError as e:
        st.error(f"These inputs aren't valid for {utility_name} utility: {e}")

    with st.expander("Show the maths"):
        st.markdown(
            "**End-of-period wealth** with a share $\\alpha$ in the risky asset (gross returns):"
        )
        st.latex(r"W_1 = W_0 \left[ R_f + \alpha \, (R - R_f) \right]")
        st.markdown("**The investor's problem** and its first-order condition:")
        st.latex(
            r"\max_{\alpha} \; E\left[u(W_1)\right] \quad \Rightarrow \quad E\left[u'(W_1)\,(R - R_f)\right] = 0"
        )
        st.markdown(
            "The app solves this numerically: a grid search over $\\alpha$, refined with "
            "`scipy.optimize.minimize_scalar`. The **mean-variance approximation** comes from a "
            "second-order expansion and uses only the mean and variance of $R$:"
        )
        st.latex(r"\alpha^* \approx \frac{E[R] - R_f}{R(W_0) \, \sigma^2}")
        st.markdown(
            "For CRRA, $R(W_0) = \\gamma$ for every $W_0$, so the *share* $\\alpha^*$ doesn't depend on wealth. "
            "For CARA, $R(W_0) = aW_0$, so the *amount* $\\alpha^* W_0$ doesn't depend on wealth."
        )

with tab_compare:
    st.subheader("Compare risk aversion")
    st.write(
        "How does risk aversion change as the investor gets richer? "
        "CRRA, CARA and quadratic utility give three very different answers."
    )

    col_g, col_a, col_b = st.columns(3)
    with col_g:
        gamma_c = st.slider("CRRA: γ", 0.1, 10.0, 2.0, step=0.1, key="compare_gamma")
    with col_a:
        a_c = st.slider("CARA: a", 0.1, 10.0, 2.0, step=0.1, key="compare_a")
    with col_b:
        b_c = st.slider("Quadratic: b", 0.01, 0.2, 0.05, step=0.01, key="compare_b")

    w_low, w_high = st.slider("Wealth range", 0.1, 10.0, (0.5, 5.0), step=0.1)
    w_grid = np.linspace(w_low, w_high, 100)

    # Each utility type with its parameter; quadratic only up to just below its bliss point
    compare = {
        "CRRA": (crra_utility, gamma_c, w_grid),
        "CARA": (cara_utility, a_c, w_grid),
    }
    bliss = 1 / (2 * b_c)
    w_quad = w_grid[w_grid < 0.98 * bliss]
    if len(w_quad) > 1:
        compare["Quadratic"] = (quad_utility, b_c, w_quad)
    else:
        st.warning(
            f"The whole wealth range is past the quadratic bliss point 1/(2b) = {bliss:.2f}."
        )

    ara_curves, rra_curves = {}, {}
    for name, (u, par, w) in compare.items():
        ara_curves[name] = (w, absolute_risk_aversion(w, u, par))
        rra_curves[name] = (w, relative_risk_aversion(w, u, par))

    left, right = st.columns(2)
    with left:
        st.pyplot(
            plot_curves_vs_wealth(ara_curves, "ARA = −u″/u′", "Absolute risk aversion")
        )
    with right:
        st.pyplot(
            plot_curves_vs_wealth(rra_curves, "RRA = W · ARA", "Relative risk aversion")
        )

    st.markdown(
        "- **CRRA:** relative risk aversion is constant at γ, while absolute risk aversion falls with wealth.\n"
        "- **CARA:** absolute risk aversion is constant at a, so relative risk aversion rises with wealth.\n"
        "- **Quadratic:** both rise with wealth and explode near the bliss point, which is why it's seen as implausible."
    )

    with st.expander("Show the maths"):
        for column, name in zip(st.columns(3), ["CRRA", "CARA", "Quadratic"]):
            u_formula, ara_formula, rra_formula, valid = FORMULAS[name]
            with column:
                st.markdown(f"**{name}**")
                st.latex(u_formula)
                st.latex(ara_formula)
                st.latex(rra_formula)

    # What this means for portfolios, using the market from the Portfolio choice tab
    st.markdown("**What it means for portfolios**")
    st.write(
        "The amount each investor puts in the risky asset at different wealth levels, "
        "using the market from the *Portfolio choice* tab."
    )
    try:
        if returns[1] <= 0:
            raise ValueError(
                "the market set in the Portfolio choice tab isn't valid (see the message there)."
            )
        w_portfolio = np.linspace(w_low, w_high, 20)
        amount_curves = {}
        for name, (u, par, w) in compare.items():
            w_p = w_portfolio[w_portfolio <= w.max()]
            amounts = cached_optimal_amounts(
                name,
                par,
                tuple(w_p),
                tuple(returns),
                tuple(probabilities),
                risk_free,
                bounds,
            )
            amount_curves[name] = (w_p, amounts)
        st.pyplot(
            plot_curves_vs_wealth(
                amount_curves, "Amount in risky asset α*·W", "Optimal risky investment"
            )
        )
        st.caption(
            "CRRA investors keep a constant share, so the amount grows in proportion to wealth. "
            "CARA investors hold the same amount at every wealth level (as long as the bounds on α don't bind). "
            "Quadratic investors' absolute risk aversion rises with wealth, so beyond some point "
            "they invest less as they get richer."
        )
    except ValueError as e:
        st.error(f"Could not compute the optimal portfolios for these inputs: {e}")
