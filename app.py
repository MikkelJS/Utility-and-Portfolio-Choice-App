import numpy as np
import matplotlib.pyplot as plt  # type: ignore[reportMissingModuleSource]
import streamlit as st

from src.utility import crra_utility, cara_utility, quad_utility
from src.gamble import (
    expected_value,
    expected_utility,
    certainty_equivalent,
    risk_premium,
    arrow_pratt_risk_premium,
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

# Each utility type has its own parameter, with its own sensible range
if utility_name == "CRRA":
    param = st.sidebar.slider("Relative risk aversion γ", 0.1, 10.0, 2.0, step=0.1)
elif utility_name == "CARA":
    param = st.sidebar.slider("Absolute risk aversion a", 0.1, 10.0, 2.0, step=0.1)
else:
    param = st.sidebar.slider("Quadratic parameter b", 0.01, 0.2, 0.05, step=0.01)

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
    st.info("Task 22: inputs for the risky asset, the optimal α* and the E[u] vs α curve.")

with tab_compare:
    st.subheader("Compare risk aversion")
    st.info("Task 23: ARA and RRA against wealth for CRRA vs CARA.")