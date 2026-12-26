import streamlit as st

from src.utility import crra_utility, cara_utility, quad_utility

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
    st.write(f"Selected: **{utility_name}** with parameter **{param}**, wealth **{wealth}**.")
    st.info("Task 21: plot u(W) and show E[x], CE and the risk premium for a gamble.")

with tab_portfolio:
    st.subheader("Portfolio choice")
    st.info("Task 22: inputs for the risky asset, the optimal α* and the E[u] vs α curve.")

with tab_compare:
    st.subheader("Compare risk aversion")
    st.info("Task 23: ARA and RRA against wealth for CRRA vs CARA.")