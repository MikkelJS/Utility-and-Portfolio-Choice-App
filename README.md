# Utility and Portfolio Choice App

An interactive Streamlit app that shows how risk aversion shapes the value of a gamble and the optimal split between a risky and a risk-free asset. It covers three classic utility functions: CRRA, CARA and quadratic.

**Live app:** _add your Streamlit Community Cloud link here_

![Screenshot of the app](docs/screenshot.png)

Built alongside the Asset Pricing course in my master's at Copenhagen Business School, to turn the static choice theory from the lectures into something you can explore.

---

## What the app does

Pick a utility function, a risk-aversion parameter and an initial wealth level in the sidebar. The sidebar also shows the implied relative risk aversion at that wealth, so you can see straight away whether the investor is realistic.

### 1. Utility and gamble
The investor faces a gamble: win or lose *h* around their wealth, with probability *p*. The app computes and plots:
- the expected value, the **certainty equivalent** and the **risk premium**;
- the **Arrow-Pratt approximation** of the risk premium, so you can see where it works (small gambles) and where it breaks down (large ones);
- the utility curve with the chord between the outcomes, which makes Jensen's inequality visible.

### 2. Portfolio choice
The investor splits wealth between a risk-free asset and a risky asset. The app finds the share α* that maximises expected utility, compares it with the **mean-variance approximation**, and plots:
- expected utility for every α;
- the optimal α* across the whole range of risk aversion.

Try CARA and change the wealth: the share α* falls, but the amount invested stays the same. With CRRA, the share doesn't move at all.

Each tab has a *Show the maths* section with the formulas behind it.

## The economics in brief

| Utility | u(W) | Absolute risk aversion A(W) | Relative risk aversion R(W) |
|---|---|---|---|
| CRRA | (W^(1−γ) − 1)/(1−γ), ln W if γ = 1 | γ/W | γ |
| CARA | −e^(−aW) | a | aW |
| Quadratic | W − bW² (for W < 1/(2b)) | 2b/(1 − 2bW) | 2bW/(1 − 2bW) |

- **Certainty equivalent:** u(CE) = E[u(x)]. The **risk premium** is E[x] − CE.
- **Portfolio problem:** max over α of E[u(W₁)], where W₁ = W₀[R_f + α(R − R_f)].
- **Mean-variance approximation:** α* ≈ (E[R] − R_f) / (R(W₀)·σ²).

## Technical highlights

- **Modular design.** The finance logic lives in `src/`, separate from the user interface in `app.py`. Each formula is written once and reused, for example `relative_risk_aversion` builds on `absolute_risk_aversion`, and the portfolio problem reuses the gamble functions.
- **Robust numerical optimisation.** The optimal portfolio is found with a coarse grid search, which skips infeasible α values where wealth would turn negative, followed by refinement with `scipy.optimize.minimize_scalar`. A plain optimiser got stuck when wide bounds included infeasible regions.
- **Numerical stability.** For CARA utility, −e^(−aW) underflows to zero at high wealth, which made the certainty equivalent infinite and the optimal portfolio wrong. The fix uses CARA's translation invariance: shift the outcomes before exponentiating. That is mathematically identical but numerically safe.
- **Input validation.** Every function checks its inputs (positive wealth, the bliss point for quadratic utility, valid probabilities) and raises a clear `ValueError`, which the app shows as a message instead of crashing.
- **Caching.** Streamlit reruns the whole script on every interaction, so the heavier optimisations are cached with `st.cache_data`.
- **Tested.** A `pytest` suite checks correct values, error cases and economic properties: Jensen's inequality, constant RRA for CRRA, the risk premium vanishing as risk aversion goes to zero, and the CARA fix at high wealth.
- **Formatted and linted** with `ruff`.

## Project structure

```
├── app.py               # Streamlit app: sidebar, two tabs, plots
├── src/
│   ├── utility.py       # utility functions, absolute and relative risk aversion
│   ├── gamble.py        # expected value and utility, certainty equivalent, risk premium
│   └── portfolio.py     # portfolio wealth, optimal share, mean-variance approximation
├── tests/               # pytest suite for the three modules
└── requirements.txt
```

## Run it locally

```bash
git clone https://github.com/MikkelJS/Utility-and-Portfolio-Choice-App.git
cd Utility-and-Portfolio-Choice-App
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with:

```bash
python -m pytest
```

## Possible extensions

- **Real market data:** estimate the risky asset's return distribution from index prices (`yfinance`) and the risk-free rate from FRED, cached in a local SQLite database.
- **Fat tails:** compare the optimal portfolio under the empirical return distribution with a two-state approximation that has the same mean and variance, to isolate the effect of crashes and skewness.

## License

MIT, see [LICENSE](LICENSE).
