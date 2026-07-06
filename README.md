# Risk Engine

A Python risk-forecasting library implementing core market risk methodology from Danielsson's *Financial Risk Forecasting*, applied to European equity index data (CAC40).

Built as an independent project to demonstrate practical, tested implementation of quantitative risk models — not just theory, but working code validated against simulated data and diagnosed critically against real market behavior.

## What's implemented so far

### Chapter 1 — Stylized Facts of Financial Returns
- Volatility clustering (visual + ACF)
- Fat tails: skewness, excess kurtosis, Jarque-Bera test, Kolmogorov-Smirnov test, QQ plots
- Nonlinear dependence: exceedance correlations (calm vs. stress-period correlation)
- Copulas: empirical copula construction via probability integral transform, comparison against a fitted Gaussian copula's tail behavior

**Key finding:** CAC40 daily returns (2010–2024) show excess kurtosis ≈ 7 and reject normality decisively (Jarque-Bera p ≈ 0). Joint extreme-crash days between CAC40 and S&P500 occur ~36% more often in real data than a fitted Gaussian copula predicts — empirical confirmation of the well-documented Gaussian copula tail-dependence underestimation problem.

### Chapter 2 — Univariate Volatility Modeling
- EWMA (RiskMetrics convention, λ=0.94)
- ARCH(1) and GARCH(1,1), estimated via Maximum Likelihood
- Student-t GARCH(1,1) — captures fat tails directly in the innovation distribution
- APARCH(1,1) — asymmetric power ARCH, with profile-likelihood diagnostics
- Model comparison via likelihood ratio tests
- Residual diagnostics: fat-tail tests and ACF of squared residuals

**Key findings:**
- GARCH(1,1) is a highly significant improvement over ARCH(1) (LR = 789, p ≈ 0)
- Student-t GARCH significantly improves on normal GARCH (LR = 230, p ≈ 0), consistent with Chapter 1's kurtosis finding
- GARCH models fully eliminate volatility clustering from residuals (confirmed via ACF), though residual kurtosis remains elevated relative to a normal reference
- APARCH's asymmetry parameter (γ) converges to its boundary value (1.0) for this asset, confirmed via profile-likelihood analysis to be a genuine (not spurious) boundary optimum — suggesting the data supports maximal leverage-effect asymmetry within this specification, and that simpler asymmetric models (e.g. GJR-GARCH) may be more numerically reliable here.

## Project structure
riskengine/
├── data/           # data loading (Yahoo Finance)
├── stats/          # stylized facts: fat tails, dependence
├── volatility/      # EWMA, ARCH, GARCH, Student-t GARCH, APARCH
├── var/            # (in progress) VaR/ES estimation
├── backtesting/    # (in progress) Kupiec, Christoffersen tests
├── evt/            # (planned) extreme value theory
└── derivatives/     # (planned) options/bonds risk
notebooks/          # exploratory analysis, chapter by chapter
tests/              # unit tests, including simulation-based validation of MLE estimators

## Tech stack
Python, numpy, pandas, scipy, statsmodels, matplotlib, yfinance, pytest

## Roadmap
- [ ] VaR & Expected Shortfall (parametric, historical simulation, filtered HS, Monte Carlo)
- [ ] Backtesting framework (Kupiec, Christoffersen, Basel traffic-light)
- [ ] Extreme Value Theory (Hill estimator, POT)
- [ ] Multivariate volatility (DCC/CCC)
- [ ] End-to-end risk report on a CAC40/European portfolio

## Reference
Danielsson, J. (2011). *Financial Risk Forecasting: The Theory and Practice of Forecasting Market Risk, with Implementation in R and Matlab.* Wiley.