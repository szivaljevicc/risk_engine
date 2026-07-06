"""Sanity tests for univariate volatility models."""
import numpy as np
import pandas as pd
from riskengine.volatility.univariate import (
    ewma_volatility, fit_arch1, fit_garch11, fit_garch11_t, likelihood_ratio_test
)


def _simulate_garch_returns(n=3000, omega=0.05, alpha=0.1, beta=0.85, seed=42):
    rng = np.random.default_rng(seed)
    sigma2 = np.zeros(n)
    y = np.zeros(n)
    sigma2[0] = omega / (1 - alpha - beta)
    for t in range(1, n):
        sigma2[t] = omega + alpha*y[t-1]**2 + beta*sigma2[t-1]
        y[t] = np.sqrt(sigma2[t]) * rng.normal()
    return pd.Series(y)


def test_ewma_output_shape_and_positivity():
    returns = _simulate_garch_returns()
    vol = ewma_volatility(returns)
    assert len(vol) == len(returns)
    assert (vol > 0).all()


def test_garch11_recovers_reasonable_parameters():
    """Fit GARCH(1,1) on data simulated FROM a known GARCH(1,1) process."""
    true_omega, true_alpha, true_beta = 0.05, 0.10, 0.85
    returns = _simulate_garch_returns(n=5000, omega=true_omega, alpha=true_alpha, beta=true_beta)
    result = fit_garch11(returns)
    assert result["converged"]
    # Loose tolerance: MLE on finite samples won't hit true values exactly
    assert abs(result["alpha"] - true_alpha) < 0.1
    assert abs(result["beta"] - true_beta) < 0.15
    assert 0 < result["alpha"] + result["beta"] < 1


def test_garch_t_fits_better_than_normal_on_fat_tailed_data():
    """Student-t GARCH should outperform normal GARCH when innovations are fat-tailed."""
    rng = np.random.default_rng(1)
    n = 4000
    omega, alpha, beta = 0.05, 0.1, 0.85
    sigma2 = np.zeros(n)
    y = np.zeros(n)
    sigma2[0] = omega / (1 - alpha - beta)
    for t in range(1, n):
        sigma2[t] = omega + alpha*y[t-1]**2 + beta*sigma2[t-1]
        y[t] = np.sqrt(sigma2[t]) * rng.standard_t(4)  # fat-tailed innovations
    returns = pd.Series(y)

    normal_fit = fit_garch11(returns)
    t_fit = fit_garch11_t(returns)

    assert t_fit["log_likelihood"] > normal_fit["log_likelihood"]


def test_likelihood_ratio_test_output():
    result = likelihood_ratio_test(logL_unrestricted=-100, logL_restricted=-150, df=1)
    assert result["lr_statistic"] == 100
    assert result["p_value"] < 0.001