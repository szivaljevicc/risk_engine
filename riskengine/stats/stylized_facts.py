"""Functions for analyzing the stylized facts of financial returns:
volatility clustering, fat tails, nonlinear dependence."""
import numpy as np
import pandas as pd
from scipy import stats


def fat_tail_tests(returns: pd.Series, alpha: float = 0.05) -> dict:
    """
    Run standard fat-tail/normality diagnostics on a returns series.

    Returns
    -------
    dict with skewness, excess kurtosis, Jarque-Bera stat/p-value,
    and Kolmogorov-Smirnov stat/p-value.
    """
    skewness = stats.skew(returns)
    excess_kurtosis = stats.kurtosis(returns)
    jb_stat, jb_pvalue = stats.jarque_bera(returns)

    standardized = (returns - returns.mean()) / returns.std()
    ks_stat, ks_pvalue = stats.kstest(standardized, "norm")

    return {
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "jarque_bera_stat": jb_stat,
        "jarque_bera_pvalue": jb_pvalue,
        "ks_stat": ks_stat,
        "ks_pvalue": ks_pvalue,
        "reject_normality": jb_pvalue < alpha,
    }


def exceedance_correlation(returns_a: pd.Series, returns_b: pd.Series,
                             calm_threshold: float = 1.0,
                             stress_threshold: float = 3.0) -> dict:
    """
    Compare correlation between two return series during calm vs. stress days.
    """
    combined = pd.concat([returns_a, returns_b], axis=1,
                          keys=["a", "b"]).dropna()

    calm = combined[(combined["a"].abs() < calm_threshold) &
                    (combined["b"].abs() < calm_threshold)]
    stress = combined[(combined["a"].abs() > stress_threshold) |
                       (combined["b"].abs() > stress_threshold)]

    return {
        "calm_correlation": calm["a"].corr(calm["b"]),
        "stress_correlation": stress["a"].corr(stress["b"]),
        "n_calm": len(calm),
        "n_stress": len(stress),
    }