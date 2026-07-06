"""Sanity tests for stylized_facts module."""
import numpy as np
import pandas as pd
from riskengine.stats.stylized_facts import fat_tail_tests, exceedance_correlation


def test_fat_tail_tests_detects_normal_data():
    """Truly normal data should NOT reject normality (most of the time)."""
    rng = np.random.default_rng(42)
    normal_returns = pd.Series(rng.normal(0, 1, size=5000))
    result = fat_tail_tests(normal_returns)
    assert abs(result["excess_kurtosis"]) < 0.5  # should be near 0 for normal data
    assert result["jarque_bera_pvalue"] > 0.01   # should NOT reject normality


def test_fat_tail_tests_detects_fat_tailed_data():
    """Student-t data (fat-tailed) SHOULD reject normality."""
    rng = np.random.default_rng(42)
    fat_tailed_returns = pd.Series(rng.standard_t(df=3, size=5000))
    result = fat_tail_tests(fat_tailed_returns)
    assert result["excess_kurtosis"] > 1.0
    assert result["reject_normality"] == True


def test_exceedance_correlation_runs():
    """Basic smoke test that the function returns expected keys."""
    rng = np.random.default_rng(42)
    a = pd.Series(rng.normal(0, 1, size=1000))
    b = pd.Series(rng.normal(0, 1, size=1000))
    result = exceedance_correlation(a, b)
    assert "calm_correlation" in result
    assert "stress_correlation" in result