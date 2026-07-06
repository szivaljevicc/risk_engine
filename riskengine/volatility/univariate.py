"""
Univariate volatility models: EWMA, ARCH, GARCH, Student-t GARCH, APARCH.
Reference: Danielsson, Financial Risk Forecasting, Chapter 2.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln


def ewma_volatility(returns: pd.Series, lam: float = 0.94, burn_in: int = 30) -> pd.Series:
    """Section 2.2.2 — EWMA conditional volatility. lambda=0.94 is the RiskMetrics default."""
    y2 = returns.values ** 2
    n = len(y2)
    sigma2 = np.zeros(n)
    sigma2[:burn_in] = np.var(returns.values[:burn_in])
    for t in range(1, n):
        sigma2[t] = (1 - lam) * y2[t-1] + lam * sigma2[t-1]
    return pd.Series(np.sqrt(sigma2), index=returns.index, name="EWMA_vol")


def _arch1_negloglik(params, y):
    omega, alpha = params
    if omega <= 0 or alpha < 0 or alpha >= 1:
        return 1e10
    T = len(y)
    sigma2 = np.zeros(T)
    sigma2[0] = np.var(y)
    for t in range(1, T):
        sigma2[t] = omega + alpha * y[t-1]**2
    ll = -0.5*np.log(2*np.pi*sigma2[1:]) - 0.5*(y[1:]**2/sigma2[1:])
    return -np.sum(ll)


def fit_arch1(returns: pd.Series) -> dict:
    """Section 2.3.1/2.4.1 — ARCH(1) via Maximum Likelihood."""
    y = returns.values
    res = minimize(_arch1_negloglik, x0=[1.0, 0.1], args=(y,), method="Nelder-Mead")
    omega, alpha = res.x
    return {"omega": omega, "alpha": alpha, "log_likelihood": -res.fun,
            "converged": res.success}


def _garch11_negloglik(params, y):
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha+beta >= 1:
        return 1e10
    T = len(y)
    sigma2 = np.zeros(T)
    sigma2[0] = np.var(y)
    for t in range(1, T):
        sigma2[t] = omega + alpha*y[t-1]**2 + beta*sigma2[t-1]
    ll = -0.5*np.log(2*np.pi*sigma2[1:]) - 0.5*(y[1:]**2/sigma2[1:])
    return -np.sum(ll)


def fit_garch11(returns: pd.Series) -> dict:
    """Section 2.3.2/2.4.2 — GARCH(1,1) via Maximum Likelihood."""
    y = returns.values
    res = minimize(_garch11_negloglik, x0=[0.1, 0.1, 0.85], args=(y,),
                   method="Nelder-Mead", options={"maxiter": 2000})
    omega, alpha, beta = res.x
    uncond_var = omega / (1 - alpha - beta) if (alpha + beta) < 1 else np.nan
    return {"omega": omega, "alpha": alpha, "beta": beta,
            "unconditional_vol": np.sqrt(uncond_var),
            "log_likelihood": -res.fun, "converged": res.success}


def _garch11_t_negloglik(params, y):
    omega, alpha, beta, nu = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha+beta >= 1 or nu <= 2:
        return 1e10
    T = len(y)
    sigma2 = np.zeros(T)
    sigma2[0] = np.var(y)
    for t in range(1, T):
        sigma2[t] = omega + alpha*y[t-1]**2 + beta*sigma2[t-1]
    s2 = sigma2[1:]
    z2 = y[1:]**2 / s2
    const = gammaln((nu+1)/2) - gammaln(nu/2) - 0.5*np.log(np.pi*(nu-2))
    ll = const - 0.5*np.log(s2) - ((nu+1)/2)*np.log(1 + z2/(nu-2))
    return -np.sum(ll)


def fit_garch11_t(returns: pd.Series) -> dict:
    """Section 2.3.5 — Student-t GARCH(1,1) via Maximum Likelihood."""
    y = returns.values
    res = minimize(_garch11_t_negloglik, x0=[0.05, 0.13, 0.83, 8], args=(y,),
                   method="Nelder-Mead", options={"maxiter": 3000})
    omega, alpha, beta, nu = res.x
    return {"omega": omega, "alpha": alpha, "beta": beta, "nu": nu,
            "log_likelihood": -res.fun, "converged": res.success}


def compute_garch_residuals(returns: pd.Series, omega, alpha, beta) -> pd.Series:
    """Section 2.5.2 — standardized residuals z_t = y_t / sigma_t."""
    y = returns.values
    T = len(y)
    sigma2 = np.zeros(T)
    sigma2[0] = np.var(y)
    for t in range(1, T):
        sigma2[t] = omega + alpha*y[t-1]**2 + beta*sigma2[t-1]
    z = y / np.sqrt(sigma2)
    return pd.Series(z[1:], index=returns.index[1:], name="residuals")


def _aparch11_negloglik(params, y):
    omega, alpha, beta, gamma, delta = params
    if omega <= 0 or alpha <= 0 or beta < 0 or alpha+beta >= 1:
        return 1e10
    if not (-1 < gamma < 1) or delta <= 0.1 or delta > 4:
        return 1e10
    T = len(y)
    sigma_delta = np.zeros(T)
    sigma_delta[0] = np.var(y) ** (delta/2)
    for t in range(1, T):
        term = (np.abs(y[t-1]) - gamma*y[t-1]) ** delta
        sigma_delta[t] = omega + alpha*term + beta*sigma_delta[t-1]
        if sigma_delta[t] <= 0:
            return 1e10
    sigma2 = sigma_delta ** (2/delta)
    sigma2 = sigma2[1:]
    y_eval = y[1:]
    if np.any(sigma2 <= 0) or np.any(~np.isfinite(sigma2)):
        return 1e10
    ll = -0.5*np.log(2*np.pi*sigma2) - 0.5*(y_eval**2/sigma2)
    return -np.sum(ll)


def fit_aparch11(returns: pd.Series, x0=None) -> dict:
    """Section 2.7.3 — APARCH(1,1) via Maximum Likelihood.

    Note: gamma (asymmetry) is prone to converging to its boundary (+/-1)
    for equity index data; see profile-likelihood diagnostics before
    trusting point estimates at face value.
    """
    y = returns.values
    if x0 is None:
        x0 = [0.1, 0.1, 0.8, 0.1, 1.5]
    res = minimize(_aparch11_negloglik, x0=x0, args=(y,),
                   method="Nelder-Mead",
                   options={"maxiter": 5000, "xatol": 1e-6, "fatol": 1e-6})
    omega, alpha, beta, gamma, delta = res.x
    return {"omega": omega, "alpha": alpha, "beta": beta, "gamma": gamma,
            "delta": delta, "log_likelihood": -res.fun, "converged": res.success}


def likelihood_ratio_test(logL_unrestricted: float, logL_restricted: float, df: int) -> dict:
    """Section 2.5.1 — LR test: LR = 2*(logL_u - logL_r) ~ chi-squared(df)."""
    from scipy.stats import chi2
    lr_stat = 2 * (logL_unrestricted - logL_restricted)
    p_value = 1 - chi2.cdf(lr_stat, df)
    return {"lr_statistic": lr_stat, "p_value": p_value, "df": df}