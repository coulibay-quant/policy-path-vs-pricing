"""Reaction rule (theory note, section 2): estimation, real-time recursion, Tobit,
model path and uncertainty band.

    i_t = alpha + rho i_{t-1} + beta_pi (pi_e_t - 2) + beta_y g_t [+ beta_N gN_t] + e_t
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

from .config import PROTOCOL

H = PROTOCOL.max_horizon
VARIANTS = ("F", "F+N")


def regressors(variant: str) -> list[str]:
    return ["const", "i_lag", "pi_gap", "g"] + (["gN"] if variant == "F+N" else [])


def design(monthly: pd.DataFrame, variant: str = "F", excl_col: str = "excl") -> pd.DataFrame:
    """Rows usable for estimation: complete data and outside the lower-bound window."""
    df = pd.DataFrame(index=monthly.index)
    df["y"] = monthly["i"]
    df["const"] = 1.0
    df["i_lag"] = monthly["i"].shift(1)
    df["pi_gap"] = monthly["pi_e"] - 2.0
    df["g"] = monthly["g"]
    if variant == "F+N":
        df["gN"] = monthly["gN"]
    df["excl"] = monthly[excl_col] if excl_col in monthly else False
    cols = ["y"] + regressors(variant)
    ok = df[cols].notna().all(axis=1)
    df["usable"] = ok & ~df["excl"].astype(bool)
    df["censored"] = ok & df["excl"].astype(bool)
    return df


def fit_ols(df: pd.DataFrame, variant: str, nw_lags: int = PROTOCOL.nw_lags_rule):
    d = df[df["usable"]]
    X = d[regressors(variant)].values
    y = d["y"].values
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
    names = regressors(variant)
    return pd.Series(res.params, index=names), pd.DataFrame(res.cov_params(), index=names, columns=names), res


def long_run(params: pd.Series, cov: pd.DataFrame) -> pd.DataFrame:
    """c, phi_pi, phi_y (, phi_N) = coefficient / (1 - rho), with delta-method s.e."""
    rho = params["i_lag"]
    rows = {}
    for name, label in (("const", "c"), ("pi_gap", "phi_pi"), ("g", "phi_y"), ("gN", "phi_N")):
        if name not in params:
            continue
        b = params[name]
        val = b / (1 - rho)
        grad = pd.Series(0.0, index=params.index)
        grad[name] = 1 / (1 - rho)
        grad["i_lag"] = b / (1 - rho) ** 2
        se = float(np.sqrt(grad.values @ cov.values @ grad.values))
        rows[label] = (val, se)
    rows["rho"] = (rho, float(np.sqrt(cov.loc["i_lag", "i_lag"])))
    out = pd.DataFrame(rows, index=["valeur", "écart-type"]).T
    return out


def recursive_params(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Coefficients estimated at each month end on the usable rows known by then
    (expanding window; starts once PROTOCOL.min_rule_months usable rows exist).
    Uses cumulative moments, so it is fast; s.e. are not needed here."""
    names = regressors(variant)
    X = df[names].values
    y = df["y"].values
    use = df["usable"].values
    k = len(names)
    out = np.full((len(df), k), np.nan)
    XtX = np.zeros((k, k))
    Xty = np.zeros(k)
    n = 0
    for t in range(len(df)):
        if use[t]:
            XtX += np.outer(X[t], X[t])
            Xty += X[t] * y[t]
            n += 1
        if n >= PROTOCOL.min_rule_months:
            try:
                out[t] = np.linalg.solve(XtX, Xty)
            except np.linalg.LinAlgError:
                pass
    return pd.DataFrame(out, index=df.index, columns=names)


def model_path(i_now: float, params: pd.Series | np.ndarray, pi_path: np.ndarray, g_path: np.ndarray,
               gn_path: np.ndarray | None, variant: str, horizon: int = H) -> np.ndarray:
    """E^R[i_{t+j}], j = 1..horizon, eq. (7). pi_path, g_path, gn_path are indexed j = 0..H."""
    p = np.asarray(params, dtype=float)
    a, rho, bpi, by = p[0], p[1], p[2], p[3]
    bn = p[4] if variant == "F+N" else 0.0
    out = np.empty(horizon)
    prev = i_now
    for j in range(1, horizon + 1):
        x = a + rho * prev + bpi * (pi_path[j] - 2.0) + by * g_path[j]
        if variant == "F+N" and gn_path is not None and np.isfinite(gn_path[j]):
            x += bn * gn_path[j]
        out[j - 1] = x
        prev = x
    return out


def model_paths(panel, rec: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Real-time model path for every month end t: columns 1..H (rule units)."""
    mon = panel.monthly
    out = np.full((len(mon), H), np.nan)
    for t in range(len(mon)):
        p = rec.iloc[t].values
        if not np.all(np.isfinite(p)) or not np.isfinite(mon["i"].iloc[t]):
            continue
        pi = panel.pi_path.iloc[t].values
        g = panel.g_path.iloc[t].values
        gn = panel.gn_path.iloc[t].values
        if not (np.isfinite(pi).all() and np.isfinite(g).all()):
            continue
        if variant == "F+N" and not np.isfinite(gn[0]):
            continue
        out[t] = model_path(mon["i"].iloc[t], p, pi, g, gn, variant)
    return pd.DataFrame(out, index=mon.index, columns=range(1, H + 1))


# ----------------------------------------------------------------------------- Tobit (robustness)


def fit_tobit(df: pd.DataFrame, variant: str) -> pd.Series:
    """Left-censored regression: months in the lower-bound window enter as 'desired rate
    <= observed rate'. Starting values from OLS on uncensored rows."""
    names = regressors(variant)
    unc = df[df["usable"]]
    cen = df[df["censored"]]
    Xu, yu = unc[names].values, unc["y"].values
    Xc, yc = cen[names].values, cen["y"].values
    b0 = np.linalg.lstsq(Xu, yu, rcond=None)[0]
    s0 = np.log(np.std(yu - Xu @ b0) + 1e-6)

    def nll(theta):
        b, ls = theta[:-1], theta[-1]
        s = np.exp(ls)
        ll = stats.norm.logpdf(yu, Xu @ b, s).sum()
        if len(yc):
            ll += stats.norm.logcdf((yc - Xc @ b) / s).sum()
        return -ll
    res = optimize.minimize(nll, np.r_[b0, s0], method="BFGS")
    return pd.Series(res.x[:-1], index=names)


# ----------------------------------------------------------------------------- uncertainty band


def band(i_now, params, cov, resid, pi_path, g_path, gn_path, variant, draws=PROTOCOL.band_draws,
         pct=PROTOCOL.band_pct, seed: int = 20261204) -> pd.DataFrame:
    """16-84 band of the model path: coefficients drawn from N(theta, V), shocks resampled
    from the residuals (section 2.5)."""
    rng = np.random.default_rng(seed)
    thetas = rng.multivariate_normal(np.asarray(params), np.asarray(cov), size=draws)
    paths = np.empty((draws, H))
    for k in range(draws):
        p = thetas[k]
        a, rho, bpi, by = p[0], p[1], p[2], p[3]
        bn = p[4] if variant == "F+N" else 0.0
        prev = i_now
        shocks = rng.choice(resid, size=H, replace=True)
        for j in range(1, H + 1):
            x = a + rho * prev + bpi * (pi_path[j] - 2) + by * g_path[j] + shocks[j - 1]
            if variant == "F+N" and gn_path is not None and np.isfinite(gn_path[j]):
                x += bn * gn_path[j]
            paths[k, j - 1] = x
            prev = x
    lo, hi = np.percentile(paths, pct, axis=0)
    med = np.median(paths, axis=0)
    return pd.DataFrame({"bas": lo, "médiane": med, "haut": hi}, index=range(1, H + 1))
