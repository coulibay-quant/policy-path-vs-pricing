"""Evaluation protocol (theory note, section 5): gap, criteria 1-3, Holm, deflated Sharpe.
All rates in percent inside the panel; gaps, revisions and P&L reported in basis points."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import PROTOCOL


def gap(EP: pd.DataFrame, M: pd.DataFrame, h: int) -> pd.Series:
    """G_t(h) = 100 (rule - market) for the calendar month t+h, in bp."""
    return 100 * (EP[h] - M[h])


def newey_west_var(u: np.ndarray, lags: int) -> float:
    u = u - u.mean()
    n = len(u)
    v = u @ u / n
    for L in range(1, lags + 1):
        v += 2 * (1 - L / (lags + 1)) * (u[L:] @ u[:-L]) / n
    return v / n


def revision(M: pd.DataFrame, delta: int, h: int = PROTOCOL.target_h) -> pd.Series:
    """y_{t,delta} = 100 [m_{t+delta}(t+h) - m_t(t+h)] in bp (same calendar month t+h)."""
    return 100 * (M[h - delta].shift(-delta) - M[h])


# ----------------------------------------------------------------------------- criterion 1


def criterion1(G: pd.Series, M: pd.DataFrame, valid: pd.Series, delta: int) -> dict:
    """Out-of-sample: forecast y_{t,delta} by a_t + b_t G_t (OLS on pairs known at t),
    against the no-revision forecast 0. Clark-West statistic, one-sided."""
    y = revision(M, delta)
    df = pd.DataFrame({"G": G, "y": y, "ok": valid}).reset_index(drop=False)
    pos_ok = (df["ok"] & df["G"].notna() & df["y"].notna()).values
    Gv, yv = df["G"].values, df["y"].values
    f1, f0, yo, dates = [], [], [], []
    for t in range(len(df)):
        if not (df["ok"].iloc[t] and np.isfinite(Gv[t]) and np.isfinite(yv[t])):
            continue
        s = np.arange(0, t - delta + 1)
        s = s[pos_ok[s]] if len(s) else s
        if len(s) < PROTOCOL.min_pairs:
            continue
        Z = np.column_stack([np.ones(len(s)), Gv[s]])
        a, b = np.linalg.lstsq(Z, yv[s], rcond=None)[0]
        f1.append(a + b * Gv[t])
        f0.append(0.0)
        yo.append(yv[t])
        dates.append(df.iloc[t, 0])
    out = {"delta": delta, "n_forecasts": len(yo)}
    if len(yo) < 12:
        out.update(cw=np.nan, p=np.nan, r2_oos=np.nan, slope=np.nan)
        return out
    f1, f0, yo = map(np.asarray, (f1, f0, yo))
    e0, e1 = yo - f0, yo - f1
    adj = e0 ** 2 - (e1 ** 2 - (f0 - f1) ** 2)
    cw = adj.mean() / np.sqrt(newey_west_var(adj, max(delta, 1)))
    full = pos_ok
    Z = np.column_stack([np.ones(full.sum()), Gv[full]])
    slope = np.linalg.lstsq(Z, yv[full], rcond=None)[0][1]
    out.update(cw=float(cw), p=float(1 - stats.norm.cdf(cw)), r2_oos=float(1 - e1 @ e1 / (e0 @ e0)),
               slope=float(slope), first=str(dates[0]), last=str(dates[-1]),
               forecasts=pd.DataFrame({"y": yo, "prévision": f1}, index=pd.PeriodIndex(dates, freq="M")))
    return out


def holm(pvals: dict, alpha: float = PROTOCOL.test_level) -> dict:
    """Holm step-down at global level alpha. Returns {key: validated?}."""
    items = sorted([(p, k) for k, p in pvals.items() if np.isfinite(p)])
    m = len(items)
    res = {k: False for k in pvals}
    for rank, (p, k) in enumerate(items):
        if p <= alpha / (m - rank):
            res[k] = True
        else:
            break
    return res


# ----------------------------------------------------------------------------- criterion 2


def criterion2(EP: pd.DataFrame, M: pd.DataFrame, i: pd.Series, valid: pd.Series,
               h: int = PROTOCOL.target_h) -> dict:
    """Diebold-Mariano: rule vs market for the realised rate h months ahead.
    H1: the rule is worse (one-sided). Also the average realised premium."""
    realised = i.shift(-h)
    e_r = 100 * (realised - EP[h])
    e_m = 100 * (realised - M[h])
    ok = valid & e_r.notna() & e_m.notna()
    if ok.sum() < 24:
        return {"n": int(ok.sum()), "dm": np.nan, "p": np.nan, "passed": None}
    d = (e_r[ok] ** 2 - e_m[ok] ** 2).values
    dm = d.mean() / np.sqrt(newey_west_var(d, PROTOCOL.dm_lags))
    p = float(1 - stats.norm.cdf(dm))
    return {"n": int(ok.sum()), "dm": float(dm), "p": p, "passed": bool(p > PROTOCOL.test_level),
            "rmse_règle_pb": float(np.sqrt((e_r[ok] ** 2).mean())),
            "rmse_marché_pb": float(np.sqrt((e_m[ok] ** 2).mean())),
            "prime_moyenne_pb": float(-e_m[ok].mean())}


# ----------------------------------------------------------------------------- criterion 3


def criterion3(G: pd.Series, M: pd.DataFrame, valid: pd.Series, h: int = PROTOCOL.target_h) -> dict:
    """Pay (receive) the fixed-date rate t+h with size clip(G / sd_past(G), -1, 1), hold one
    month, roll. P&L in bp of rate at unit DV01, after 1 bp per unit of position changed."""
    move = 100 * (M[h - 1].shift(-1) - M[h])
    Gv = G.where(valid)
    sd = Gv.expanding(PROTOCOL.trade_min_sd_obs).std().shift(0)
    x = (Gv / sd).clip(-1, 1).fillna(0.0)
    x = x.where(valid, 0.0)
    cost = PROTOCOL.trade_cost_bp * (x - x.shift(1, fill_value=0.0)).abs()
    pnl = (x * move - cost).where(move.notna())
    # the strategy is evaluated on the months where the protocol allows a position
    keep = pnl.notna() & valid.reindex(pnl.index).fillna(False).astype(bool) & sd.reindex(pnl.index).notna()
    pnl = pnl[keep]
    active = pnl[x.reindex(pnl.index) != 0]
    if len(pnl) < 24:
        return {"n": len(pnl), "sharpe": np.nan, "pnl_bp": np.nan, "passed": None, "pnl": pnl}
    sr_m = pnl.mean() / pnl.std(ddof=1) if pnl.std(ddof=1) > 0 else 0.0
    out = {"n": len(pnl), "pnl_bp": float(pnl.sum()), "sharpe": float(np.sqrt(12) * sr_m),
           "sharpe_mensuel": float(sr_m), "taux_réussite": float((active > 0).mean()) if len(active) else np.nan,
           "skew": float(stats.skew(pnl)), "kurt": float(stats.kurtosis(pnl, fisher=False)),
           "pnl": pnl, "position": x}
    out["passed"] = bool(out["pnl_bp"] > 0 and out["sharpe"] > PROTOCOL.sharpe_pass)
    return out


def deflated_sharpe(sr: float, n: int, skew: float, kurt: float, sr_trials: list[float]) -> float:
    """Bailey and López de Prado (2014), non-annualised Sharpe ratios (annex C)."""
    trials = np.asarray([s for s in sr_trials if np.isfinite(s)])
    N = max(len(trials), 1)
    var = trials.var(ddof=1) if len(trials) > 1 else 0.0
    g = 0.5772156649
    if N > 1:
        sr0 = np.sqrt(var) * ((1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * np.e)))
    else:
        sr0 = 0.0
    den = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(n - 1) / den))


# ----------------------------------------------------------------------------- sub-periods


def by_period(forecasts: pd.DataFrame, periods: dict) -> pd.DataFrame:
    rows = []
    for name, (a, b) in periods.items():
        f = forecasts.loc[(forecasts.index >= pd.Period(a, "M")) & (forecasts.index <= pd.Period(b, "M"))]
        if len(f) < 12:
            rows.append({"période": name, "n": len(f), "R2_HE_%": np.nan})
            continue
        e0, e1 = f["y"].values, (f["y"] - f["prévision"]).values
        rows.append({"période": name, "n": len(f), "R2_HE_%": 100 * (1 - e1 @ e1 / (e0 @ e0))})
    return pd.DataFrame(rows)
