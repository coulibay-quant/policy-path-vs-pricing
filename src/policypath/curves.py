"""Yield-curve algebra: Svensson curve, average priced rate between two dates, basis,
BoE forward grids, and the market path in policy-rate units (theory note, section 3).

Maturities are in years (ACT/365). Rates are in percent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PROTOCOL

SV_PARAMS = ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2")


# ----------------------------------------------------------------------------- Svensson


def _h1(x):
    """(1 - e^-x) / x, with its limit 1 at x = 0."""
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-10
    out[nz] = (1 - np.exp(-x[nz])) / x[nz]
    return out


def sv_zero(m, b0, b1, b2, b3, t1, t2):
    """Svensson zero-coupon rate y(m), eq. (9)."""
    m = np.asarray(m, dtype=float)
    x1, x2 = m / t1, m / t2
    h1, h2 = _h1(x1), _h1(x2)
    return b0 + b1 * h1 + b2 * (h1 - np.exp(-x1)) + b3 * (h2 - np.exp(-x2))


def sv_forward(m, b0, b1, b2, b3, t1, t2):
    """Svensson instantaneous forward f(m), eq. (8)."""
    m = np.asarray(m, dtype=float)
    x1, x2 = m / t1, m / t2
    return b0 + b1 * np.exp(-x1) + b2 * x1 * np.exp(-x1) + b3 * x2 * np.exp(-x2)


def sv_average(a, b, b0, b1, b2, b3, t1, t2):
    """Average priced overnight rate between maturities a < b, eq. (10):
    A(a, b) = [b y(b) - a y(a)] / (b - a)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ya = sv_zero(np.maximum(a, 1e-12), b0, b1, b2, b3, t1, t2)
    yb = sv_zero(b, b0, b1, b2, b3, t1, t2)
    return (b * yb - a * ya) / (b - a)


def sv_short(b0, b1, *_):
    """f(0) = beta0 + beta1: the curve's instantaneous short rate."""
    return b0 + b1


# ----------------------------------------------------------------------------- forward grids (BoE)


def grid_average(a: float, b: float, maturities: np.ndarray, forwards: np.ndarray) -> float:
    """Average of a forward curve given on a grid, between maturities a < b (trapezoid
    rule on a fine sub-grid, linear interpolation, flat extrapolation at both ends)."""
    ok = np.isfinite(forwards)
    if ok.sum() < 2:
        return np.nan
    mat, fwd = maturities[ok], forwards[ok]
    u = np.linspace(a, b, 64)
    fu = np.interp(u, mat, fwd)
    return float(np.trapezoid(fu, u) / (b - a)) if hasattr(np, "trapezoid") else float(np.trapz(fu, u) / (b - a))


def grid_short(maturities: np.ndarray, forwards: np.ndarray) -> float:
    ok = np.isfinite(forwards)
    return float(forwards[ok][0]) if ok.any() else np.nan


# ----------------------------------------------------------------------------- calendar helpers


def year_frac(d0: pd.Timestamp, d1) -> np.ndarray | float:
    return (pd.to_datetime(d1) - d0) / pd.Timedelta(days=365)


def month_bounds(period: pd.Period) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First day of the month and first day of the next month (end-exclusive)."""
    return period.start_time.normalize(), (period + 1).start_time.normalize()


# ----------------------------------------------------------------------------- basis and spread


def basis_series(short_rate: pd.Series, overnight: pd.Series) -> pd.Series:
    """b_t = f_t(0) - r_t on common business days, in percentage points."""
    df = pd.concat({"f0": short_rate, "o": overnight}, axis=1, sort=True).dropna()
    return df["f0"] - df["o"]


def basis_alert(b: pd.Series) -> pd.Series:
    """True when the basis is more than 15 bp away from its 60-business-day median."""
    med = b.rolling(PROTOCOL.basis_median_days, min_periods=20).median()
    return (100 * (b - med).abs()) > PROTOCOL.basis_alert_bp


def spread_series(overnight: pd.Series, policy: pd.Series) -> pd.Series:
    """s_bar_t: 20-business-day mean of (overnight - policy rate)."""
    df = pd.concat({"o": overnight, "i": policy}, axis=1, sort=True).dropna()
    return (df["o"] - df["i"]).rolling(PROTOCOL.spread_window_days, min_periods=5).mean()


# ----------------------------------------------------------------------------- market paths


class Curve:
    """A market curve on one day: either Svensson parameters or a forward grid."""

    def __init__(self, params: dict | None = None, grid: tuple | None = None):
        self.params = params
        self.grid = grid

    def average(self, a: float, b: float) -> float:
        if self.params is not None:
            p = [self.params[k] for k in SV_PARAMS]
            return float(sv_average(a, b, *p))
        mat, fwd = self.grid
        return grid_average(a, b, mat, fwd)

    def short(self) -> float:
        if self.params is not None:
            return float(sv_short(self.params["BETA0"], self.params["BETA1"]))
        return grid_short(*self.grid)


def priced_policy_rate(curve: Curve, day: pd.Timestamp, start, end, basis: float, spread: float) -> float:
    """Policy rate priced over [start, end), eq. (11)/(12): A - b - s_bar."""
    a = max(float(year_frac(day, start)), 0.0)
    b = float(year_frac(day, end))
    if b <= a:
        return np.nan
    return curve.average(a, b) - basis - spread


def fixed_month_path(curve: Curve, day: pd.Timestamp, basis: float, spread: float,
                     horizon: int = PROTOCOL.max_horizon) -> pd.Series:
    """m_day(T) for the calendar months T = month(day)+1 ... +horizon, eq. (12)."""
    p0 = pd.Period(day, freq="M")
    out = {}
    for k in range(1, horizon + 1):
        s, e = month_bounds(p0 + k)
        out[k] = priced_policy_rate(curve, day, s, e, basis, spread)
    return pd.Series(out, name=day)


def meeting_path(curve: Curve, day: pd.Timestamp, meetings: pd.DataFrame, basis: float,
                 spread: float, n: int = 6) -> pd.DataFrame:
    """Priced policy rate after each upcoming meeting: average between its effective
    date and the next effective date (section 3.1)."""
    m = meetings[meetings["decision"] >= day.normalize()].reset_index(drop=True)
    rows = []
    for k in range(min(n, len(m))):
        start = m.loc[k, "effective"]
        end = m.loc[k + 1, "effective"] if k + 1 < len(m) else start + pd.Timedelta(days=45)
        rows.append({"decision": m.loc[k, "decision"], "effective": start,
                     "priced": priced_policy_rate(curve, day, start, end, basis, spread)})
    return pd.DataFrame(rows)
