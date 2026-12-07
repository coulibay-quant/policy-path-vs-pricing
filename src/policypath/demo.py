"""Synthetic panels for the demo mode and the tests (no internet needed).

The economy follows the Monte Carlo of the theory note (section 6): a smoothed rule driven by
AR(1) expected inflation and growth gap; the market under-reacts to last month's news
(kappa) and carries a small time-varying premium. Calendar dates and lower-bound windows
are those of the real protocol, so the whole pipeline runs unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PROTOCOL
from .dataset import Panel, _flags

H = PROTOCOL.max_horizon


def _expected(i_now, pi, g, k, alpha, rho, bpi, by, a, b):
    e = i_now
    for j in range(1, k + 1):
        e = alpha + rho * e + bpi * (a ** j) * pi + by * (b ** j) * g
    return e


def synthetic_panel(bank: str = "ECB", seed: int = 7, end: str = "2026-11", kappa: float = 0.3,
                    premium_sd: float = 0.05) -> Panel:
    rng = np.random.default_rng(seed + (0 if bank == "ECB" else 1000))
    start = pd.Period(PROTOCOL.est_start[bank], "M")
    months = pd.period_range(start, end, freq="M")
    n = len(months)
    a, b, c, phi_pi, phi_y, rho = 0.95, 0.90, 2.5 if bank == "ECB" else 3.5, 1.5, 0.5, 0.9
    alpha, bpi, by = (1 - rho) * c, (1 - rho) * phi_pi, (1 - rho) * phi_y
    pi = np.zeros(n)
    g = np.zeros(n)
    i = np.zeros(n)
    x = np.zeros(n)
    i[0] = c
    for t in range(1, n):
        pi[t] = a * pi[t - 1] + 0.15 * rng.standard_normal()
        g[t] = b * g[t - 1] + 0.30 * rng.standard_normal()
        i[t] = rho * i[t - 1] + (1 - rho) * (c + phi_pi * pi[t] + phi_y * g[t]) + 0.05 * rng.standard_normal()
        x[t] = 0.8 * x[t - 1] + premium_sd * rng.standard_normal()
    M = np.full((n, H), np.nan)
    for t in range(1, n):
        for k in range(1, H + 1):
            full = _expected(i[t], pi[t], g[t], k, alpha, rho, bpi, by, a, b)
            stale = _expected(i[t], a * pi[t - 1], b * g[t - 1], k, alpha, rho, bpi, by, a, b)
            M[t, k - 1] = full - kappa * (full - stale) + (k / H) * x[t]
    esi_z = g / g.std() + 0.5 * rng.standard_normal(n)
    monthly = pd.DataFrame({"i": i, "pi_e": 2 + pi, "pi_e24": 2 + a ** 12 * pi, "g": g,
                            "gN": esi_z, "gN_phi": 0.6, "basis": 0.0, "basis_alert": False,
                            "fallback": False}, index=months)
    monthly = monthly.join(_flags(bank, months))
    j = np.arange(H + 1)
    pi_path = pd.DataFrame(2 + pi[:, None] * a ** j[None, :], index=months, columns=j)
    g_path = pd.DataFrame(g[:, None] * b ** j[None, :], index=months, columns=j)
    gn_path = pd.DataFrame(esi_z[:, None] * 0.6 ** j[None, :], index=months, columns=j)
    Mdf = pd.DataFrame(M, index=months, columns=range(1, H + 1))
    # a one-day forward grid for the preview: today's rate, then the priced monthly path
    day = months[-1].to_timestamp(how="end").normalize()
    mats = np.r_[0.0, (np.arange(1, H + 1) - 0.5) / 12.0, 1.5]
    vals = np.r_[i[-1], M[-1], M[-1, -1]]
    grid = pd.DataFrame([vals], index=[day], columns=mats)
    daily = {"kind": "grid", "grid": grid, "basis": pd.Series(0.0, index=[day]),
             "spread": pd.Series(0.0, index=[day]), "i": pd.Series(i[-1], index=[day])}
    return Panel(bank, monthly, Mdf, pi_path, g_path, gn_path, daily,
                 notes=["Données simulées (mode démo) : aucun résultat n'a de valeur réelle."])
