import numpy as np
import pandas as pd
from scipy import integrate

from policypath.config import meetings
from policypath.curves import (Curve, fixed_month_path, grid_average, meeting_path, priced_policy_rate,
                               sv_average, sv_forward, sv_short, sv_zero)

P = dict(b0=3.1, b1=-0.6, b2=1.2, b3=-0.8, t1=1.7, t2=6.5)
PARAMS = {"BETA0": 3.1, "BETA1": -0.6, "BETA2": 1.2, "BETA3": -0.8, "TAU1": 1.7, "TAU2": 6.5}


def test_average_equals_integral_of_forward():
    for a, b in [(0.1, 0.4), (0.5, 1.0), (1.0, 2.5)]:
        num = integrate.quad(lambda u: sv_forward(u, **P), a, b)[0] / (b - a)
        assert abs(sv_average(a, b, **P) - num) < 1e-8


def test_zero_rate_is_mean_forward():
    m = 3.0
    num = integrate.quad(lambda u: sv_forward(u, **P), 0, m)[0] / m
    assert abs(sv_zero(m, **P) - num) < 1e-8


def test_short_end_limit():
    assert abs(sv_zero(1e-9, **P) - sv_short(P["b0"], P["b1"])) < 1e-6
    assert abs(sv_forward(0.0, **P) - (P["b0"] + P["b1"])) < 1e-12


def test_grid_average_linear_curve():
    mats = np.array([0.0, 1.0, 2.0])
    fwd = np.array([2.0, 3.0, 4.0])
    assert abs(grid_average(0.5, 1.5, mats, fwd) - 3.0) < 1e-9


def test_priced_rate_subtracts_basis_and_spread():
    c = Curve(params=PARAMS)
    day = pd.Timestamp("2026-11-30")
    raw = priced_policy_rate(c, day, "2027-02-01", "2027-03-01", 0.0, 0.0)
    adj = priced_policy_rate(c, day, "2027-02-01", "2027-03-01", -0.12, -0.08)
    assert abs((adj - raw) - 0.20) < 1e-12


def test_fixed_month_path_and_meetings():
    c = Curve(params=PARAMS)
    day = pd.Timestamp("2026-11-30")
    fm = fixed_month_path(c, day, 0.0, 0.0)
    assert list(fm.index) == list(range(1, 13)) and fm.notna().all()
    mp = meeting_path(c, day, meetings("ECB"), 0.0, 0.0, n=4)
    assert len(mp) == 4
    assert mp["decision"].iloc[0] == pd.Timestamp("2026-12-17")
    assert mp["effective"].iloc[0] == pd.Timestamp("2026-12-23")
