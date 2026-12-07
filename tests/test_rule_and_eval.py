import numpy as np
import pandas as pd

from policypath.demo import synthetic_panel
from policypath.evaluation import (criterion1, criterion2, criterion3, deflated_sharpe, holm, revision)
from policypath.rule import band, design, fit_ols, fit_tobit, long_run, model_path, recursive_params


def test_recursive_last_equals_full_sample():
    p = synthetic_panel("ECB")
    df = design(p.monthly, "F")
    rec = recursive_params(df, "F")
    params, cov, _ = fit_ols(df, "F")
    assert np.allclose(rec.iloc[-1].values, params.values, atol=1e-8)


def test_rule_recovers_parameters():
    p = synthetic_panel("ECB")
    df = design(p.monthly, "F")
    params, cov, _ = fit_ols(df, "F")
    lr = long_run(params, cov)
    assert abs(lr.loc["rho", "valeur"] - 0.9) < 0.03
    assert abs(lr.loc["phi_pi", "valeur"] - 1.5) < 0.25
    assert abs(lr.loc["c", "valeur"] - 2.5) < 0.15


def test_model_path_converges_to_target():
    params = np.array([0.25, 0.9, 0.15, 0.05])       # c = 2.5, phi_pi = 1.5, phi_y = 0.5
    pi = np.full(13, 3.0)
    g = np.zeros(13)
    path = model_path(2.5, params, pi, g, None, "F", horizon=12)
    assert path[0] > 2.5 and np.all(np.diff(path) > 0) and path[-1] < 4.0


def test_tobit_handles_censoring():
    rng = np.random.default_rng(3)
    n = 400
    x = rng.standard_normal(n)
    ilag = rng.uniform(-1, 3, n)
    y_star = 0.2 + 0.8 * ilag + 0.5 * x + 0.1 * rng.standard_normal(n)
    floor = -0.5
    cen = y_star < floor
    y = np.where(cen, floor, y_star)
    df = pd.DataFrame({"y": y, "const": 1.0, "i_lag": ilag, "pi_gap": x, "g": 0.0 * x,
                       "usable": ~cen, "censored": cen})
    df["g"] = rng.standard_normal(n) * 1e-3
    b = fit_tobit(df, "F")
    assert abs(b["i_lag"] - 0.8) < 0.05 and abs(b["pi_gap"] - 0.5) < 0.05


def test_band_is_ordered():
    params = np.array([0.25, 0.9, 0.15, 0.05])
    cov = np.diag([1e-4, 1e-5, 1e-4, 1e-4])
    bnd = band(2.5, params, cov, np.full(50, 0.05) * np.linspace(-1, 1, 50), np.full(13, 2.5), np.zeros(13),
               None, "F", draws=200)
    assert (bnd["bas"] <= bnd["médiane"]).all() and (bnd["médiane"] <= bnd["haut"]).all()


def _toy(n=240, signal=True, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2000-01", periods=n, freq="M")
    G = pd.Series(10 * rng.standard_normal(n), index=idx)
    M = pd.DataFrame(3.0, index=idx, columns=range(1, 13))
    # build a fixed-date price whose 1-month revision is 0.3 G (in bp) + noise
    rev = (0.3 * G.values if signal else 0.0) + 3 * rng.standard_normal(n)
    M[5] = M[6] + pd.Series(rev / 100, index=idx).shift(1)
    return G, M, pd.Series(True, index=idx)


def test_revision_same_calendar_month():
    G, M, _ = _toy()
    y = revision(M, 1)
    t = M.index[10]
    assert abs(y[t] - 100 * (M.loc[M.index[11], 5] - M.loc[t, 6])) < 1e-12


def test_criterion1_detects_signal_and_not_noise():
    G, M, v = _toy(signal=True)
    r = criterion1(G, M, v, 1)
    assert r["p"] < 0.01 and r["slope"] > 0.2
    G2, M2, v2 = _toy(signal=False, seed=5)
    r2 = criterion1(G2, M2, v2, 1)
    assert r2["r2_oos"] < 0.05


def test_holm():
    assert holm({"ECB": 0.04, "BOE": 0.08}) == {"ECB": True, "BOE": True}
    assert holm({"ECB": 0.07, "BOE": 0.08}) == {"ECB": False, "BOE": False}
    assert holm({"ECB": 0.03, "BOE": 0.20}) == {"ECB": True, "BOE": False}


def test_criterion2_market_better_when_rule_noisy():
    rng = np.random.default_rng(2)
    idx = pd.period_range("2000-01", periods=200, freq="M")
    i = pd.Series(np.cumsum(0.05 * rng.standard_normal(200)) + 2, index=idx)
    M = pd.DataFrame({h: i.shift(-h) for h in range(1, 13)})
    EP = M + 0.3 * rng.standard_normal(M.shape)
    r = criterion2(EP, M, i, pd.Series(True, index=idx))
    assert r["p"] < 0.05 and r["passed"] is False


def test_criterion3_profits_from_a_true_signal():
    G, M, v = _toy(signal=True)
    r = criterion3(G, M, v)
    assert r["pnl_bp"] > 0 and r["sharpe"] > 0.3


def test_deflated_sharpe_monotone():
    a = deflated_sharpe(0.05, 200, 0.0, 3.0, [0.05, 0.02, 0.01, 0.0])
    b = deflated_sharpe(0.20, 200, 0.0, 3.0, [0.20, 0.02, 0.01, 0.0])
    assert 0 <= a < b <= 1
