import numpy as np
import pandas as pd

from policypath.dataset import _flags, asof_monthly, build_boe, build_ecb, expanding_zscore


def test_asof_lag():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-10-01", "2026-11-01"]))
    months = pd.period_range("2026-09", "2026-12", freq="M")
    a0 = asof_monthly(s, months, lag=0)
    a1 = asof_monthly(s, months, lag=1)
    assert np.isnan(a0["2026-09"]) and a0["2026-10"] == 1 and a0["2026-11"] == 2
    assert np.isnan(a1["2026-10"]) and a1["2026-11"] == 1 and a1["2026-12"] == 2


def test_esi_zscore_ignores_rebasing():
    """The ESI is re-based (long-term mean 100) when its reference period changes; the
    real-time z-score must not move under an affine rescaling of the whole history."""
    rng = np.random.default_rng(0)
    x = pd.Series(100 + 10 * rng.standard_normal(200))
    z1 = expanding_zscore(x, 36)
    z2 = expanding_zscore(1.07 * x - 4.0, 36)
    assert np.allclose(z1.dropna(), z2.dropna())


def test_flags_exclude_month_after_window():
    months = pd.period_range("2022-05", "2022-10", freq="M")
    f = _flags("ECB", months)
    assert f.loc[pd.Period("2022-07", "M"), "elb"]
    assert not f.loc[pd.Period("2022-08", "M"), "elb"]
    assert f.loc[pd.Period("2022-08", "M"), "excl"]          # i_{t-1} still at the bound
    assert not f.loc[pd.Period("2022-09", "M"), "excl"]


def _daily(start, end, value):
    idx = pd.bdate_range(start, end)
    return pd.Series(value, index=idx, dtype=float)


def test_build_ecb_synthetic():
    idx = pd.bdate_range("2018-01-01", "2021-06-30")
    sv = pd.DataFrame({"BETA0": 1.0, "BETA1": -1.2, "BETA2": 0.5, "BETA3": 0.1, "TAU1": 1.5, "TAU2": 5.0},
                      index=idx)
    raw = {"svensson": sv,
           "eonia": _daily("2018-01-01", "2019-10-01", -0.36),
           "estr": _daily("2019-10-02", "2021-06-30", -0.55),
           "dfr": _daily("2018-01-01", "2021-06-30", -0.50),
           "spf_infl_12m": pd.Series(1.4, index=pd.period_range("2018Q1", "2021Q2", freq="Q").to_timestamp()),
           "spf_infl_24m": pd.Series(1.5, index=pd.period_range("2018Q1", "2021Q2", freq="Q").to_timestamp()),
           "spf_gdp_12m": pd.Series(1.6, index=pd.period_range("2018Q1", "2021Q2", freq="Q").to_timestamp()),
           "spf_gdp_lt": pd.Series(1.4, index=pd.period_range("2018Q1", "2021Q2", freq="Q").to_timestamp()),
           "esi": pd.Series(100 + np.sin(np.arange(120) / 6), index=pd.date_range("2011-07-01", periods=120, freq="MS"))}
    p = build_ecb(raw)
    mon = p.monthly
    # after the switch, the rule rate is the EONIA equivalent: €STR + 8.5 bp
    assert abs(mon.loc[pd.Period("2020-06", "M"), "i"] - (-0.55 + 0.085)) < 1e-9
    assert p.M.loc[pd.Period("2020-06", "M")].notna().all()
    # the market path is anchored on today's rule rate: m = A - f(0) + i (+ spread effects)
    assert abs(mon.loc[pd.Period("2020-06", "M"), "g"] - 0.2) < 1e-12
    assert np.allclose(p.pi_path.loc[pd.Period("2020-06", "M"), 12], 1.5)


def test_build_boe_with_mpr():
    idx = pd.bdate_range("2023-01-02", "2026-11-30")
    mats = np.array([1, 3, 6, 12, 18, 24]) / 12
    grid = pd.DataFrame(np.tile(np.linspace(4.0, 3.6, len(mats)), (len(idx), 1)), index=idx, columns=mats)
    raw = {"bank_rate": pd.Series(4.0, index=idx), "sonia": pd.Series(3.97, index=idx), "ois": grid,
           "gilt": None, "gdp_monthly": pd.Series(100 * 1.001 ** np.arange(240),
                                                   index=pd.date_range("2006-01-01", periods=240, freq="MS"))}
    mpr = pd.DataFrame({"vintage_date": pd.to_datetime(["2026-11-05"] * 3), "horizon_q": [1, 4, 8],
                        "cpi": [4.5, 5.0, 3.0], "gdp": [1.0, 1.2, 1.5]})
    p = build_boe(raw, mpr=mpr)
    t = pd.Period("2026-11", "M")
    assert abs(p.monthly.loc[t, "pi_e"] - 5.0) < 1e-9            # 4 quarters = 12 months ahead
    assert abs(p.pi_path.loc[t, 12] - 3.0) < 1e-9                # 24 months ahead
    assert p.M.loc[t].notna().all()
    assert not p.monthly.loc[t, "fallback"]
