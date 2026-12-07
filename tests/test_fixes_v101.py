"""Fixes from the first real-data session (v1.0.1)."""
import numpy as np
import pandas as pd

from policypath import data as D
from policypath.dataset import asof_monthly, spf_available
from policypath.pipeline import verdict


def test_spf_target_dates_move_back_to_publication():
    # October 2026 round: HICP 1y ahead dated Sep 2027, 2y ahead Sep 2028,
    # GDP 1y ahead (P9M) dated 2027-Q2, long term dated by the round itself (2026-Q4)
    nov = pd.Timestamp("2026-11-01")
    assert spf_available(pd.Series([2.0], index=[pd.Timestamp("2027-09-01")]), "spf_infl_12m").index[0] == nov
    assert spf_available(pd.Series([2.0], index=[pd.Timestamp("2028-09-01")]), "spf_infl_24m").index[0] == nov
    assert spf_available(pd.Series([1.1], index=[pd.Timestamp("2027-04-01")]), "spf_gdp_12m").index[0] == nov
    assert spf_available(pd.Series([1.3], index=[pd.Timestamp("2026-10-01")]), "spf_gdp_lt").index[0] == nov
    # first round of the survey (January 1999, target December 1999) -> February 1999
    assert spf_available(pd.Series([1.5], index=[pd.Timestamp("1999-12-01")]), "spf_infl_12m").index[0] \
        == pd.Timestamp("1999-02-01")


def test_spf_round_not_used_before_publication():
    s = spf_available(pd.Series([1.0, 2.0], index=pd.to_datetime(["2027-06-01", "2027-09-01"])), "spf_infl_12m")
    months = pd.period_range("2026-09", "2026-12", freq="M")
    a = asof_monthly(s, months)
    # July round (target June 2027) known from end-August; October round only from end-November
    assert a[pd.Period("2026-10", "M")] == 1.0
    assert a[pd.Period("2026-11", "M")] == 2.0


def test_esi_splice_keeps_new_composition():
    ea20 = pd.Series(96.7, index=pd.date_range("1985-01-01", "2025-12-01", freq="MS"))
    ea21 = pd.Series(97.0, index=pd.date_range("2024-01-01", "2026-11-01", freq="MS"))
    s = D.splice(ea21, ea20)
    assert s.index.max() == pd.Timestamp("2026-11-01") and s.index.min() == pd.Timestamp("1985-01-01")
    assert s["2024-06-01"] == 97.0 and s["2010-06-01"] == 96.7
    assert D.splice(None, ea20) is ea20


def test_ons_json_and_tolerant_csv():
    js = (b'{"years": [], "quarters": [], "months": [{"date": "2026 AUG", "value": "3.8"},'
          b'{"date": "2026 SEP", "value": "3.6"}, {"date": "2026 OCT", "value": ""}]}')
    s = D.parse_ons_json(js)
    assert list(s.values) == [3.8, 3.6] and s.index[-1] == pd.Timestamp("2026-09-01")
    csv_mixed_case = b'\xef\xbb\xbf"Title","CPI"\n"2026 Q3","3.2"\n"2026 Sep","3.4"\n'
    assert D.parse_ons_csv(csv_mixed_case).iloc[-1] == 3.4
    html = b"<!DOCTYPE html><html><head><title>Just a moment...</title>"
    try:
        D.parse_ons_csv(html)
        raise AssertionError("should fail")
    except ValueError as exc:
        assert "Just a moment" in str(exc)


def test_verdict_when_nothing_was_estimated():
    R = {(b, v): {"bank": b, "variant": v, "error": "trop peu de mois utilisables (0)"}
         for b in ("ECB", "BOE") for v in ("F", "F+N")}
    V = verdict(R)
    assert V.attrs["C1 réussi"] is False
    assert V.attrs["C3 réussi (les deux banques)"] is False


def test_stale_flag():
    old = pd.Timestamp.today().normalize() - pd.Timedelta(days=330)
    assert "ANCIENNE" in D._stale_flag("ea_esi", old)
    assert D._stale_flag("ecb_eonia", old) == ""
    assert D._stale_flag("ea_esi", pd.Timestamp.today().normalize()) == ""


def test_build_ecb_with_target_dated_spf():
    from policypath.dataset import build_ecb
    idx = pd.bdate_range("2018-01-01", "2021-06-30")
    sv = pd.DataFrame({"BETA0": 1.0, "BETA1": -1.2, "BETA2": 0.5, "BETA3": 0.1, "TAU1": 1.5, "TAU2": 5.0},
                      index=idx)
    rounds = pd.period_range("2017Q1", "2021Q2", freq="Q")
    code = pd.Series(np.arange(len(rounds), dtype=float), index=rounds)   # value = round number
    start = rounds.asfreq("M", how="start")
    raw = {"svensson": sv,
           "eonia": pd.Series(-0.36, index=pd.bdate_range("2018-01-01", "2019-10-01")),
           "estr": pd.Series(-0.55, index=pd.bdate_range("2019-10-02", "2021-06-30")),
           "dfr": pd.Series(-0.50, index=idx),
           # as the ECB stores them: by target period
           "spf_infl_12m": pd.Series(code.values, index=(start + 11).to_timestamp()),
           "spf_infl_24m": pd.Series(code.values, index=(start + 23).to_timestamp()),
           "spf_gdp_12m": pd.Series(code.values, index=(rounds + 2).to_timestamp()),
           "spf_gdp_lt": pd.Series(0.0, index=rounds.to_timestamp()),
           "esi": None}
    mon = build_ecb(raw).monthly
    q2 = code[pd.Period("2020Q2", "Q")]
    assert mon.loc[pd.Period("2020-04", "M"), "pi_e"] == q2 - 1      # April round not yet published
    assert mon.loc[pd.Period("2020-05", "M"), "pi_e"] == q2          # published by end-May
    assert mon.loc[pd.Period("2020-06", "M"), "g"] == q2
