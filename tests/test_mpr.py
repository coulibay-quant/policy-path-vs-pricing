"""BoE projections by vintage (fan-chart workbooks + Report tables)."""
import io

import numpy as np
import pandas as pd

from policypath import mpr


def _workbook() -> bytes:
    """Same layout as the Bank's cpiinternet.xls: quarters in a header row, blocks of
    Mode/Median/... rows, market-rate rows labelled 'Market Mode'."""
    quarters = ["2004Q1", "2004Q2", "2004Q3", "2004Q4", "2005Q1", "2005Q2"]
    rows = [["MPC Forecasts", None, None, None] + [None] * 6,
            ["IR Date", None, "Interest Rate", None] + quarters]
    rows += [[None, None, None, "Mode", 1.3, 1.6, 1.6, 1.7, None, None],
             [2004, "February", 4, "Median", 1.3, 1.6, 1.6, 1.7, None, None],
             [None, None, None, "Market Mode", 1.3, 1.5, 1.5, 1.6, None, None],
             [None, None, None, "Mode", None, 1.5, 1.6, 1.8, 1.9, 2.0],
             [None, "May", 4.25, "Median", None, 1.5, 1.6, 1.8, 1.9, 2.0]]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame([["notes"]]).to_excel(w, sheet_name="Notes", header=False, index=False)
        pd.DataFrame(rows).to_excel(w, sheet_name="CPI Forecast", header=False, index=False)
    return buf.getvalue()


def test_parse_fan_workbook_prefers_market_rates():
    df = mpr.parse_fan_workbook(_workbook())
    feb = df[df["vintage_q"] == pd.Period("2004Q1", "Q")].set_index("target_q")["value"]
    assert feb[pd.Period("2004Q2", "Q")] == 1.5                    # market mode, not 1.6
    may = df[df["vintage_q"] == pd.Period("2004Q2", "Q")].set_index("target_q")["value"]
    assert may[pd.Period("2005Q2", "Q")] == 2.0 and len(may) == 5     # constant rates only


def test_recent_table_horizons_and_vintages():
    t = mpr.recent_table()
    nov26 = t[t["vintage_date"] == pd.Timestamp("2026-11-15")].set_index("horizon_q")
    assert nov26.loc[4, "cpi"] == 4.0 and nov26.loc[0, "gdp"] == 2.2
    jul26 = t[t["vintage_date"] == pd.Timestamp("2026-07-15")]
    assert sorted(jul26["horizon_q"]) == [0, 1, 4, 5, 8, 9, 12]        # own table + parentheses
    assert t["vintage_date"].dt.month.isin([2, 5, 7, 8, 11]).all()
    assert not (t["vintage_date"].dt.to_period("M") == pd.Period("2026-04", "M")).any()  # scenarios only


def test_build_boe_uses_projection_vintages():
    from policypath.dataset import build_boe
    idx = pd.bdate_range("2023-01-02", "2026-11-30")
    mats = np.array([1, 3, 6, 12, 18, 24]) / 12
    grid = pd.DataFrame(np.tile(np.linspace(4.0, 3.6, len(mats)), (len(idx), 1)), index=idx, columns=mats)
    raw = {"bank_rate": pd.Series(4.0, index=idx), "sonia": pd.Series(3.97, index=idx), "ois": grid,
           "gilt": None, "gdp_monthly": pd.Series(100 * 1.001 ** np.arange(240),
                                                   index=pd.date_range("2006-01-01", periods=240, freq="MS"))}
    p = build_boe(raw, mpr=mpr.recent_table())
    t = pd.Period("2026-11", "M")
    assert abs(p.monthly.loc[t, "pi_e"] - 4.0) < 1e-9                 # Nov 2026 Report, 2027 Q4
    assert abs(p.monthly.loc[pd.Period("2026-08", "M"), "pi_e"] - (2.6 + (2.1 - 2.6) / 3)) < 1e-9
