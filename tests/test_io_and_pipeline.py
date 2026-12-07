import hashlib
import io

import numpy as np
import pandas as pd

from policypath import data as D
from policypath.pipeline import evaluate, verdict
from policypath.preview import preview_bank, write_preview
from policypath.workflow import load_panels


def test_parse_dates_formats():
    d = D._parse_dates(pd.Series(["2026-11-30", "2026-Q4", "2026-11", "2026 NOV", "30/11/2026"]))
    assert d[0] == pd.Timestamp("2026-11-30")
    assert d[1] == pd.Timestamp("2026-10-01")
    assert d[2] == pd.Timestamp("2026-11-01")
    assert d[3] == pd.Timestamp("2026-11-01")
    assert d[4] == pd.Timestamp("2026-11-30")


def test_parse_ecb_and_eurostat():
    ecb = b"KEY,FREQ,TIME_PERIOD,OBS_VALUE\nYC.B.X,B,2026-11-27,2.31\nYC.B.X,B,2026-11-30,2.33\n"
    s = D.parse_ecb_csv(ecb)
    assert len(s) == 2 and s.iloc[-1] == 2.33
    spf = b"KEY,FREQ,TIME_PERIOD,OBS_VALUE\nSPF,Q,2026-Q4,2.4\n"
    assert D.parse_ecb_csv(spf).index[0] == pd.Timestamp("2026-10-01")
    eu = b"DATAFLOW,LAST UPDATE,freq,indic,s_adj,geo,TIME_PERIOD,OBS_VALUE\nX,1,M,BS-ESI-I,SA,EA20,2026-10,96.9\n"
    assert D.parse_eurostat_csv(eu).iloc[0] == 96.9


def test_parse_boe_and_ons():
    boe = b"DATE,IUDBEDR,IUDSOIA\n05 Nov 2026,4.00,3.97\n06 Nov 2026,4.00,3.96\n"
    df = D.parse_boe_iadb(boe)
    assert df.index[0] == pd.Timestamp("2026-11-05") and df["IUDSOIA"].iloc[1] == 3.96
    ons = b'"Title","CPI"\n"CDID","D7G7"\n"2026","3.1"\n"2026 Q3","3.2"\n"2026 SEP","3.4"\n"2026 OCT","3.6"\n'
    s = D.parse_ons_csv(ons)
    assert list(s.values) == [3.4, 3.6]


def test_parse_boe_curve_workbook():
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "1. fwds, short end"
    ws.append(["UK OIS short end forwards"])
    ws.append(["years:", 1 / 12, 2 / 12, 3 / 12, 6 / 12, 1.0])
    ws.append([pd.Timestamp("2026-11-30").to_pydatetime(), 3.98, 3.95, 3.90, 3.80, 3.70])
    ws.append([pd.Timestamp("2026-12-01").to_pydatetime(), 3.97, 3.94, 3.89, 3.79, 3.69])
    buf = io.BytesIO()
    wb.save(buf)
    g = D.parse_boe_curve_workbook(buf.getvalue(), "fwd_short")
    assert g.shape == (2, 5) and abs(g.columns[-1] - 1.0) < 1e-12


def test_demo_end_to_end(tmp_path, monkeypatch):
    import policypath.preview as PV
    monkeypatch.setattr(PV, "OUTPUTS", tmp_path)
    P = load_panels(demo=True)
    R = {(b, v): evaluate(p, v) for b, p in P.items() for v in ("F", "F+N")}
    V = verdict(R)
    assert set(V.index) == {"ECB", "BOE"} and np.isfinite(V["C1 : p"]).all()
    pvs = [preview_bank(P[b], R[(b, "F")], day="2026-11-30") for b in P]
    w = write_preview(pvs)
    assert hashlib.sha256(w["path"].read_bytes()).hexdigest() == w["sha256"]


def test_robustness_options_run():
    p = load_panels(banks=("ECB",), demo=True)["ECB"]
    r1 = evaluate(p, "F", excl_col="excl2012")
    r2 = evaluate(p, "F", tobit=True)
    assert "c1" in r1 and "c1" in r2
