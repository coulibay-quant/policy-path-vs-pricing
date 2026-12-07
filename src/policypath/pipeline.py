"""Runs the whole protocol for one bank and one variant, then the cross-bank verdict."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PROTOCOL
from .evaluation import (by_period, criterion1, criterion2, criterion3, deflated_sharpe, gap, holm)
from .rule import design, fit_ols, fit_tobit, long_run, model_paths, recursive_params, regressors

PERIODS = {
    "ECB": {"2004-2014": ("2004-09", "2014-05"), "2022-fin": ("2022-08", "2099-12")},
    "BOE": {"1997-2009": ("1997-06", "2009-02"), "2022-fin": ("2022-01", "2099-12")},
}


def _recursive_tobit(df: pd.DataFrame, variant: str, every: int = 12) -> pd.DataFrame:
    names = regressors(variant)
    out = pd.DataFrame(np.nan, index=df.index, columns=names)
    n_use = df["usable"].cumsum()
    last = None
    for t in range(len(df)):
        if n_use.iloc[t] < PROTOCOL.min_rule_months:
            continue
        if last is None or (t - last) >= every:
            sub = df.iloc[: t + 1]
            try:
                out.iloc[t] = fit_tobit(sub, variant).values
                last = t
            except Exception:  # noqa: BLE001
                pass
        elif last is not None:
            out.iloc[t] = out.iloc[last].values
    return out


def evaluate(panel, variant: str = "F", excl_col: str = "excl", tobit: bool = False,
             basis_alt: bool = False) -> dict:
    mon = panel.monthly
    df = design(mon, variant, excl_col)
    res = {"bank": panel.bank, "variant": variant, "excl": excl_col, "tobit": tobit, "basis_alt": basis_alt}
    if df["usable"].sum() < PROTOCOL.min_rule_months:
        names = {"y": "taux directeur", "i_lag": "taux retardé", "pi_gap": "inflation attendue",
                 "g": "croissance attendue", "gN": "signal mensuel"}
        empty = [names[c] for c in ["y"] + regressors(variant) if c in names and df[c].notna().sum() == 0]
        why = f" ; entrée(s) vide(s) : {', '.join(empty)}" if empty else ""
        res["error"] = f"trop peu de mois utilisables ({int(df['usable'].sum())}){why}"
        return res
    params, cov, ols = fit_ols(df, variant)
    res["coefficients"] = long_run(params, cov)
    res["params"], res["cov"], res["resid"] = params, cov, ols.resid
    res["n_obs"] = int(ols.nobs)
    rec = _recursive_tobit(df, variant) if tobit else recursive_params(df, variant)
    EP = model_paths(panel, rec, variant)
    M = panel.M.copy()
    if basis_alt and "basis_y025" in mon:
        M = M.add(mon["basis"] - mon["basis_y025"], axis=0)
    valid = (~mon[excl_col].astype(bool)) & EP[PROTOCOL.target_h].notna() & M[PROTOCOL.target_h].notna()
    G = {h: gap(EP, M, h) for h in PROTOCOL.gap_horizons}
    res.update(EP=EP, M=M, G=G, valid=valid, rec=rec)
    # outcomes (revisions, realised rate, trade P&L) never use a month that is not over yet
    M_out, i_out = M.copy(), mon["i"].copy()
    inc = incomplete_month(panel)
    if inc is not None and inc in M_out.index:
        M_out.loc[inc] = np.nan
        i_out.loc[inc] = np.nan
    res["mois_incomplet"] = str(inc) if inc is not None else None
    res["c1"] = {d: criterion1(G[PROTOCOL.target_h], M_out, valid, d) for d in PROTOCOL.deltas}
    res["c2"] = criterion2(EP, M_out, i_out, valid)
    res["c3"] = criterion3(G[PROTOCOL.target_h], M_out, valid)
    f = res["c1"][PROTOCOL.central_delta].get("forecasts")
    res["by_period"] = by_period(f, PERIODS[panel.bank]) if f is not None else None
    return res


def incomplete_month(panel):
    """The last month if its last curve date is before the month's last business day."""
    d = panel.daily
    idx = d["sv"].index if d.get("kind") == "svensson" and "sv" in d else d.get("grid", pd.DataFrame()).index
    if len(idx) == 0:
        return None
    last = pd.Timestamp(idx.max())
    month_end = pd.offsets.BMonthEnd().rollforward(last.normalize())
    return last.to_period("M") if last.normalize() < month_end else None


def verdict(results: dict) -> pd.DataFrame:
    """results: {(bank, variant): evaluate(...)}. Central test = variant F, delta = 1,
    Holm across the two banks; criterion 3 needs both banks; DSR over the 4 trials."""
    central = {b: results.get((b, "F")) for b in ("ECB", "BOE")}
    pv = {b: r["c1"][PROTOCOL.central_delta]["p"] for b, r in central.items() if r and "c1" in r}
    ok = holm(pv)
    sr_trials = [r["c3"].get("sharpe_mensuel", np.nan) for r in results.values() if r and "c3" in r]
    rows = []
    for b, r in central.items():
        if not r or "c1" not in r:
            rows.append({"banque": b, "statut": r.get("error", "non calculé") if r else "non calculé"})
            continue
        c1, c2, c3 = r["c1"][PROTOCOL.central_delta], r["c2"], r["c3"]
        dsr = (deflated_sharpe(c3["sharpe_mensuel"], c3["n"], c3["skew"], c3["kurt"], sr_trials)
               if np.isfinite(c3.get("sharpe_mensuel", np.nan)) else np.nan)
        rows.append({
            "banque": b,
            "C1 : CW": c1["cw"], "C1 : p": c1["p"], "C1 : R² HE %": 100 * c1["r2_oos"] if np.isfinite(c1["r2_oos"]) else np.nan,
            "C1 : pente": c1["slope"], "C1 : validé (Holm, pente > 0)": bool(ok.get(b, False) and c1["slope"] > 0),
            "C2 : DM": c2["dm"], "C2 : p": c2["p"], "C2 : réussi": c2["passed"],
            "C3 : Sharpe": c3.get("sharpe"), "C3 : P&L pb": c3.get("pnl_bp"), "C3 : DSR": dsr,
        })
    out = pd.DataFrame(rows).set_index("banque")
    # criterion 3 needs BOTH banks computed and passing (nothing computed is a failure)
    c3_both = all((b, "F") in results and "c3" in results[(b, "F")]
                  and bool(results[(b, "F")]["c3"].get("passed")) for b in ("ECB", "BOE"))
    out.attrs["C1 réussi"] = bool(out.get("C1 : validé (Holm, pente > 0)", pd.Series(dtype=bool)).any())
    out.attrs["C3 réussi (les deux banques)"] = bool(c3_both)
    return out


def latest_gaps(res: dict) -> pd.Series:
    """Most recent G(3), G(6), G(12) in bp."""
    out = {}
    for h, g in res["G"].items():
        g = g.dropna()
        out[f"G({h} mois)"] = float(g.iloc[-1]) if len(g) else np.nan
    last = res["G"][PROTOCOL.target_h].dropna()
    out["mois"] = str(last.index[-1]) if len(last) else None
    return pd.Series(out)
