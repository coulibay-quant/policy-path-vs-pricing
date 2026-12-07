"""Monthly panels in real time, one per bank (theory note, sections 2-3 and 5.1).

Everything is "as of" the last business day of each month t: a value enters month t only if
it was published by then. Rates in percent.

Units. The rule is estimated on a policy-rate series i_t (ECB: EONIA-equivalent overnight rate,
i.e. EONIA, then €STR + 8.5 bp from 2 Oct 2019; BoE: Bank Rate). The market path is converted
to the same units with eq. (11): m = A - b - s_bar, where b = f(0) - overnight rate and
s_bar = 20-day mean of (overnight - i). For display in deposit-rate units (ECB), the
20-day mean of (i - deposit rate) is subtracted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import PROTOCOL, SPF_PUBLICATION_MONTH, elb_months
from .curves import (SV_PARAMS, Curve, basis_alert, basis_series, fixed_month_path, spread_series)

H = PROTOCOL.max_horizon


@dataclass
class Panel:
    bank: str
    monthly: pd.DataFrame                 # index PeriodIndex[M]
    M: pd.DataFrame                       # priced policy rate for months t+1..t+12 (rule units)
    pi_path: pd.DataFrame                 # expected inflation 12m ahead, seen at t, for t+j (j=0..12)
    g_path: pd.DataFrame
    gn_path: pd.DataFrame
    daily: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def curve_at(self, day: pd.Timestamp):
        """(Curve, basis, spread, policy rate, display offset, day used) on the last
        business day <= day with every input available."""
        d = self.daily
        if d.get("kind") == "svensson":
            sv = d["sv"].loc[:day].dropna()
            if sv.empty:
                return None
            day = sv.index[-1]
            curve = Curve(params=sv.iloc[-1].to_dict())
        else:
            grid = d["grid"].loc[:day].dropna(how="all")
            if grid.empty:
                return None
            day = grid.index[-1]
            row = grid.iloc[-1]
            curve = Curve(grid=(row.index.values.astype(float), row.values.astype(float)))
        b = _last(d["basis"], day, 0.0)
        s = _last(d["spread"], day, 0.0)
        i = _last(d["i"], day, np.nan)
        off = _last(d.get("display_offset"), day, 0.0)
        return curve, b, s, i, off, day


def _last(s: pd.Series | None, day, default):
    if s is None:
        return default
    s = s.loc[:day].dropna()
    return float(s.iloc[-1]) if len(s) else default


# ----------------------------------------------------------------------------- real-time helpers


# months to subtract from a target date to land inside the survey quarter (rolling horizons:
# HICP one year ahead ends 11 months after the survey starts, two years ahead 23 months; GDP
# one year ahead is the quarter two quarters after the survey quarter). LT is survey-dated.
SPF_TARGET_BACK = {"spf_infl_12m": 10, "spf_infl_24m": 22, "spf_gdp_12m": 6, "spf_gdp_lt": 0}


def spf_available(s: pd.Series | None, name: str) -> pd.Series | None:
    """Re-date an SPF series from its target period to its publication month.

    The ECB stores rolling-horizon SPF series by target period (e.g. the October 2026 round's
    one-year-ahead HICP forecast is dated September 2027). Each value is moved back to its
    survey quarter, then to the month in which the round is treated as published (end of the
    quarter's 2nd month, a safe date: rounds come out between the end of the 1st month and the
    start of the 2nd)."""
    if s is None or len(s) == 0:
        return s
    back = SPF_TARGET_BACK[name]
    idx = pd.DatetimeIndex(s.index) - pd.DateOffset(months=back)
    q = pd.PeriodIndex(idx, freq="Q")
    avail = q.asfreq("M", how="start") + SPF_PUBLICATION_MONTH
    out = pd.Series(np.asarray(s.values, dtype=float), index=avail.to_timestamp())
    return out.groupby(level=0).last()



def asof_monthly(s: pd.Series | None, months: pd.PeriodIndex, lag: int = 0) -> pd.Series:
    """Value known at the end of each month: an observation dated in month p becomes
    available at the end of month p + lag (survey results, data releases)."""
    if s is None or len(s) == 0:
        return pd.Series(np.nan, index=months)
    p = s.index.to_period("M") + lag
    avail = pd.Series(s.values, index=p).groupby(level=0).last()
    full = avail.reindex(avail.index.union(months)).sort_index().ffill()
    return full.reindex(months)


def expanding_zscore(x: pd.Series, min_obs: int) -> pd.Series:
    m = x.expanding(min_obs).mean()
    sd = x.expanding(min_obs).std()
    return (x - m) / sd


def expanding_ar1(x: pd.Series, min_obs: int) -> pd.Series:
    """AR(1) coefficient of x estimated on its own past at each date, clipped to [0, 0.99]."""
    out = pd.Series(np.nan, index=x.index)
    v = x.values
    for k in range(len(v)):
        y = v[1:k + 1]
        z = v[:k]
        ok = np.isfinite(y) & np.isfinite(z)
        if ok.sum() >= min_obs:
            zc, yc = z[ok] - z[ok].mean(), y[ok] - y[ok].mean()
            out.iloc[k] = float(np.clip((zc @ yc) / (zc @ zc), 0.0, 0.99))
    return out


def month_end_days(index: pd.DatetimeIndex, months: pd.PeriodIndex) -> dict:
    """Last available business day of each month."""
    ser = pd.Series(index, index=index)
    last = ser.groupby(index.to_period("M")).max()
    return {p: last.get(p) for p in months if p in last.index}


def _flags(bank: str, months: pd.PeriodIndex) -> pd.DataFrame:
    elb = months.isin(elb_months(bank))
    elb12 = months.isin(elb_months(bank, robust_2012=True))
    df = pd.DataFrame({"elb": elb, "elb2012": elb12}, index=months)
    # a month is excluded when i_t or i_{t-1} is at the bound
    df["excl"] = df["elb"] | df["elb"].shift(1, fill_value=False)
    df["excl2012"] = df["elb2012"] | df["elb2012"].shift(1, fill_value=False)
    return df


def _market_matrix(months, days: dict, curve_for_day, basis: pd.Series, spread: pd.Series):
    rows, alerts, bas = {}, {}, {}
    for p in months:
        d = days.get(p)
        if d is None:
            continue
        c = curve_for_day(d)
        if c is None:
            continue
        b = float(basis.get(d, np.nan)) if basis is not None else 0.0
        s = float(spread.get(d, np.nan)) if spread is not None else 0.0
        if not np.isfinite(b):
            b = 0.0
        if not np.isfinite(s):
            s = 0.0
        rows[p] = fixed_month_path(c, d, b, s).values
        bas[p] = b
    M = pd.DataFrame.from_dict(rows, orient="index", columns=range(1, H + 1))
    M.index = pd.PeriodIndex(M.index, freq="M")
    return M.reindex(months), pd.Series(bas).reindex(months)


# ----------------------------------------------------------------------------- ECB


def build_ecb(raw: dict, end: str | None = None) -> Panel:
    notes = []
    start = pd.Period(PROTOCOL.est_start["ECB"], "M")
    eonia, estr, dfr = raw.get("eonia"), raw.get("estr"), raw.get("dfr")
    cut = pd.Timestamp(PROTOCOL.estr_start)
    parts_o, parts_i = [], []
    if eonia is not None:
        e = eonia[eonia.index < cut] if estr is not None else eonia
        parts_o.append(e)
        parts_i.append(e)
    if estr is not None:
        parts_o.append(estr[estr.index >= cut])
        parts_i.append(estr[estr.index >= cut] + PROTOCOL.eonia_estr_spread)
    if not parts_i:
        raise RuntimeError("BCE : ni EONIA ni €STR disponibles")
    o = pd.concat(parts_o).sort_index()
    o = o[~o.index.duplicated()]
    i_d = pd.concat(parts_i).sort_index()
    i_d = i_d[~i_d.index.duplicated()]

    last = pd.Timestamp(end) if end else i_d.index.max()
    months = pd.period_range(start, last.to_period("M"), freq="M")
    monthly = pd.DataFrame(index=months)
    monthly["i"] = i_d.groupby(i_d.index.to_period("M")).mean().reindex(months)

    sv = raw.get("svensson")
    daily = {"kind": "svensson", "i": i_d}
    if sv is not None and len(sv):
        sv = sv[list(SV_PARAMS)].dropna().sort_index()
        f0 = sv["BETA0"] + sv["BETA1"]
        b = basis_series(f0, o)
        s = spread_series(o, i_d)
        disp = spread_series(i_d, dfr) if dfr is not None else None
        days = month_end_days(b.index, months)
        M, bas = _market_matrix(months, days,
                                lambda d: Curve(params=sv.loc[d].to_dict()) if d in sv.index else None,
                                b, s)
        monthly["basis"] = bas
        monthly["basis_alert"] = basis_alert(b).groupby(b.index.to_period("M")).last().reindex(months)
        # robustness: basis measured with the 3-month zero rate instead of f(0)
        from .curves import sv_zero
        y025 = pd.Series(sv_zero(0.25, *[sv[k].values for k in SV_PARAMS]), index=sv.index)
        b_alt = basis_series(y025, o)
        monthly["basis_y025"] = pd.Series({p: b_alt.get(d, np.nan) for p, d in days.items()}).reindex(months)
        daily.update(sv=sv, basis=b, spread=s, display_offset=disp)
    else:
        notes.append("Courbe de Svensson absente : pas de chemin de marché.")
        M = pd.DataFrame(np.nan, index=months, columns=range(1, H + 1))

    spf = {k: spf_available(raw.get(k), k) for k in SPF_TARGET_BACK}
    pi12 = asof_monthly(spf["spf_infl_12m"], months)
    pi24 = asof_monthly(spf["spf_infl_24m"], months)
    g12 = asof_monthly(spf["spf_gdp_12m"], months)
    glt = asof_monthly(spf["spf_gdp_lt"], months)
    for k, lab in (("spf_infl_12m", "inflation à 1 an"), ("spf_gdp_12m", "croissance à 1 an"),
                   ("spf_gdp_lt", "croissance à long terme")):
        if spf[k] is None or not len(spf[k]):
            notes.append(f"SPF {lab} absent : la règle BCE ne peut pas être estimée.")
    monthly["pi_e"] = pi12
    monthly["pi_e24"] = pi24
    monthly["g"] = g12 - glt

    esi = raw.get("esi")
    if esi is not None and len(esi):
        esi_m = esi.groupby(esi.index.to_period("M")).last()
        z = expanding_zscore(esi_m, PROTOCOL.esi_min_obs)
        phi = expanding_ar1(z, PROTOCOL.esi_min_obs)
        monthly["gN"] = z.reindex(months)
        monthly["gN_phi"] = phi.reindex(months)
    else:
        notes.append("ESI absent : variante F+N indisponible pour la BCE.")
        monthly["gN"] = np.nan
        monthly["gN_phi"] = np.nan

    j = np.arange(H + 1)
    pi24f = monthly["pi_e24"].fillna(monthly["pi_e"])
    pi_path = pd.DataFrame(monthly["pi_e"].values[:, None]
                           + (pi24f - monthly["pi_e"]).values[:, None] * (j / 12.0)[None, :],
                           index=months, columns=j)
    g_path = pd.DataFrame(np.repeat(monthly["g"].values[:, None], H + 1, axis=1), index=months, columns=j)
    gn_path = pd.DataFrame(monthly["gN"].values[:, None] * monthly["gN_phi"].fillna(0).values[:, None] ** j[None, :],
                           index=months, columns=j)
    monthly = monthly.join(_flags("ECB", months))
    monthly["fallback"] = False
    return Panel("ECB", monthly, M, pi_path, g_path, gn_path, daily, notes)


# ----------------------------------------------------------------------------- BoE


def _ons_growth_3m3m(gdp_m: pd.Series) -> pd.Series:
    a = gdp_m.rolling(3).mean()
    return ((a / a.shift(3)) ** 4 - 1) * 100


def build_boe(raw: dict, mpr: pd.DataFrame | None = None, end: str | None = None) -> Panel:
    notes = []
    start = pd.Period(PROTOCOL.est_start["BOE"], "M")
    br, sonia = raw.get("bank_rate"), raw.get("sonia")
    if br is None:
        raise RuntimeError("BoE : Bank Rate indisponible")
    last = pd.Timestamp(end) if end else br.index.max()
    months = pd.period_range(start, last.to_period("M"), freq="M")
    monthly = pd.DataFrame(index=months)
    monthly["i"] = br.groupby(br.index.to_period("M")).mean().reindex(months)

    ois, gilt = raw.get("ois"), raw.get("gilt")
    spread = spread_series(sonia, br) if sonia is not None else None
    daily = {"kind": "grid", "i": br, "spread": spread}
    grids = [g for g in (ois, gilt) if g is not None and len(g)]
    if grids:
        # OIS wins on days where it exists; gilt only fills earlier days
        grid = ois if ois is not None else gilt
        kind = pd.Series("OIS" if ois is not None else "gilt", index=grid.index)
        if ois is not None and gilt is not None:
            extra = gilt.loc[gilt.index < ois.index.min()]
            grid = pd.concat([extra.reindex(columns=ois.columns.union(extra.columns)),
                              ois.reindex(columns=ois.columns.union(extra.columns))]).sort_index()
            kind = pd.Series(["gilt"] * len(extra) + ["OIS"] * len(ois), index=grid.index)
        f0 = grid.apply(lambda r: r.dropna().iloc[0] if r.notna().any() else np.nan, axis=1)
        basis = (f0 - sonia.reindex(f0.index)).where(kind == "gilt", 0.0) if sonia is not None else \
            pd.Series(0.0, index=grid.index)
        days = month_end_days(grid.dropna(how="all").index, months)

        def cfd(d):
            row = grid.loc[d].dropna()
            return Curve(grid=(row.index.values.astype(float), row.values.astype(float))) if len(row) >= 2 else None
        M, bas = _market_matrix(months, days, cfd, basis, spread)
        monthly["basis"] = bas
        monthly["curve_kind"] = kind.groupby(kind.index.to_period("M")).last().reindex(months)
        monthly["basis_alert"] = basis_alert(basis).groupby(basis.index.to_period("M")).last().reindex(months)
        daily.update(grid=grid, basis=basis)
    else:
        notes.append("Courbes OIS/gilts absentes : pas de chemin de marché.")
        M = pd.DataFrame(np.nan, index=months, columns=range(1, H + 1))

    gdp = raw.get("gdp_monthly")
    growth_lr = None
    if gdp is not None and len(gdp):
        gdp_m = gdp.groupby(gdp.index.to_period("M")).last()
        yoy = (gdp_m.rolling(3).mean() / gdp_m.rolling(3).mean().shift(12) - 1) * 100
        growth_lr = yoy.rolling(120, min_periods=60).mean()
        g33 = _ons_growth_3m3m(gdp_m)
        gn = g33 - g33.rolling(120, min_periods=60).mean()
        monthly["gN"] = asof_monthly(gn.to_timestamp(), months, lag=2)
        phi = expanding_ar1(gn.dropna(), PROTOCOL.esi_min_obs)
        monthly["gN_phi"] = asof_monthly(phi.to_timestamp(), months, lag=2)
    else:
        notes.append("PIB mensuel de l'ONS absent : variante F+N indisponible pour la BoE.")
        monthly["gN"] = np.nan
        monthly["gN_phi"] = np.nan
    lr_asof = asof_monthly(growth_lr.to_timestamp() if growth_lr is not None else None, months, lag=2)
    gq = raw.get("gdp_quarterly")
    if gq is not None and len(gq):
        # 10-year (40-quarter) average of realised four-quarter growth, from quarterly GDP; a
        # quarter is known about 6 weeks after it ends (first estimate): dated by its first
        # month, it enters 4 months later
        gq = gq.groupby(pd.DatetimeIndex(gq.index).to_period("Q")).last()
        yoy_q = (gq / gq.shift(4) - 1) * 100
        lr_q = yoy_q.rolling(40, min_periods=40).mean().dropna()
        lr_asof = asof_monthly(lr_q.to_timestamp(), months, lag=4)

    j = np.arange(H + 1)
    if mpr is not None and len(mpr):
        pi_path = pd.DataFrame(np.nan, index=months, columns=j)
        gg_path = pd.DataFrame(np.nan, index=months, columns=j)
        for p in months:
            me = p.to_timestamp(how="end")
            v = mpr[mpr["vintage_date"] <= me]
            if v.empty:
                continue
            vd = v["vintage_date"].max()
            cur = v[v["vintage_date"] == vd].sort_values("horizon_q")
            hm = cur["horizon_q"].values * 3.0
            elapsed = (p - vd.to_period("M")).n
            x = j + 12 + elapsed
            okc = cur["cpi"].notna().values
            if okc.sum() >= 2:
                pi_path.loc[p] = np.interp(x, hm[okc], cur["cpi"].values[okc])
            if "gdp" in cur and cur["gdp"].notna().sum() >= 2:
                ok = cur["gdp"].notna().values
                gg_path.loc[p] = np.interp(x, hm[ok], cur["gdp"].values[ok])
        monthly["pi_e"] = pi_path[0]
        g_path = gg_path.sub(lr_asof, axis=0)
        monthly["g"] = g_path[0]
        monthly["fallback"] = False
    else:
        notes.append("Projections du MPR absentes : repli sur l'IPC réalisé et l'écart de chômage "
                     "(fichier data/raw/manual/boe_mpr_projections.csv à remplir).")
        monthly["pi_e"] = asof_monthly(raw.get("cpi_yoy"), months, lag=1)
        if raw.get("cpi_yoy") is None or raw.get("unemployment") is None:
            notes.append("IPC ou chômage de l'ONS absent : la règle BoE ne peut pas être estimée.")
        u = raw.get("unemployment")
        if u is not None and len(u):
            um = u.groupby(u.index.to_period("M")).last()
            ugap = -(um - um.rolling(120, min_periods=60).mean())
            # LFS rates are 3-month averages dated by their middle month (Jun-Aug -> Jul) and
            # published about 6 weeks after the window ends (mid-October): lag 3
            monthly["g"] = asof_monthly(ugap.to_timestamp(), months, lag=3)
        else:
            monthly["g"] = np.nan
        pi_path = pd.DataFrame(np.repeat(monthly["pi_e"].values[:, None], H + 1, axis=1), index=months, columns=j)
        g_path = pd.DataFrame(np.repeat(monthly["g"].values[:, None], H + 1, axis=1), index=months, columns=j)
        monthly["fallback"] = True
    gn_path = pd.DataFrame(monthly["gN"].values[:, None] * monthly["gN_phi"].fillna(0).values[:, None] ** j[None, :],
                           index=months, columns=j)
    monthly = monthly.join(_flags("BOE", months))
    return Panel("BOE", monthly, M, pi_path, g_path, gn_path, daily, notes)
