"""Bank of England projections (Inflation Report / Monetary Policy Report), by vintage.

The BoE rule (theory note, section 2.2) uses the MPC's projection of four-quarter CPI inflation
and four-quarter GDP growth, vintage by vintage. Three public sources are combined:

1. Fan-chart parameter workbooks, one per variable, that the Bank published until about 2014
   (`rpixinternet.xls`: RPIX, Aug 1997 - Feb 2004; `cpiinternet.xls`: CPI, Feb 2004 - Nov 2013;
   `gdpinternet.xls`: GDP growth). They are no longer on the Bank's site: the downloader tries
   the old addresses, then copies kept by the Internet Archive. For each vintage the mode under
   market interest rates is used when it exists, otherwise the mode under constant rates.
   RPIX projections are shifted by -0.5 pp so that the gap to target is preserved (RPIX target
   2.5%, CPI target 2%).
2. The forecast-summary tables of the Reports from November 2021 to November 2026, typed in
   below (own projection, plus the previous Report's projection that each table shows in
   parentheses). The April 2026 Report published scenarios only, without a central projection.
3. Any manual file data/raw/manual/boe_mpr_projections.csv, which overrides everything.

Output columns: vintage_date, horizon_q (quarters after the vintage quarter), cpi, gdp, source.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from .config import DATA_MANUAL, DATA_RAW

FAN_FILES = {"rpix": "rpixinternet.xls", "cpi": "cpiinternet.xls", "gdp": "gdpinternet.xls"}
_OLD_PATHS = ["http://www.bankofengland.co.uk/publications/Documents/inflationreport/{f}",
              "http://www.bankofengland.co.uk/publications/inflationreport/{f}",
              "http://www.bankofengland.co.uk/inflationreport/{f}"]
_WAYBACK = "https://web.archive.org/web/{ts}id_/{url}"
_STAMPS = ("2018", "2016", "2014", "2012", "2010", "2008", "2006")
# a copy is complete once it reaches these vintages (the Bank stopped updating the files)
_COMPLETE = {"rpix": "2004Q1", "cpi": "2013Q4", "gdp": "2013Q4"}
_QLABEL = r"(\d{2}|\d{4})\s?Q([1-4])"


def _quarter(label) -> pd.Period | None:
    """'2004Q1', '2004 Q1' or '97Q3' (two-digit years in the oldest workbooks)."""
    import re
    m = re.fullmatch(_QLABEL, str(label).strip())
    if not m:
        return None
    y = int(m.group(1))
    if y < 100:
        y += 1900 if y >= 50 else 2000
    return pd.Period(f"{y}Q{m.group(2)}", "Q")
RPIX_TO_CPI = -0.5

# Forecast-summary tables (four-quarter rates). (vintage quarter, publication month, target
# quarter, GDP, CPI, Report the numbers are read from). Figures in parentheses in a Report are
# the previous Report's projections for the same quarters.
RECENT = [
    ("2021Q4", 11, "2022Q1", 9.5, 4.6, "MPR Feb 2022 (Nov 2021 in parentheses)"),
    ("2021Q4", 11, "2023Q1", 2.1, 3.3, "MPR Feb 2022 (Nov 2021 in parentheses)"),
    ("2021Q4", 11, "2024Q1", 1.0, 2.1, "MPR Feb 2022 (Nov 2021 in parentheses)"),
    ("2022Q1", 2, "2022Q1", 7.8, 5.7, "MPR Feb 2022"),
    ("2022Q1", 2, "2023Q1", 1.8, 5.2, "MPR Feb 2022"),
    ("2022Q1", 2, "2024Q1", 1.1, 2.1, "MPR Feb 2022"),
    ("2022Q1", 2, "2025Q1", 0.9, 1.6, "MPR Feb 2022"),
    ("2022Q1", 2, "2022Q2", 3.2, 7.0, "MPR May 2022 (Feb 2022 in parentheses)"),
    ("2022Q1", 2, "2023Q2", 1.2, 3.5, "MPR May 2022 (Feb 2022 in parentheses)"),
    ("2022Q1", 2, "2024Q2", 1.0, 1.9, "MPR May 2022 (Feb 2022 in parentheses)"),
    ("2022Q2", 5, "2022Q2", 3.2, 9.1, "MPR May 2022"),
    ("2022Q2", 5, "2023Q2", 0.0, 6.6, "MPR May 2022"),
    ("2022Q2", 5, "2024Q2", 0.2, 2.1, "MPR May 2022"),
    ("2022Q2", 5, "2025Q2", 0.7, 1.3, "MPR May 2022"),
    ("2022Q3", 8, "2022Q4", 0.1, 13.1, "MPR Nov 2022 (Aug 2022 in parentheses)"),
    ("2022Q3", 8, "2023Q4", -1.2, 5.5, "MPR Nov 2022 (Aug 2022 in parentheses)"),
    ("2022Q3", 8, "2024Q4", 0.1, 1.4, "MPR Nov 2022 (Aug 2022 in parentheses)"),
    ("2022Q4", 11, "2022Q4", 0.2, 10.9, "MPR Nov 2022"),
    ("2022Q4", 11, "2023Q4", -1.9, 5.2, "MPR Nov 2022"),
    ("2022Q4", 11, "2024Q4", -0.1, 1.4, "MPR Nov 2022"),
    ("2022Q4", 11, "2025Q4", 0.7, 0.0, "MPR Nov 2022"),
    ("2023Q1", 2, "2023Q2", -0.7, 8.5, "MPR May 2023 (Feb 2023 in parentheses)"),
    ("2023Q1", 2, "2024Q2", -0.3, 1.0, "MPR May 2023 (Feb 2023 in parentheses)"),
    ("2023Q1", 2, "2025Q2", 0.2, 0.8, "MPR May 2023 (Feb 2023 in parentheses)"),
    ("2023Q2", 5, "2023Q2", 0.0, 8.2, "MPR May 2023"),
    ("2023Q2", 5, "2024Q2", 0.9, 3.4, "MPR May 2023"),
    ("2023Q2", 5, "2025Q2", 0.7, 1.1, "MPR May 2023"),
    ("2023Q2", 5, "2026Q2", 1.1, 1.2, "MPR May 2023"),
    ("2023Q3", 8, "2023Q4", 0.9, 4.9, "MPR Nov 2023 (Aug 2023 in parentheses)"),
    ("2023Q3", 8, "2024Q4", 0.1, 2.5, "MPR Nov 2023 (Aug 2023 in parentheses)"),
    ("2023Q3", 8, "2025Q4", 0.5, 1.6, "MPR Nov 2023 (Aug 2023 in parentheses)"),
    ("2023Q4", 11, "2023Q4", 0.6, 4.6, "MPR Nov 2023"),
    ("2023Q4", 11, "2024Q4", 0.0, 3.1, "MPR Nov 2023"),
    ("2023Q4", 11, "2025Q4", 0.4, 1.9, "MPR Nov 2023"),
    ("2023Q4", 11, "2026Q4", 1.1, 1.5, "MPR Nov 2023"),
    ("2024Q1", 2, "2024Q2", 0.1, 2.0, "MPR May 2024 (Feb 2024 in parentheses)"),
    ("2024Q1", 2, "2025Q2", 0.6, 2.7, "MPR May 2024 (Feb 2024 in parentheses)"),
    ("2024Q1", 2, "2026Q2", 1.0, 2.2, "MPR May 2024 (Feb 2024 in parentheses)"),
    ("2024Q2", 5, "2024Q2", 0.2, 2.0, "MPR May 2024"),
    ("2024Q2", 5, "2025Q2", 0.9, 2.6, "MPR May 2024"),
    ("2024Q2", 5, "2026Q2", 1.2, 1.9, "MPR May 2024"),
    ("2024Q2", 5, "2027Q2", 1.6, 1.6, "MPR May 2024"),
    ("2024Q3", 8, "2024Q4", 2.0, 2.7, "MPR Nov 2024 (Aug 2024 in parentheses)"),
    ("2024Q3", 8, "2025Q4", 0.9, 2.2, "MPR Nov 2024 (Aug 2024 in parentheses)"),
    ("2024Q3", 8, "2026Q4", 1.5, 1.6, "MPR Nov 2024 (Aug 2024 in parentheses)"),
    ("2024Q4", 11, "2024Q4", 1.7, 2.4, "MPR Nov 2024"),
    ("2024Q4", 11, "2025Q4", 1.7, 2.7, "MPR Nov 2024"),
    ("2024Q4", 11, "2026Q4", 1.1, 2.2, "MPR Nov 2024"),
    ("2024Q4", 11, "2027Q4", 1.4, 1.8, "MPR Nov 2024"),
    ("2025Q1", 2, "2025Q2", 0.3, 3.5, "MPR May 2025 (Feb 2025 in parentheses)"),
    ("2025Q1", 2, "2026Q2", 1.5, 2.6, "MPR May 2025 (Feb 2025 in parentheses)"),
    ("2025Q1", 2, "2027Q2", 1.4, 2.2, "MPR May 2025 (Feb 2025 in parentheses)"),
    ("2025Q2", 5, "2025Q2", 0.8, 3.4, "MPR May 2025"),
    ("2025Q2", 5, "2026Q2", 1.3, 2.4, "MPR May 2025"),
    ("2025Q2", 5, "2027Q2", 1.5, 1.9, "MPR May 2025"),
    ("2025Q2", 5, "2028Q2", 1.9, 1.9, "MPR May 2025"),
    ("2025Q3", 8, "2025Q4", 1.5, 3.6, "MPR Nov 2025 (Aug 2025 in parentheses)"),
    ("2025Q3", 8, "2026Q4", 1.3, 2.5, "MPR Nov 2025 (Aug 2025 in parentheses)"),
    ("2025Q3", 8, "2027Q4", 1.6, 2.0, "MPR Nov 2025 (Aug 2025 in parentheses)"),
    ("2025Q4", 11, "2025Q4", 1.4, 3.5, "MPR Nov 2025"),
    ("2025Q4", 11, "2026Q4", 1.4, 2.5, "MPR Nov 2025"),
    ("2025Q4", 11, "2027Q4", 1.7, 2.0, "MPR Nov 2025"),
    ("2025Q4", 11, "2028Q4", 1.8, 2.1, "MPR Nov 2025"),
    ("2025Q4", 11, "2026Q1", 1.1, 3.1, "MPR Feb 2026 (Nov 2025 in parentheses)"),
    ("2025Q4", 11, "2027Q1", 1.5, 2.2, "MPR Feb 2026 (Nov 2025 in parentheses)"),
    ("2025Q4", 11, "2028Q1", 1.8, 2.1, "MPR Feb 2026 (Nov 2025 in parentheses)"),
    ("2026Q1", 2, "2026Q1", 0.8, 3.0, "MPR Feb 2026"),
    ("2026Q1", 2, "2027Q1", 1.2, 1.7, "MPR Feb 2026"),
    ("2026Q1", 2, "2028Q1", 1.9, 1.8, "MPR Feb 2026"),
    ("2026Q1", 2, "2029Q1", 1.8, 2.0, "MPR Feb 2026"),
    # April 2026: scenarios only, no central projection
    ("2026Q3", 7, "2026Q3", 1.1, 2.9, "MPR Jul 2026"),
    ("2026Q3", 7, "2027Q3", 1.1, 2.6, "MPR Jul 2026"),
    ("2026Q3", 7, "2028Q3", 1.7, 1.8, "MPR Jul 2026"),
    ("2026Q3", 7, "2029Q3", 1.6, 1.9, "MPR Jul 2026"),
    ("2026Q3", 7, "2026Q4", 1.2, 3.2, "MPR Nov 2026 (Jul 2026 in parentheses)"),
    ("2026Q3", 7, "2027Q4", 1.4, 2.1, "MPR Nov 2026 (Jul 2026 in parentheses)"),
    ("2026Q3", 7, "2028Q4", 1.7, 1.9, "MPR Nov 2026 (Jul 2026 in parentheses)"),
    ("2026Q4", 11, "2026Q4", 2.2, 3.8, "MPR Nov 2026"),
    ("2026Q4", 11, "2027Q4", 1.0, 4.0, "MPR Nov 2026"),
    ("2026Q4", 11, "2028Q4", 1.4, 2.0, "MPR Nov 2026"),
    ("2026Q4", 11, "2029Q4", 1.6, 1.8, "MPR Nov 2026"),
]


def _vintage_date(q: pd.Period, month: int | None = None) -> pd.Timestamp:
    """Publication month of a Report (the day is not used: panels are monthly)."""
    m = month if month is not None else q.asfreq("M", how="start").month + 1   # Feb, May, Aug, Nov
    return pd.Timestamp(q.year, m, 15)


def recent_table() -> pd.DataFrame:
    rows = []
    for vq, month, tq, gdp, cpi, src in RECENT:
        v, t = pd.Period(vq, "Q"), pd.Period(tq, "Q")
        rows.append({"vintage_date": _vintage_date(v, month), "horizon_q": (t - v).n,
                     "cpi": cpi, "gdp": gdp, "source": src})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- fan-chart workbooks


def parse_fan_workbook(content: bytes) -> pd.DataFrame:
    """One row per (vintage quarter, target quarter): the projection's mode.

    Layout of the Bank's workbooks: a header row of quarters ('2004Q1', ...), then blocks of
    rows labelled Mode / Median / Mean / Uncertainty / Skew, for constant rates and, when they
    exist, 'Market Mode' etc. for market rates. The first filled column of a row is the
    vintage quarter (the Report's own quarter)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # pandas flags the xlrd engine (old .xls)
        xl = pd.ExcelFile(io.BytesIO(content))
    sheets = sorted(xl.sheet_names, key=lambda n: "forecast" not in n.lower())
    raw, hdr_row = None, None
    for sheet in sheets:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cand = pd.read_excel(xl, sheet_name=sheet, header=None)
        for r in range(min(len(cand), 30)):
            if sum(_quarter(x) is not None for x in cand.iloc[r]) >= 4:
                raw, hdr_row = cand, r
                break
        if raw is not None:
            break
    if raw is None:
        raise ValueError(f"aucune feuille avec une ligne de trimestres : {xl.sheet_names}")
    hdr = raw.iloc[hdr_row]
    qcols = {c: _quarter(hdr[c]) for c in raw.columns if _quarter(hdr[c]) is not None}
    stat_col = None
    for c in raw.columns[:6]:
        col = raw.iloc[hdr_row + 1:, c].astype(str).str.strip().str.lower()
        if col.isin(["mode", "market mode"]).any():
            stat_col = c
            break
    if stat_col is None:
        raise ValueError("colonne des statistiques introuvable")
    out = {}
    for r in range(hdr_row + 1, len(raw)):
        stat = str(raw.iloc[r, stat_col]).strip().lower()
        if stat not in ("mode", "market mode"):
            continue
        vals = {q: pd.to_numeric(raw.iloc[r, c], errors="coerce") for c, q in qcols.items()}
        vals = {q: v for q, v in vals.items() if pd.notna(v)}
        if not vals:
            continue
        vq = min(vals)
        kind = "market" if stat.startswith("market") else "constant"
        for q, v in vals.items():
            key = (vq, q)
            if kind == "market" or key not in out:      # market rates win over constant rates
                out[key] = (float(v), kind)
    rows = [{"vintage_q": k[0], "target_q": k[1], "value": v[0], "rates": v[1]} for k, v in out.items()]
    return pd.DataFrame(rows).sort_values(["vintage_q", "target_q"]).reset_index(drop=True)


def _get(url: str, timeout: int = 60) -> bytes:
    from .data import _get as get
    return get(url, timeout=timeout)


def fetch_fan_workbook(name: str, verbose: bool = True) -> bytes | None:
    """Manual copy > the most complete copy among the old Bank addresses and the Internet
    Archive's snapshots > local cache. The archived copies differ by date: the latest one
    holds the most vintages."""
    fname = FAN_FILES[name]
    manual = DATA_MANUAL / fname
    if manual.exists():
        if verbose:
            print(f"  boe_fan_{name:<8} fichier manuel {fname}")
        return manual.read_bytes()
    cache = DATA_RAW / "boe_fan" / fname
    best, best_last, best_src = None, None, None
    if cache.exists():
        try:
            best = cache.read_bytes()
            best_last, best_src = parse_fan_workbook(best)["vintage_q"].max(), "cache"
        except Exception:  # noqa: BLE001
            best = None
    target = pd.Period(_COMPLETE[name], "Q")
    marker = cache.with_suffix(".verifie")
    if best is not None and marker.exists() and \
            (pd.Timestamp.now() - pd.Timestamp(marker.stat().st_mtime, unit="s")).days < 30:
        if verbose:
            print(f"  boe_fan_{name:<8} cache (archives vérifiées il y a moins de 30 jours) : "
                  f"millésimes jusqu'à {best_last}")
        return best
    urls = [p.format(f=fname) for p in _OLD_PATHS]
    candidates = urls[:1] + [_WAYBACK.format(ts=ts, url=u) for ts in _STAMPS for u in urls]
    for url in candidates:
        if best_last is not None and best_last >= target:
            break
        try:
            content = _get(url, timeout=45)
        except Exception:  # noqa: BLE001
            continue
        if content[:4] not in (b"\xd0\xcf\x11\xe0", b"PK\x03\x04"):
            continue
        try:
            last = parse_fan_workbook(content)["vintage_q"].max()
        except Exception:  # noqa: BLE001
            continue
        if best_last is None or last > best_last:
            best, best_last = content, last
            best_src = "Internet Archive" if "web.archive.org" in url else "site de la BoE"
    if best is None:
        if verbose:
            print(f"  boe_fan_{name:<8} ÉCHEC : aucune copie trouvée")
        return None
    cache.parent.mkdir(parents=True, exist_ok=True)
    if best_src != "cache":
        cache.write_bytes(best)
    marker.write_text(pd.Timestamp.now().isoformat(), encoding="utf-8")
    if verbose:
        print(f"  boe_fan_{name:<8} {best_src} : millésimes jusqu'à {best_last}")
    return best


def fan_table(download: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Vintages from the fan-chart workbooks, in the output format."""
    parts = {}
    try:
        import xlrd  # noqa: F401  (old .xls workbooks)
    except ImportError:
        print("  boe_fan          module xlrd absent : dans le terminal de VS Code, lance "
              "« pip install xlrd », puis redémarre le noyau. Millésimes 1997-2013 ignorés.")
        return pd.DataFrame(columns=["vintage_date", "horizon_q", "cpi", "gdp", "source"])
    for name in FAN_FILES:
        content = fetch_fan_workbook(name, verbose) if download else _cached_fan(name)
        if content is None:
            continue
        df = parse_fan_workbook(content)
        if name == "rpix":
            df["value"] = df["value"] + RPIX_TO_CPI
        parts[name] = df
    infl = []
    if "rpix" in parts:
        r = parts["rpix"]
        infl.append(r[r["vintage_q"] < pd.Period("2004Q1", "Q")])
    if "cpi" in parts:
        infl.append(parts["cpi"])
    if not infl and "gdp" not in parts:
        return pd.DataFrame(columns=["vintage_date", "horizon_q", "cpi", "gdp", "source"])
    keys = ["vintage_q", "target_q"]
    inf = pd.concat(infl).rename(columns={"value": "cpi"})[keys + ["cpi"]] if infl else pd.DataFrame(columns=keys + ["cpi"])
    gdp = parts["gdp"].rename(columns={"value": "gdp"})[keys + ["gdp"]] if "gdp" in parts else pd.DataFrame(columns=keys + ["gdp"])
    df = inf.merge(gdp, on=keys, how="outer")
    df["vintage_date"] = [_vintage_date(q) for q in df["vintage_q"]]
    df["horizon_q"] = [(t - v).n for v, t in zip(df["vintage_q"], df["target_q"])]
    df["source"] = ["fan charts (RPIX - 0.5)" if v < pd.Period("2004Q1", "Q") else "fan charts"
                    for v in df["vintage_q"]]
    return df[["vintage_date", "horizon_q", "cpi", "gdp", "source"]]


def _cached_fan(name: str) -> bytes | None:
    for p in (DATA_MANUAL / FAN_FILES[name], DATA_RAW / "boe_fan" / FAN_FILES[name]):
        if p.exists():
            return p.read_bytes()
    return None


def build_projections(download: bool = True, verbose: bool = True) -> pd.DataFrame | None:
    """All vintages: fan charts up to 2013, typed tables from November 2021. Saved to
    data/raw/boe_mpr_projections_auto.csv."""
    fan = fan_table(download, verbose)
    rec = recent_table()
    df = pd.concat([fan[fan["vintage_date"] < rec["vintage_date"].min()], rec], ignore_index=True)
    df["vintage_date"] = pd.to_datetime(df["vintage_date"])
    df["horizon_q"] = df["horizon_q"].astype(int)
    for col in ("cpi", "gdp"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["cpi", "gdp"], how="all").sort_values(["vintage_date", "horizon_q"])
    if df.empty:
        return None
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_RAW / "boe_mpr_projections_auto.csv", index=False)
    if verbose:
        v = df.groupby("vintage_date")
        print(f"  boe_mpr          {v.ngroups} millésimes ({df['vintage_date'].min():%m/%Y} - "
              f"{df['vintage_date'].max():%m/%Y}), dont {df.loc[df['cpi'].notna(), 'vintage_date'].nunique()} avec "
              f"l'inflation et {df.loc[df['gdp'].notna(), 'vintage_date'].nunique()} avec le PIB")
    return df
