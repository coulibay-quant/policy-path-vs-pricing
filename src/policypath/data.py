"""Downloads and tolerant parsers for every public source (theory note, section 7).

Rules, in order, for each series:
1. a manual file in data/raw/manual/<name>.csv wins if it exists (columns: date, value
   - or, for curves, date + one column per maturity in years);
2. otherwise the series is downloaded and cached in data/raw/<name>.csv;
3. if the download fails, the last cached copy is used and a warning is printed.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (BOE_CODES, BOE_IADB, BOE_YIELD_CURVE_ZIPS, DATA_MANUAL, DATA_RAW, ECB_API,
                     ECB_KEYS, ESI_KEYS, EUROSTAT_SDMX, ONS_JSON, ONS_SERIES, ONS_URIS, STALE_DAYS,
                     STALE_DAYS_BY, STALE_EXEMPT)

UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                     "Chrome/131.0 Safari/537.36"),
      "Accept": "text/csv,application/json,text/plain,*/*"}


# ----------------------------------------------------------------------------- plumbing


def _get(url: str, timeout: int = 90) -> bytes:
    import requests
    r = requests.get(url, headers=UA, timeout=timeout)
    r.raise_for_status()
    return r.content


def _manual(name: str) -> Path | None:
    p = DATA_MANUAL / f"{name}.csv"
    return p if p.exists() else None


def _save(name: str, obj: pd.Series | pd.DataFrame) -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    obj.to_csv(DATA_RAW / f"{name}.csv")


def _load_cached(name: str, frame: bool = False):
    p = DATA_RAW / f"{name}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    if frame:
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df.columns = [float(c) if _is_float(c) else c for c in df.columns]
        return df
    return df.iloc[:, 0]


def _is_float(x) -> bool:
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def read_manual_series(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    s = pd.Series(pd.to_numeric(df["value"], errors="coerce").values,
                  index=_parse_dates(df["date"].astype(str)))
    return s.dropna().sort_index()


def read_manual_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    first = df.columns[0]
    df.index = _parse_dates(df[first].astype(str))
    df = df.drop(columns=first)
    df.columns = [float(c) for c in df.columns]
    return df.apply(pd.to_numeric, errors="coerce").sort_index()


def _parse_dates(raw: pd.Series) -> pd.DatetimeIndex:
    """Dates such as 2026-11-30, 30/11/2026, 30 Nov 2026, 2026-Q4, 2026-11, 2026 NOV."""
    out = []
    for x in raw:
        x = x.strip()
        m = re.fullmatch(r"(\d{4})-?Q([1-4])", x)
        if m:
            out.append(pd.Period(f"{m.group(1)}Q{m.group(2)}", freq="Q").start_time)
            continue
        m = re.fullmatch(r"(\d{4})-(\d{2})", x)
        if m:
            out.append(pd.Timestamp(int(m.group(1)), int(m.group(2)), 1))
            continue
        m = re.fullmatch(r"(\d{4}) ([A-Z]{3})", x.upper())
        if m:
            out.append(pd.to_datetime(f"01 {m.group(2)} {m.group(1)}", format="%d %b %Y"))
            continue
        out.append(pd.to_datetime(x, dayfirst=("/" in x)))
    return pd.DatetimeIndex(out)


def _stale_flag(name: str, last: pd.Timestamp) -> str:
    """Flag a series whose last observation is old: it usually means a key that stopped
    being updated (e.g. the EA20 aggregate after Bulgaria joined the euro area)."""
    if name in STALE_EXEMPT:
        return ""
    age = (pd.Timestamp.today().normalize() - last).days
    limit = STALE_DAYS_BY.get(name, STALE_DAYS)
    return f"  <- ANCIENNE ({age // 30} mois) : clé à vérifier" if age > limit else ""


def _with_fallback(name: str, downloader, frame: bool = False, verbose: bool = True):
    man = _manual(name)
    if man is not None:
        if verbose:
            print(f"  {name:<16} fichier manuel {man.name}")
        return read_manual_frame(man) if frame else read_manual_series(man)
    try:
        obj = downloader()
        if obj is None or len(obj) == 0:
            raise ValueError("série vide")
        _save(name, obj)
        if verbose:
            last = pd.Timestamp(obj.index.max())
            print(f"  {name:<16} téléchargé : {len(obj)} obs., dernière {last.date()}{_stale_flag(name, last)}")
        return obj
    except Exception as exc:  # noqa: BLE001 - we report and fall back
        cached = _load_cached(name, frame)
        msg = str(exc).replace("\n", " ")[:240]
        if cached is not None:
            print(f"  {name:<16} ÉCHEC du téléchargement ({msg}) : copie en cache utilisée.")
            return cached
        print(f"  {name:<16} ÉCHEC du téléchargement ({msg}) : aucune copie en cache.")
        return None


# ----------------------------------------------------------------------------- ECB


def parse_ecb_csv(raw: bytes) -> pd.Series:
    df = pd.read_csv(io.BytesIO(raw))
    if "TIME_PERIOD" not in df or "OBS_VALUE" not in df:
        raise ValueError("format BCE inattendu")
    freq = str(df["FREQ"].iloc[0]) if "FREQ" in df else ""
    if freq == "A":
        raise ValueError("série annuelle ignorée (date de l'enquête inconnue)")
    s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
                  index=_parse_dates(df["TIME_PERIOD"].astype(str)))
    return s.dropna().sort_index()


def _ecb_first(candidates, start: str | None = None) -> pd.Series:
    errors = []
    for flow, key in candidates:
        url = ECB_API.format(flow=flow, key=key)
        if start:
            url += f"&startPeriod={start}"
        try:
            return parse_ecb_csv(_get(url))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{flow}.{key}: {exc}")
    raise RuntimeError(" | ".join(errors))


def fetch_ecb(verbose: bool = True) -> dict:
    out = {}
    params = {}
    for p, cands in ECB_KEYS["svensson"].items():
        params[p] = _with_fallback(f"ecb_sv_{p.lower()}", lambda c=cands: _ecb_first(c), verbose=verbose)
    if all(v is not None for v in params.values()):
        out["svensson"] = pd.DataFrame(params).dropna()
    for name in ("estr", "eonia", "dfr", "mro", "spf_infl_12m", "spf_infl_24m", "spf_gdp_12m",
                 "spf_gdp_lt"):
        out[name] = _with_fallback(f"ecb_{name}", lambda c=ECB_KEYS[name]: _ecb_first(c), verbose=verbose)
    out["esi"] = _with_fallback("ea_esi", fetch_esi_raw, verbose=verbose)
    return out


# ----------------------------------------------------------------------------- ESI (Eurostat, ECB fallback)


def parse_eurostat_csv(raw: bytes) -> pd.Series:
    df = pd.read_csv(io.BytesIO(raw))
    cols = {c.lower(): c for c in df.columns}
    t, v = cols.get("time_period"), cols.get("obs_value")
    if t is None or v is None:
        raise ValueError("format Eurostat inattendu")
    s = pd.Series(pd.to_numeric(df[v], errors="coerce").values, index=_parse_dates(df[t].astype(str)))
    return s.dropna().sort_index()


def splice(newer: pd.Series | None, older: pd.Series | None) -> pd.Series | None:
    """Newer aggregate where it exists, older one before (EA21 over EA20)."""
    if newer is None or not len(newer):
        return older
    if older is None or not len(older):
        return newer
    return newer.combine_first(older).sort_index()


def fetch_esi_raw() -> pd.Series:
    errors, got = [], {}
    for flow, key in ESI_KEYS:
        try:
            got[key] = parse_eurostat_csv(_get(EUROSTAT_SDMX.format(flow=flow, key=key)))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Eurostat {key.split('.')[-1]}: {str(exc)[:60]}")
    keys = [k for _, k in ESI_KEYS]
    s = splice(got.get(keys[0]), got.get(keys[1]))
    if s is None:
        s = got.get(keys[2])
    if s is not None and len(s):
        return s
    try:
        return _ecb_first(ECB_KEYS["esi_rtd"])
    except Exception as exc:  # noqa: BLE001
        errors.append(f"BCE RTD: {exc}")
    raise RuntimeError(" | ".join(errors))


# ----------------------------------------------------------------------------- BoE database


def parse_boe_iadb(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    date_col = df.columns[0]
    df.index = pd.to_datetime(df[date_col], format="mixed", dayfirst=True)
    df = df.drop(columns=date_col).apply(pd.to_numeric, errors="coerce")
    return df.sort_index()


def fetch_boe_rates(start: str = "01/Jan/1997", verbose: bool = True) -> dict:
    def dl():
        url = BOE_IADB.format(start=start, codes=",".join(BOE_CODES.values()))
        return parse_boe_iadb(_get(url))
    out = {}
    cache = {}

    def get_one(code):
        if "df" not in cache:
            cache["df"] = dl()
        return cache["df"][code].dropna()
    for name, code in BOE_CODES.items():
        out[name] = _with_fallback(f"boe_{name}", lambda c=code: get_one(c), verbose=verbose)
    return out


# ----------------------------------------------------------------------------- BoE curves (zip of xlsx)


def parse_boe_curve_workbook(content: bytes, kind: str = "fwd_short") -> pd.DataFrame:
    """Parse one BoE yield-curve workbook. Returns a frame indexed by date with one
    column per maturity in years. `kind`: 'fwd_short' (short-end instantaneous forwards)
    or 'fwd' (main forward curve). Tolerant to header layout: finds the row of
    maturities, then reads dated rows below it."""
    xl = pd.ExcelFile(io.BytesIO(content))
    want = ("fwd", "short") if kind == "fwd_short" else ("fwd",)
    sheet = None
    for sh in xl.sheet_names:
        low = sh.lower()
        if all(w in low for w in want) and (kind != "fwd" or "short" not in low):
            sheet = sh
            break
    if sheet is None:
        raise ValueError(f"feuille {kind} introuvable : {xl.sheet_names}")
    raw = pd.read_excel(xl, sheet_name=sheet, header=None)
    header_row = None
    for r in range(min(len(raw), 15)):
        vals = pd.to_numeric(raw.iloc[r, 1:], errors="coerce")
        if vals.notna().sum() >= 5 and (vals.dropna() < 50).all():
            header_row = r
            break
    if header_row is None:
        raise ValueError("ligne des maturités introuvable")
    mats = pd.to_numeric(raw.iloc[header_row, 1:], errors="coerce")
    body = raw.iloc[header_row + 1:]
    dates = pd.to_datetime(body.iloc[:, 0], errors="coerce", format="mixed")
    ok = dates.notna()
    vals = body.loc[ok].iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    vals.index = pd.DatetimeIndex(dates[ok])
    vals.columns = mats.values
    vals = vals.loc[:, vals.columns.notna()]
    # short-end sheets quote maturities in months on some vintages: convert when needed
    if vals.columns.max() > 30:
        vals.columns = vals.columns / 12.0
    return vals.dropna(how="all").sort_index()


def fetch_boe_curve(which: str = "ois", verbose: bool = True) -> pd.DataFrame | None:
    def dl():
        frames = []
        for url in BOE_YIELD_CURVE_ZIPS[which]:
            try:
                z = zipfile.ZipFile(io.BytesIO(_get(url, timeout=180)))
            except Exception:  # noqa: BLE001
                continue
            for name in z.namelist():
                if name.lower().endswith((".xlsx", ".xls")):
                    try:
                        frames.append(parse_boe_curve_workbook(z.read(name), "fwd_short"))
                    except Exception:  # noqa: BLE001
                        try:
                            frames.append(parse_boe_curve_workbook(z.read(name), "fwd"))
                        except Exception:  # noqa: BLE001
                            continue
        if not frames:
            raise RuntimeError("aucune feuille de forwards lisible")
        df = pd.concat(frames).sort_index()
        return df[~df.index.duplicated(keep="last")]
    return _with_fallback(f"boe_{which}_fwd", dl, frame=True, verbose=verbose)


# ----------------------------------------------------------------------------- ONS


_ONS_MONTH = re.compile(r"(\d{4}) ([A-Za-z]{3})")


def _ons_rows(pairs) -> pd.Series:
    rows = {}
    for date, value in pairs:
        m = _ONS_MONTH.fullmatch(str(date).strip())
        if not m:
            continue
        try:
            rows[pd.to_datetime(f"01 {m.group(2).title()} {m.group(1)}", format="%d %b %Y")] = float(value)
        except (TypeError, ValueError):
            continue
    if not rows:
        raise ValueError("aucune ligne mensuelle")
    return pd.Series(rows).sort_index()


def _peek(raw: bytes) -> str:
    """Start of an unexpected answer, for the error message (HTML page, redirect...)."""
    txt = raw[:200].decode("utf-8", errors="replace")
    return re.sub(r"\s+", " ", txt)[:70]


def parse_ons_json(raw: bytes, freq: str = "months") -> pd.Series:
    """JSON behind an ONS time-series page: {"months": [{"date": "2026 SEP", "value": "103.3"}, ...],
    "quarters": [{"date": "2026 Q2", ...}]}. Quarters are dated by their first day."""
    import json
    try:
        obj = json.loads(raw.decode("utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"réponse non JSON : « {_peek(raw)} »") from exc
    if freq == "quarters":
        rows = {}
        for m in obj.get("quarters", []):
            q = re.fullmatch(r"(\d{4}) Q([1-4])", str(m.get("date", "")).strip())
            try:
                rows[pd.Period(f"{q.group(1)}Q{q.group(2)}", "Q").start_time] = float(m.get("value"))
            except (AttributeError, TypeError, ValueError):
                continue
        if not rows:
            raise ValueError("aucune ligne trimestrielle")
        return pd.Series(rows).sort_index()
    return _ons_rows((m.get("date"), m.get("value")) for m in obj.get("months", []))


def parse_ons_csv(raw: bytes) -> pd.Series:
    import csv
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig", errors="ignore")
    try:
        return _ons_rows((r[0], r[1]) for r in csv.reader(io.StringIO(text)) if len(r) >= 2)
    except ValueError as exc:
        raise ValueError(f"aucune ligne mensuelle ; début de la réponse : « {_peek(raw)} »") from exc


def fetch_ons_series(uri: str, freq: str = "months") -> pd.Series:
    if freq == "quarters":
        return parse_ons_json(_get(ONS_JSON.format(uri=uri)), "quarters")
    errors = []
    for url, parser in ((ONS_JSON.format(uri=uri), parse_ons_json), (ONS_SERIES.format(uri=uri), parse_ons_csv)):
        try:
            return parser(_get(url))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{'JSON' if parser is parse_ons_json else 'CSV'}: {str(exc)[:70]}")
    raise RuntimeError(" | ".join(errors))


def fetch_ons(verbose: bool = True) -> dict:
    return {name: _with_fallback(f"ons_{name}", lambda u=uri, n=name: fetch_ons_series(
                u, "quarters" if n.endswith("quarterly") else "months"), verbose=verbose)
            for name, uri in ONS_URIS.items()}


# ----------------------------------------------------------------------------- BoE MPR projections (manual)


MPR_TEMPLATE = "vintage_date,horizon_q,cpi,gdp\n2026-11-05,1,,\n2026-11-05,4,,\n2026-11-05,8,,\n"


def load_mpr_projections(download: bool = True, verbose: bool = True) -> pd.DataFrame | None:
    """BoE projections by vintage: vintage_date, horizon_q (quarters after the vintage
    quarter), cpi (y/y %), gdp (y/y %). A manual file data/raw/manual/boe_mpr_projections.csv
    wins; otherwise they are assembled by policypath.mpr (fan-chart workbooks + Report tables)."""
    p = DATA_MANUAL / "boe_mpr_projections.csv"
    if p.exists():
        df = pd.read_csv(p)
        if verbose:
            print(f"  boe_mpr          fichier manuel {p.name}")
    else:
        from .mpr import build_projections
        df = None
        try:
            df = build_projections(download=download, verbose=verbose)
        except Exception as exc:  # noqa: BLE001
            print(f"  boe_mpr          ÉCHEC de l'assemblage ({str(exc)[:120]})")
        if df is None:
            auto = DATA_RAW / "boe_mpr_projections_auto.csv"
            df = pd.read_csv(auto) if auto.exists() else None
    if df is None:
        return None
    df["vintage_date"] = pd.to_datetime(df["vintage_date"])
    for col in ("cpi", "gdp"):
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
    df = df.dropna(subset=["cpi", "gdp"], how="all")
    return df if len(df) else None


def write_templates() -> None:
    DATA_MANUAL.mkdir(parents=True, exist_ok=True)
    t = DATA_MANUAL / "boe_mpr_projections_MODELE.csv"
    if not t.exists():
        t.write_text(MPR_TEMPLATE, encoding="utf-8")


# ----------------------------------------------------------------------------- P2 nowcast (preview only)


def load_p2_nowcast(p2_root: str | Path | None) -> pd.DataFrame | None:
    """Latest saved nowcasts from the local ea-gdpnow project (preview only, never in tests).
    Looks for any CSV under <p2_root>/outputs or /data/processed whose name contains 'nowcast'."""
    if not p2_root:
        return None
    root = Path(p2_root)
    files = sorted([p for p in root.rglob("*.csv") if "nowcast" in p.name.lower()],
                   key=lambda p: p.stat().st_mtime)
    if not files:
        return None
    try:
        df = pd.read_csv(files[-1])
        df.attrs["source"] = str(files[-1])
        return df
    except Exception:  # noqa: BLE001
        return None


def coverage(series: dict) -> pd.DataFrame:
    rows = []
    for k, v in series.items():
        if v is None:
            rows.append({"série": k, "obs.": 0, "début": None, "fin": None})
        else:
            rows.append({"série": k, "obs.": len(v), "début": pd.Timestamp(v.index.min()).date(),
                         "fin": pd.Timestamp(v.index.max()).date()})
    return pd.DataFrame(rows)


def finite(x) -> bool:
    return x is not None and np.isfinite(x)
