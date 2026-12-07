"""High-level steps shared by the notebook and the command line."""
from __future__ import annotations

import warnings

import pandas as pd

from . import data as D
from .dataset import Panel, build_boe, build_ecb
from .demo import synthetic_panel


def load_panels(banks=("ECB", "BOE"), download: bool = True, demo: bool = False,
                verbose: bool = True) -> dict[str, Panel]:
    """Download (or read from cache) and build the monthly panels."""
    if demo:
        return {b: synthetic_panel(b) for b in banks}
    D.write_templates()
    panels = {}
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        if "ECB" in banks:
            if verbose:
                print("BCE / zone euro")
            try:
                raw = D.fetch_ecb(verbose=verbose) if download else _cached_ecb()
                panels["ECB"] = build_ecb(raw)
            except Exception as exc:  # noqa: BLE001
                print(f"  BCE ignorée pour cette séance : {exc}")
        if "BOE" in banks:
            if verbose:
                print("BoE / Royaume-Uni")
            try:
                raw = {}
                if download:
                    raw.update(D.fetch_boe_rates(verbose=verbose))
                    raw["ois"] = D.fetch_boe_curve("ois", verbose=verbose)
                    raw["gilt"] = D.fetch_boe_curve("gilt", verbose=verbose)
                    raw.update(D.fetch_ons(verbose=verbose))
                else:
                    raw = _cached_boe()
                panels["BOE"] = build_boe(raw, mpr=D.load_mpr_projections(download=download, verbose=verbose))
            except Exception as exc:  # noqa: BLE001
                print(f"  BoE ignorée pour cette séance : {exc}")
    return panels


def _cached_ecb() -> dict:
    from .curves import SV_PARAMS
    out = {}
    params = {p: D._load_cached(f"ecb_sv_{p.lower()}") for p in SV_PARAMS}
    if all(v is not None for v in params.values()):
        out["svensson"] = pd.DataFrame(params).dropna()
    for name in ("estr", "eonia", "dfr", "mro", "spf_infl_12m", "spf_infl_24m", "spf_gdp_12m", "spf_gdp_lt"):
        man = D._manual(f"ecb_{name}")
        out[name] = D.read_manual_series(man) if man else D._load_cached(f"ecb_{name}")
    man = D._manual("ea_esi")
    out["esi"] = D.read_manual_series(man) if man else D._load_cached("ea_esi")
    return out


def _cached_boe() -> dict:
    out = {"bank_rate": D._load_cached("boe_bank_rate"), "sonia": D._load_cached("boe_sonia"),
           "ois": D._load_cached("boe_ois_fwd", frame=True), "gilt": D._load_cached("boe_gilt_fwd", frame=True)}
    for name in ("cpi_yoy", "gdp_monthly", "unemployment", "gdp_quarterly"):
        out[name] = D._load_cached(f"ons_{name}")
    return out


def data_check(panel: Panel) -> pd.DataFrame:
    """One line per input: first and last month available, share of months filled."""
    mon = panel.monthly
    rows = []
    for col in ("i", "pi_e", "g", "gN", "basis"):
        if col not in mon:
            continue
        s = mon[col].dropna()
        rows.append({"entrée": col, "début": str(s.index.min()) if len(s) else "-",
                     "fin": str(s.index.max()) if len(s) else "-", "mois": len(s)})
    m6 = panel.M[6].dropna()
    rows.append({"entrée": "prix marché à 6 mois", "début": str(m6.index.min()) if len(m6) else "-",
                 "fin": str(m6.index.max()) if len(m6) else "-", "mois": len(m6)})
    out = pd.DataFrame(rows)
    if "basis_alert" in mon:
        out.attrs["alertes_base"] = int(mon["basis_alert"].fillna(False).astype(bool).sum())
    return out
