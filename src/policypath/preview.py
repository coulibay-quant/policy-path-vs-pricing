"""The dated preview before a meeting (theory note, sections 4 and 5.5): market path vs rule
path meeting by meeting, gaps G(3), G(6), G(12), the call, the projection check, and a
dated HTML page whose SHA-256 is written to the journal."""
from __future__ import annotations

import base64
import hashlib
import io
from datetime import datetime

import numpy as np
import pandas as pd

from .config import BANK_LABEL, OUTPUTS, PROTOCOL, meetings
from .curves import fixed_month_path, meeting_path
from .rule import band, model_path

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
MARKET, RULE = "#2a78d6", "#eb6834"


def _call(g6: float) -> str:
    if not np.isfinite(g6):
        return "pas d'appel (données manquantes)"
    if abs(g6) < PROTOCOL.call_threshold_bp:
        return "correctement pricé"
    return "payer le taux court" if g6 > 0 else "recevoir le taux court"


def _step(change_bp: float) -> str:
    x = 100 * change_bp / 25
    if not np.isfinite(x) or abs(x) < 0.5:
        return "0 %"
    return f"{abs(x):.0f} % {'hausse' if x > 0 else 'baisse'}"


def preview_bank(panel, res: dict, day: str | pd.Timestamp | None = None,
                 projection_2y: float | None = None, n_meetings: int = 6) -> dict:
    """res: output of pipeline.evaluate for this bank (variant F unless stated)."""
    if "params" not in res:
        return {"bank": panel.bank, "error": f"règle non estimée ({res.get('error', 'raison inconnue')})"}
    day = pd.Timestamp(day) if day is not None else pd.Timestamp.today().normalize()
    got = panel.curve_at(day)
    if got is None:
        return {"bank": panel.bank, "error": "aucune courbe disponible à cette date"}
    curve, b, s, i_day, off, used = got
    variant = res["variant"]
    mon = panel.monthly
    # inputs: last month end with complete paths
    ok = panel.pi_path[0].notna() & panel.g_path[0].notna()
    if variant == "F+N":
        ok &= panel.gn_path[0].notna()
    t = ok[ok].index[-1]
    pi, g, gn = panel.pi_path.loc[t].values, panel.g_path.loc[t].values, panel.gn_path.loc[t].values
    i_now = i_day if np.isfinite(i_day) else float(mon["i"].dropna().iloc[-1])
    ep = model_path(i_now, res["params"].values, pi, g, gn, variant)
    bnd = band(i_now, res["params"].values, res["cov"].values, np.asarray(res["resid"]), pi, g, gn, variant)
    p0 = pd.Period(used, "M")

    def rule_at(date) -> float:
        k = (pd.Period(date, "M") - p0).n
        return i_now if k <= 0 else float(ep[min(k, len(ep)) - 1])

    mp = meeting_path(curve, used, meetings(panel.bank), b, s, n=n_meetings)
    if len(mp):
        nxt = list(mp["effective"].iloc[1:]) + [mp["effective"].iloc[-1] + pd.Timedelta(days=45)]
        mid = [e + (n - e) / 2 for e, n in zip(mp["effective"], nxt)]
        mp["règle"] = [rule_at(m) for m in mid]
        k_mid = [(pd.Period(m, "M") - p0).n for m in mid]
        mp["règle_bas"] = [float(bnd["bas"].iloc[min(max(k, 1), 12) - 1]) for k in k_mid]
        mp["règle_haut"] = [float(bnd["haut"].iloc[min(max(k, 1), 12) - 1]) for k in k_mid]
        for col in ("priced", "règle", "règle_bas", "règle_haut"):
            mp[col] = mp[col] - off                      # display units (ECB: deposit rate)
        now_disp = i_now - off
        mp["marché_variation_pb"] = 100 * mp["priced"].diff().fillna(mp["priced"].iloc[0] - now_disp)
        mp["règle_variation_pb"] = 100 * mp["règle"].diff().fillna(mp["règle"].iloc[0] - now_disp)
        mp["écart_pb"] = 100 * (mp["règle"] - mp["priced"])
        # move priced at the meeting as a share of a 25 bp step, read as a probability of a
        # hike (positive) or a cut (negative)
        mp["pas_25pb_marché"] = mp["marché_variation_pb"].map(_step)
        mp["pas_25pb_règle"] = mp["règle_variation_pb"].map(_step)
        mp = mp.rename(columns={"priced": "marché"})
    fm = fixed_month_path(curve, used, b, s)
    gaps = {h: float(100 * (ep[h - 1] - fm[h])) for h in PROTOCOL.gap_horizons}
    out = {"bank": panel.bank, "day": used.date(), "variant": variant, "policy_now": i_now - off,
           "meetings": mp, "gaps": gaps, "call": _call(gaps[PROTOCOL.target_h]), "inputs_month": str(t),
           "inputs": {"inflation anticipée 12 m": float(pi[0]), "écart de croissance": float(g[0])},
           "fallback": bool(mon["fallback"].iloc[-1]) if "fallback" in mon else False}
    if projection_2y is not None and np.isfinite(projection_2y):
        out["projection_check"] = projection_2y - 2.0
    return out


# ----------------------------------------------------------------------------- figure


def chart(pv: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mp = pv["meetings"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    x = np.arange(len(mp) + 1)
    labels = ["aujourd'hui"] + [d.strftime("%d/%m/%y") for d in mp["decision"]]
    mk = np.r_[pv["policy_now"], mp["marché"].values]
    ru = np.r_[pv["policy_now"], mp["règle"].values]
    lo = np.r_[pv["policy_now"], mp["règle_bas"].values]
    hi = np.r_[pv["policy_now"], mp["règle_haut"].values]
    xe = np.arange(len(x) + 1)                     # one extra point so the last step is drawn
    pad = lambda v: np.r_[v, v[-1]]  # noqa: E731
    ax.fill_between(xe, pad(lo), pad(hi), step="post", color=RULE, alpha=0.12, linewidth=0)
    ax.step(xe, pad(ru), where="post", color=RULE, linewidth=2, label="Règle (bande 16-84 %)")
    ax.step(xe, pad(mk), where="post", color=MARKET, linewidth=2, label="Marché")
    ax.set_xlim(0, xe[-1])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, color=INK2)
    ax.tick_params(axis="y", colors=INK2, labelsize=8, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_ylabel("%", color=INK2, fontsize=8)
    ax.set_title(f"{BANK_LABEL[pv['bank']]} : chemin pricé et chemin de la règle ({pv['day']})",
                 loc="left", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- HTML page


def _fmt(df: pd.DataFrame) -> str:
    d = df.copy()
    for c in ("decision", "effective"):
        if c in d:
            d[c] = d[c].dt.strftime("%d/%m/%Y")
    d = d.rename(columns={"decision": "réunion", "effective": "date d'effet"})
    d = d.drop(columns=[c for c in ("règle_bas", "règle_haut") if c in d])
    return d.to_html(index=False, float_format=lambda v: f"{v:,.2f}".replace(",", " ").replace(".", ","),
                     border=0)


def write_preview(previews: list[dict], note: str = "", p2_text: str | None = None) -> dict:
    stamp = datetime.now()
    folder = OUTPUTS / stamp.strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    parts = [f"<h1>P3 — aperçu daté du {stamp:%d/%m/%Y à %H:%M}</h1>",
             "<p>Projet personnel, données publiques. Chemin pricé par le marché contre chemin d'une "
             "règle de réaction estimée en temps réel (note théorique v1.3).</p>"]
    for pv in previews:
        if "error" in pv:
            parts.append(f"<h2>{pv['bank']}</h2><p>{pv['error']}</p>")
            continue
        fig = chart(pv)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        fig.savefig(folder / f"apercu_{pv['bank']}.png", dpi=150)
        img = base64.b64encode(buf.getvalue()).decode()
        g = pv["gaps"]
        parts += [f"<h2>{BANK_LABEL[pv['bank']]}</h2>",
                  f"<p>Courbe du {pv['day']} ; taux actuel {pv['policy_now']:.2f} % ; variante {pv['variant']} ; "
                  f"entrées de la règle à fin {pv['inputs_month']} : "
                  + ", ".join(f"{k} {v:.2f}" for k, v in pv["inputs"].items()) + "</p>",
                  f"<p><b>Écart règle − marché</b> : G(3 mois) {g[3]:+.0f} pb, G(6 mois) {g[6]:+.0f} pb, "
                  f"G(12 mois) {g[12]:+.0f} pb. <b>Appel</b> : {pv['call']}.</p>",
                  f'<img src="data:image/png;base64,{img}" style="max-width:640px">',
                  _fmt(pv["meetings"])]
        if "projection_check" in pv:
            pc = pv["projection_check"]
            sens = "trop accommodant" if pc > 0 else ("trop restrictif" if pc < 0 else "validé")
            parts.append(f"<p>Contrôle par les projections : inflation projetée à 2 ans − 2 % = {pc:+.2f} point "
                         f"(selon la banque, le chemin de marché est {sens}).</p>")
        if pv.get("fallback"):
            parts.append("<p><i>BoE : projections du MPR absentes, repli sur l'IPC réalisé et l'écart de chômage.</i></p>")
        pv["meetings"].to_csv(folder / f"apercu_{pv['bank']}.csv", index=False)
    if p2_text:
        parts.append(f"<h2>Éclairage : nowcast P2 (hors protocole)</h2><p>{p2_text}</p>")
    if note:
        parts.append(f"<h2>Note</h2><p>{note}</p>")
    html = ("<html><head><meta charset='utf-8'><style>body{font-family:Segoe UI,Arial,sans-serif;"
            "max-width:820px;margin:24px auto;color:#0b0b0b}td,th{padding:3px 8px;text-align:right}"
            "th{border-bottom:1px solid #ccc}</style></head><body>" + "\n".join(parts) + "</body></html>")
    path = folder / f"apercu_{stamp:%Y%m%d_%H%M}.html"
    path.write_text(html, encoding="utf-8")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": path, "sha256": sha, "stamp": stamp}
