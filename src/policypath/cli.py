"""Command line: p3 fetch | status | run [--demo] | preview [--demo] [--date YYYY-MM-DD]."""
from __future__ import annotations

import argparse
import warnings

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(prog="p3", description="P3 - chemin de taux : règle contre marché")
    ap.add_argument("command", choices=["fetch", "status", "run", "preview"])
    ap.add_argument("--demo", action="store_true", help="données simulées, sans internet")
    ap.add_argument("--bank", choices=["ECB", "BOE", "ALL"], default="ALL")
    ap.add_argument("--date", default=None, help="date de l'aperçu (défaut : aujourd'hui)")
    a = ap.parse_args(argv)
    banks = ("ECB", "BOE") if a.bank == "ALL" else (a.bank,)
    warnings.simplefilter("ignore", category=FutureWarning)

    from .pipeline import evaluate, latest_gaps, verdict
    from .preview import preview_bank, write_preview
    from .workflow import data_check, load_panels

    download = a.command == "fetch" or (a.command in ("run", "preview") and not a.demo)
    panels = load_panels(banks, download=download and a.command != "status", demo=a.demo)
    if a.command in ("fetch", "status"):
        for b, p in panels.items():
            print(f"\n{b}")
            print(data_check(p).to_string(index=False))
            for n in p.notes:
                print("  note :", n)
        return 0
    results = {(b, v): evaluate(p, v) for b, p in panels.items() for v in ("F", "F+N")}
    if a.command == "run":
        with pd.option_context("display.width", 140):
            print(verdict(results).T)
            for b in panels:
                print(f"\n{b} : écarts du dernier mois")
                print(latest_gaps(results[(b, "F")]))
        return 0
    pvs = [preview_bank(panels[b], results[(b, "F")], day=a.date) for b in panels]
    w = write_preview(pvs)
    print(f"Aperçu : {w['path']}\nSHA-256 : {w['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
