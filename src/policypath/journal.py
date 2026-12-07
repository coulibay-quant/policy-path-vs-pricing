"""Session journal (journal/journal.md) and HTML copy of the work-session notebook."""
from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import JOURNAL_DIR, OUTPUTS


def log(title: str, lines: list[str]) -> Path:
    JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
    p = JOURNAL_DIR / "journal.md"
    with p.open("a", encoding="utf-8") as fh:
        fh.write(f"\n## {datetime.now():%Y-%m-%d %H:%M} — {title}\n\n")
        for ln in lines:
            fh.write(f"- {ln}\n")
    return p


def export_notebook_html(notebook: str | Path, session_start: float) -> str:
    """Export the notebook as saved on disk. Refused if the file was not saved after the
    session started (otherwise the copy would show the previous session)."""
    nb = Path(notebook)
    if not nb.exists():
        return f"Copie HTML non faite : {nb} introuvable."
    if nb.stat().st_mtime < session_start:
        return ("Copie HTML non faite : le notebook n'a pas été enregistré depuis le début de la séance. "
                "Fais Ctrl+S, puis relance uniquement cette cellule.")
    out_dir = OUTPUTS / datetime.now().strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"seance_{datetime.now():%H%M}"
    cmd = [sys.executable, "-m", "nbconvert", "--to", "html", str(nb), "--output", name,
           "--output-dir", str(out_dir)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return f"Copie HTML non faite : {r.stderr.strip()[-300:]}"
    return f"Copie HTML : {out_dir / (name + '.html')}"


def session_start() -> float:
    return time.time()
