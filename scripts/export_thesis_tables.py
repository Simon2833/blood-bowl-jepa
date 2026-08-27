"""Eksport tabel MD + LaTeX z runs/eval/*.json (raporty i sweep delta)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.eval.thesis_tables import (  # noqa: E402
    delta_sweep_latex,
    load_matchup_rows,
    markdown_table,
    report_caption,
    write_report_exports,
)


def _export_delta_sweep(path: Path) -> tuple[Path, Path]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["results"]
    md_lines = [
        "| delta | W-D-L | Pkt | Pkt przeciwnik | td_diff |",
        "|-------|-------|-----|----------------|---------|",
    ]
    for r in rows:
        delta = "baseline" if r["delta"] >= 100 else f"{r['delta']:.3f}"
        wdl = f"{r['wins']}-{r['draws']}-{r['losses']}"
        md_lines.append(
            f"| {delta} | {wdl} | {r['points']} | {r['opp_points']} | {r['td_diff']:+.1f} |"
        )
    opp = data.get("opponent", "?")
    games = data.get("games", "?")
    header = (
        f"<!-- {data.get('created_at', '')} | vs {opp} | games={games} | "
        f"best_delta={data.get('best_delta', '?')} -->\n\n"
    )
    md_out = path.with_suffix(".md")
    tex_out = path.with_suffix(".tex")
    caption = f"Sweep progu delta vs {opp} ({games} meczy na wariant)."
    md_out.write_text(header + "\n".join(md_lines) + "\n", encoding="utf-8")
    tex_out.write_text(
        delta_sweep_latex(rows, caption=caption, label=f"tab:delta-sweep-{path.stem}"),
        encoding="utf-8",
    )
    return md_out, tex_out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "paths",
        type=Path,
        nargs="*",
        help="Pliki JSON (domyślnie thesis_report_20g_d020 + delta_sweep)",
    )
    args = p.parse_args()

    paths = args.paths
    if not paths:
        eval_dir = ROOT / "runs" / "eval"
        paths = [
            eval_dir / "thesis_report_20g_d020.json",
            eval_dir / "delta_sweep_20260623_002617.json",
        ]

    for path in paths:
        if not path.is_file():
            print(f"Pominięto (brak pliku): {path}")
            continue
        if "delta_sweep" in path.name:
            md, tex = _export_delta_sweep(path)
        elif "matchups" in json.loads(path.read_text(encoding="utf-8")):
            md, tex = write_report_exports(path)
        else:
            print(f"Pominięto (nieznany format): {path}")
            continue
        print(f"{path.name} -> {md.name}, {tex.name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
