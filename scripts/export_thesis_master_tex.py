"""Generuj runs/eval/thesis_master.tex — szkielet rozdziału wyników z \\input tabel."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "runs" / "eval"


def _read_summary() -> dict:
    path = EVAL / "thesis_summary.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def build_master(*, include_full: bool) -> str:
    summary = _read_summary()
    ckpt = Path(summary.get("checkpoint", "runs/jepa/.../best.pt"))
    ckpt_name = ckpt.parent.name if ckpt.name else "?"
    jepa = summary.get("key_results_20g", {}).get("jepa_vs_scripted", {})

    lines = [
        "% Szkielet LaTeX — wyniki eksperymentów (Blood Bowl / JEPA)",
        f"% Wygenerowano: {datetime.now().isoformat(timespec='seconds')}",
        "% Wymaga: \\usepackage{booktabs} \\usepackage{graphicx}",
        "% Tekst rozdziałów (PL): docs/WYNIKI.md, docs/METODOLOGIA.md, docs/WNIOSKI.md",
        "% Checkpoint główny (vs scripted): runs/jepa/CHECKPOINT_SCRIPTED -> 20260623_005541",
        "% Checkpoint dref (vs drefsante): runs/jepa/BEST_CHECKPOINT -> 20260623_073906",
        "",
        "\\section{Wyniki eksperymentów}",
        "",
        "Ewaluacja w symulatorze botbowl (Bot Bowl V). "
        f"Checkpoint JEPA: \\texttt{{{ckpt_name}}}, "
        f"$\\delta = {summary.get('delta_override', 0.02)}$.",
        "",
    ]

    if jepa:
        lines.extend(
            [
                "Agent \\texttt{formation-jepa} osiągnął "
                f"{jepa.get('points', '?')} pkt vs scripted "
                f"({jepa.get('opp_points', '?')} pkt przeciwnika) "
                f"w serii 20 meczy (W--D--L: {jepa.get('wdl', '?')}).",
                "",
            ]
        )

    tables: list[tuple[str, Path, str]] = [
        (
            "Tabela~\\ref{tab:eval-main} przedstawia główną ewaluację pairwise (20 meczy na parę).",
            EVAL / "thesis_table_main.tex",
            "thesis_table_main.tex",
        ),
        (
            "Tabela~\\ref{tab:ablation-ranking} — turniej round-robin (4 boty, 4 mecze na parę).",
            EVAL / "ablation_ranking.tex",
            "ablation_ranking.tex",
        ),
        (
            "Tabela~\\ref{tab:delta-sweep-delta_sweep_20260623_002617} — dobór progu $\\delta$.",
            EVAL / "delta_sweep_20260623_002617.tex",
            "delta_sweep_20260623_002617.tex",
        ),
    ]

    if include_full and (EVAL / "thesis_report_retrain_full.tex").is_file():
        tables.append(
            (
                "Tabela z pełnym raportem (w tym drefsante i CAS).",
                EVAL / "thesis_report_retrain_full.tex",
                "thesis_report_retrain_full.tex",
            )
        )

    tables.append(
        (
            "Wariant formation-jepa-dref vs drefsante (12 meczy, fine-tune).",
            EVAL / "dref_vs_drefsante.tex",
            "dref_vs_drefsante.tex",
        )
    )

    for intro, path, name in tables:
        lines.append(intro)
        lines.append("")
        if path.is_file():
            lines.append(f"\\input{{{name}}}")
        else:
            lines.append(f"% BRAK: {name} — uruchom build_thesis_summary.py / export_thesis_tables.py")
        lines.append("")

    lines.extend(
        [
            "\\subsection{Wykres treningu JEPA}",
            "",
            "% \\begin{figure}[ht]",
            f"% \\centering",
            f"% \\includegraphics[width=0.85\\linewidth]{{runs/jepa/{ckpt_name}/loss.png}}",
            "% \\caption{Przebieg loss treningu JEPA.}",
            "% \\end{figure}",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=EVAL / "thesis_master.tex",
    )
    p.add_argument("--full", action="store_true", help="Dołącz tabelę z drefsante")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_master(include_full=args.full), encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
