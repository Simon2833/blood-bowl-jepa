"""Tabele wyników ewaluacji (Markdown / LaTeX) pod pracę magisterską."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _wdl(row: dict) -> str:
    return f"{row['wins']}-{row['draws']}-{row['losses']}"


def _td(row: dict) -> str:
    return f"{row['tds_for']:.1f}:{row['tds_against']:.1f}"


def _cas(row: dict) -> str | None:
    if "cas_for" not in row:
        return None
    return f"{row['cas_for']:.1f}:{row['cas_against']:.1f}"


def latex_escape(text: str) -> str:
    out = []
    for ch in str(text):
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "_":
            out.append(r"\_")
        elif ch == "%":
            out.append(r"\%")
        elif ch == "&":
            out.append(r"\&")
        elif ch == "#":
            out.append(r"\#")
        else:
            out.append(ch)
    return "".join(out)


def markdown_table(rows: list[dict], *, include_cas: bool = True) -> str:
    has_cas = include_cas and any("cas_for" in r for r in rows)
    if has_cas:
        header = "| Agent | vs | W-D-L | Pkt | Pkt przeciwnik | TD | CAS |"
        sep = "|-------|-----|-------|-----|----------------|-----|-----|"
    else:
        header = "| Agent | vs | W-D-L | Pkt | Pkt przeciwnik | TD |"
        sep = "|-------|-----|-------|-----|----------------|-----|"

    lines = [header, sep]
    for r in rows:
        line = (
            f"| {r['agent']} | {r['opponent']} | {_wdl(r)} | {r['points']} | "
            f"{r['opp_points']} | {_td(r)} |"
        )
        if has_cas:
            cas = _cas(r) or "—"
            line += f" {cas} |"
        lines.append(line)
    return "\n".join(lines) + "\n"


def latex_table(
    rows: list[dict],
    *,
    caption: str,
    label: str,
    include_cas: bool = True,
) -> str:
    has_cas = include_cas and any("cas_for" in r for r in rows)
    cols = "llrrrr" + ("r" if has_cas else "")
    header_cells = [
        "Agent",
        "Przeciwnik",
        "W--D--L",
        "Pkt",
        "Pkt prz.",
        "TD",
    ]
    if has_cas:
        header_cells.append("CAS")

    body: list[str] = []
    for r in rows:
        cells = [
            latex_escape(r["agent"]),
            latex_escape(r["opponent"]),
            _wdl(r),
            str(r["points"]),
            str(r["opp_points"]),
            _td(r),
        ]
        if has_cas:
            cells.append(_cas(r) or "---")
        body.append(" & ".join(cells) + r" \\")

    lines = [
        "% Wymaga: \\usepackage{booktabs}",
        r"\begin{table}[ht]",
        r"\centering",
        f"\\caption{{{latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & ".join(header_cells) + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def delta_sweep_latex(results: list[dict], *, caption: str, label: str) -> str:
    body: list[str] = []
    for r in results:
        delta = r["delta"]
        label_d = "baseline" if delta >= 100 else f"{delta:.3f}"
        wdl = f"{r['wins']}-{r['draws']}-{r['losses']}"
        body.append(
            f"{label_d} & {wdl} & {r['points']} & {r['opp_points']} & "
            f"{r['td_diff']:+.1f} \\\\"
        )

    return "\n".join(
        [
            "% Wymaga: \\usepackage{booktabs}",
            r"\begin{table}[ht]",
            r"\centering",
            f"\\caption{{{latex_escape(caption)}}}",
            f"\\label{{{label}}}",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"$\delta$ & W--D--L & Pkt & Pkt prz. & $\Delta$TD \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def report_caption(meta: dict[str, Any]) -> str:
    games = meta.get("games_default", "?")
    delta = meta.get("delta_override")
    ckpt = Path(meta.get("checkpoint", ""))
    ckpt_name = ckpt.parent.name if ckpt.name else "?"
    caption = f"Wyniki ewaluacji ({games} meczy na parę, checkpoint {ckpt_name})"
    if delta is not None:
        caption = caption.replace(")", f", delta={delta:g})")
    return caption


def ablation_ranking_latex(
    ranking: list[dict],
    *,
    caption: str,
    label: str,
) -> str:
    body: list[str] = []
    for i, row in enumerate(ranking, 1):
        body.append(
            f"{i} & {latex_escape(row['bot_id'])} & {row['points']} & "
            f"{row['wins']}-{row['draws']}-{row['losses']} & "
            f"{row['td_diff']:+.1f} \\\\"
        )
    return "\n".join(
        [
            "% Wymaga: \\usepackage{booktabs}",
            r"\begin{table}[ht]",
            r"\centering",
            f"\\caption{{{latex_escape(caption)}}}",
            f"\\label{{{label}}}",
            r"\begin{tabular}{rlrrr}",
            r"\toprule",
            r"\# & Bot & Pkt & W--D--L & $\Delta$TD \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def load_matchup_rows(path: Path) -> tuple[dict, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, data["matchups"]


def write_report_exports(
    path: Path,
    *,
    md_path: Path | None = None,
    tex_path: Path | None = None,
    label: str | None = None,
) -> tuple[Path, Path]:
    meta, rows = load_matchup_rows(path)
    stem = path.with_suffix("")
    md_out = md_path or path.with_suffix(".md")
    tex_out = tex_path or path.with_suffix(".tex")
    lbl = label or f"tab:eval-{stem.name.replace('.', '-')}"

    ckpt = Path(meta.get("checkpoint", ""))
    ckpt_name = ckpt.parent.name if ckpt.name else "?"
    header = (
        f"<!-- {meta.get('created_at', '')} | checkpoint {ckpt_name} | "
        f"games={meta.get('games_default', '?')} | delta={meta.get('delta_override', '?')} -->\n\n"
    )
    md_out.write_text(header + markdown_table(rows), encoding="utf-8")
    tex_out.write_text(
        latex_table(rows, caption=report_caption(meta), label=lbl),
        encoding="utf-8",
    )
    return md_out, tex_out
