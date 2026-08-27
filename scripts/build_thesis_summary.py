"""Zbiorczy manifest wyników ewaluacji pod pracę (JSON + eksport tabel)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.eval.thesis_tables import ablation_ranking_latex, write_report_exports  # noqa: E402
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint  # noqa: E402


def _load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pick_row(report: dict, agent: str, opponent_substr: str) -> dict | None:
    for row in report.get("matchups", []):
        if row.get("agent") == agent and opponent_substr in row.get("opponent", ""):
            return row
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "eval" / "thesis_summary.json",
    )
    args = p.parse_args()
    eval_dir = ROOT / "runs" / "eval"

    primary = _load(eval_dir / "thesis_report_retrain.json")
    full = _load(eval_dir / "thesis_report_retrain_full.json")
    sweep = _load(eval_dir / "delta_sweep_20260623_002617.json")
    dref_report = _load(eval_dir / "dref_vs_drefsante.json")
    dref_tune = _load(eval_dir / "tune_drefsante_20260623_074500.json")
    ablation = _load(eval_dir / "ablation_final.json")

    ckpt_scripted = resolve_jepa_checkpoint(pin="scripted")
    ckpt_best = resolve_jepa_checkpoint(pin="best")
    dref_ckpt = _load(eval_dir / "ckpt_compare_073906_8g.json")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(ckpt_scripted),
        "checkpoint_scripted": str(ckpt_scripted),
        "checkpoint_best": str(ckpt_best),
        "delta_override": 0.020,
        "primary_eval": str(eval_dir / "thesis_report_retrain.json"),
        "key_results_20g": {},
        "drefsante_4g": {},
        "drefsante_dref": {},
        "delta_sweep_best": sweep.get("best_delta") if sweep else None,
        "ablation_ranking": ablation.get("ranking") if ablation else None,
    }

    if dref_ckpt:
        row = _pick_row(dref_ckpt, "formation-jepa", "scripted")
        if row:
            summary["ckpt_compare_8g"] = {
                "checkpoint": dref_ckpt.get("checkpoint"),
                "jepa_vs_scripted": {
                    "wdl": f"{row['wins']}-{row['draws']}-{row['losses']}",
                    "points": row["points"],
                    "opp_points": row["opp_points"],
                },
            }

    if primary:
        for key, agent, opp in (
            ("jepa_vs_scripted", "formation-jepa", "scripted"),
            ("baseline_vs_scripted", "formation-baseline", "scripted"),
            ("jepa_vs_baseline", "formation-jepa", "formation-baseline"),
        ):
            row = _pick_row(primary, agent, opp)
            if row:
                summary["key_results_20g"][key] = {
                    "wdl": f"{row['wins']}-{row['draws']}-{row['losses']}",
                    "points": row["points"],
                    "opp_points": row["opp_points"],
                    "td": f"{row['tds_for']:.1f}:{row['tds_against']:.1f}",
                }

    if full:
        for key, agent in (
            ("jepa", "formation-jepa"),
            ("baseline", "formation-baseline"),
        ):
            row = _pick_row(full, agent, "drefsante")
            if row:
                summary["drefsante_4g"][key] = {
                    "wdl": f"{row['wins']}-{row['draws']}-{row['losses']}",
                    "points": row["points"],
                    "opp_points": row["opp_points"],
                }

    if dref_report:
        row = _pick_row(dref_report, "formation-jepa-dref", "drefsante")
        if row:
            summary["drefsante_dref"]["eval_12g"] = {
                "wdl": f"{row['wins']}-{row['draws']}-{row['losses']}",
                "points": row["points"],
                "opp_points": row["opp_points"],
            }

    if dref_tune:
        best = max(dref_tune.get("results", []), key=lambda r: (r["wins"], r["points"]), default=None)
        if best:
            summary["drefsante_dref"]["tune_8g_best"] = {
                "variant": best.get("variant"),
                "wdl": f"{best['wins']}-{best['draws']}-{best['losses']}",
                "points": best["points"],
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Zapisano -> {args.out}")

    if primary:
        write_report_exports(
            eval_dir / "thesis_report_retrain.json",
            tex_path=eval_dir / "thesis_table_main.tex",
            label="tab:eval-main",
        )
        print(f"Tabela główna -> {eval_dir / 'thesis_table_main.tex'}")

    if ablation and ablation.get("ranking"):
        ranking_path = eval_dir / "ablation_ranking.tex"
        games = ablation.get("games_per_pair", "?")
        ranking_path.write_text(
            ablation_ranking_latex(
                ablation["ranking"],
                caption=f"Turniej round-robin ({games} mecze na parę, 4 boty)",
                label="tab:ablation-ranking",
            ),
            encoding="utf-8",
        )
        print(f"Ranking turniej -> {ranking_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
