"""Zbiera index.json z runs/viz/*/ i pisze runs/viz/README.md (katalog dla promotora)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIZ = ROOT / "runs" / "viz"
OUT = VIZ / "README.md"

FOLDERS_ORDER = (
    "hybrid_dref_tplquota_v2",
    "hybrid_dref_tplquota",
    "hybrid_dref_good",
    "hybrid_dref_bad_topk",
    "hybrid_dref_questionable",
    "hybrid_generated_examples",
)


def _fmt_j(x: float) -> str:
    return f"{x:.2e}"


def _line(ex: dict, folder: str) -> list[str]:
    dj = float(ex["j_gen"]) - float(ex["j_tpl"])
    notes = ex.get("why_notes") or []
    note_short = notes[0][:80] + "…" if notes and len(notes[0]) > 80 else (notes[0] if notes else "")
    exec_g = ex.get("executable_generated") or []
    move = ""
    if exec_g:
        m = exec_g[0]
        move = f"exec ({m['from_x']},{m['from_y']})→({m['to_x']},{m['to_y']}) p={m['path_prob']:.2f}"
    return [
        f"### `{folder}/{ex['png']}`",
        "",
        f"- Mecz **{ex['game_idx']}**, wynik **{ex['score']}**, vs **{ex.get('opponent', '?')}**",
        f"- Na boisku (stoi): **{ex['own_on_pitch']}** vs **{ex['opp_on_pitch']}**",
        f"- JEPA generated **{_fmt_j(ex['j_gen'])}**, MB max **{_fmt_j(ex['j_tpl'])}**, "
        f"ΔJ **{dj:+.2e}**, h **{float(ex['h_gen']):.2f}**",
        f"- Wykonano ruch: **{'tak' if ex.get('executed') else 'nie'}**; "
        f"q_topk: **{ex.get('questionable')}**, q_global: **{ex.get('questionable_global', '?')}**",
        f"- {move}" if move else "- (brak legalnego ruchu w exec)",
    ] + ([f"- *{note_short}*"] if note_short else []) + ([""] + [f"- {n}" for n in notes[1:]] if len(notes) > 1 else [""])


def main() -> int:
    all_examples: list[tuple[str, dict]] = []
    cfg: dict | None = None
    for name in FOLDERS_ORDER:
        idx = VIZ / name / "index.json"
        if not idx.is_file():
            continue
        payload = json.loads(idx.read_text(encoding="utf-8"))
        cfg = cfg or payload.get("hybrid_cfg")
        for ex in payload.get("examples", []):
            all_examples.append((name, ex))

    extra_dirs = sorted(
        p.parent.name
        for p in VIZ.glob("*/index.json")
        if p.parent.name not in FOLDERS_ORDER
    )
    for name in extra_dirs:
        idx = VIZ / name / "index.json"
        payload = json.loads(idx.read_text(encoding="utf-8"))
        for ex in payload.get("examples", []):
            all_examples.append((name, ex))

    n_q = sum(1 for _, ex in all_examples if ex.get("questionable"))
    n_qg = sum(
        1 for _, ex in all_examples if ex.get("questionable_global", ex.get("questionable"))
    )
    lines = [
        "# Katalog wizualizacji formacji hybrid (generated vs MimicBot)",
        "",
        f"Wygenerowano skryptem `aggregate_viz_indexes.py`: {datetime.now().isoformat(timespec='seconds')}.",
        "",
        "## Konfiguracja agenta (eksport)",
        "",
        f"- Pin: **`{cfg.get('name') if cfg else '?'}`**",
        f"- `pick_mode={cfg.get('pick_mode')}`, `top_k={cfg.get('top_k')}`, "
        f"`gate_delta={cfg.get('gate_delta')}`, `max_formation_moves={cfg.get('max_formation_moves')}`"
        if cfg
        else "",
        "",
        "## Jak czytać PNG",
        "",
        "- **Mecz:** hybrid vs bot z nagłówka PNG (np. **drefsante**); szare kropki = ten przeciwnik.",
        "- Lewy panel: **wybrany** assignment `generated` (JEPA w puli top_k).",
        "- Prawy: **alternatywny plan** z biblioteki szablonów MB — **nie** bot w meczu.",
        "- **Gruba zielona strzałka** = jedyny ruch wykonywany w turze; **szara przerywana** = reszta planu.",
        "- Turniej: human **11v11** (bot-bowl). Szare kropki przeciwnika = gracze **off/CAS**, nie błąd składu.",
        "",
        "## Statystyka zbioru",
        "",
        f"- Łącznie **{len(all_examples)}** snapy w **{len({f for f, _ in all_examples})}** folderach.",
        f"- Questionable **w top_k** (picker): **{n_q}**; **global vs cala pula MB**: **{n_qg}**.",
        "",
        "## Interpretacja „questionable”",
        "",
        "1. **Plan vs exec:** formacja może przesuwać wielu zawodników, ale `MAX_FORMATION_MOVES=1`.",
        "2. **`questionable` (top_k):** szablon MB **w puli pickera** ma wyższe J niż wybrany generated.",
        "3. **`questionable_global`:** prawy panel (max MB po **wszystkich** szablonach) bije wybór — często mylące bez (2).",
        "4. **h ujemne:** słaba heurystyka baseline przy dodatnim J — typowe przy małych ΔJ.",
        "",
        "---",
        "",
    ]

    for folder in (*FOLDERS_ORDER, *extra_dirs):
        subset = [(f, ex) for f, ex in all_examples if f == folder]
        if not subset:
            continue
        title = {
            "hybrid_dref_good": "Dobre snapy vs drefsante (`--select good`)",
            "hybrid_dref_bad_topk": "Słabe snapy vs drefsante (filtr `--select bad`, h<0 lub MB w top_k)",
            "hybrid_dref_questionable": "Wątpliwe vs drefsante (stary `--select bad` ≈ global MB)",
            "hybrid_generated_examples": "Mieszane vs scripted (materiał ogólny)",
        }.get(folder, folder)
        lines.append(f"## {title}")
        lines.append("")
        for f, ex in subset:
            lines.extend(_line(ex, f))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({len(all_examples)} examples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
