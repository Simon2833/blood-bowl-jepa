"""Eksport PNG: wybrana formacja generated vs najlepszy szablon MimicBot (ten sam snap)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import botbowl  # noqa: E402
from botbowl import Game  # noqa: E402
from botbowl.core.model import Player, Square  # noqa: E402

from mag_bb.agents.formation_baseline import _path_to_move_actions  # noqa: E402
from mag_bb.agents.formation_hybrid import (  # noqa: E402
    PickRow,
    generate_all_candidates,
    pick_best_hybrid_jepa,
    refine_generated_with_template_exec,
)
from mag_bb.agents.formation_hybrid_jepa import (  # noqa: E402
    FormationHybridJepaBot,
    _noop_assignment,
)
from mag_bb.agents.formations import (  # noqa: E402
    is_offense_drive,
    preview_formation_moves,
    queue_formation_moves,
)
from mag_bb.bots.registry import make_bot, register_all  # noqa: E402  # make_bot: away only
from mag_bb.jepa.progress import log  # noqa: E402
from mag_bb.match import run_games  # noqa: E402
from mag_bb.viz.formation_plot import (  # noqa: E402
    render_comparison_figure,
    save_comparison_png,
    snapshot_opponents,
    snapshot_players,
)
from tune_hybrid_sweep import PIN_PATH, apply_variant  # noqa: E402

EXPORT_BOT_ID = "formation-hybrid-jepa-export"
DEFAULT_CFG = "exec_split_pick_jepa_max"


def _rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _count_movers(team, assignment: dict[Player, Square]) -> int:
    n = 0
    for p, sq in assignment.items():
        if p.position is None:
            continue
        if p.position.x != sq.x or p.position.y != sq.y:
            n += 1
    return n


def _best_template_j_in_ranked(ranked: list[PickRow]) -> float | None:
    tpl_js = [
        float(rj)
        for _a, _h, rj, src in ranked
        if src in ("template", "template_nudge")
    ]
    return max(tpl_js) if tpl_js else None


def _best_template_jepa(
    game: Game,
    team,
    scorer,
    *,
    offense: bool,
) -> tuple[dict[Player, Square], float] | None:
    """Najlepszy szablon MB w puli (nie tylko top_k JEPA)."""
    raw, source_by_fp = generate_all_candidates(
        game,
        team,
        offense=offense,
        templates_only=True,
    )
    best: tuple[dict[Player, Square], float] | None = None
    for assignment in raw:
        j = scorer.score_delta(game, team, assignment)
        if best is None or j > best[1]:
            best = (assignment, j)
    return best


def _snap_on_pitch_ok(
    own_snap: list,
    opp_snap: list,
    *,
    min_own: int,
    min_opp: int,
    balanced: bool,
) -> bool:
    if len(own_snap) < min_own or len(opp_snap) < min_opp:
        return False
    if balanced and len(own_snap) != len(opp_snap):
        return False
    return True


def _sync_export_bot_from_parent() -> None:
    cls = FormationExampleHybridBot
    parent = FormationHybridJepaBot
    for name in (
        "CHECKPOINT",
        "TOP_K",
        "GATE_DELTA",
        "PICK_MODE",
        "BLEND_WEIGHT",
        "MAX_FORMATION_MOVES",
        "MIN_PATH_PROB",
        "EXEC_PATH_PROB",
        "MAX_AVG_DIST",
        "NOOP_GATE",
        "OFFENSE_ONLY",
        "TEMPLATES_ONLY",
        "GENERATED_ONLY",
        "WITH_TEMPLATE_NUDGES",
        "NUDGE_STEP",
        "NUDGE_MAX_MOVERS",
        "EXEC_FALLBACK",
        "GATE_DELTA_TEMPLATE",
        "GATE_DELTA_GENERATED",
        "TEMPLATE_BIAS",
        "MIN_TEMPLATES_IN_TOP_K",
        "MIN_PATH_PROB_TEMPLATE",
        "GUARD_WEAK_GENERATED",
    ):
        setattr(cls, name, getattr(parent, name))
    if EXPORT_BOT_ID.lower() not in [b.lower() for b in botbowl.list_bots()]:
        botbowl.register_bot(EXPORT_BOT_ID, cls)


class FormationExampleHybridBot(FormationHybridJepaBot):
    BOT_ID = EXPORT_BOT_ID

    EXAMPLES: list[dict[str, Any]] = []
    OUT_DIR: Path = ROOT / "runs" / "viz" / "hybrid_generated_examples"
    TARGET_COUNT: int = 8
    MAX_PER_GAME: int = 2
    RELAX_EXEC: bool = False
    CURRENT_GAME_IDX: int = 0
    MIN_OWN_ON_PITCH: int = 11
    MIN_OPP_ON_PITCH: int = 11
    REQUIRE_BALANCED_ON_PITCH: bool = True
    SELECT: str = "any"
    OPPONENT: str = "scripted"
    _examples_per_game: dict[int, int] = {}

    @classmethod
    def reset_export(cls) -> None:
        cls.EXAMPLES = []
        cls._examples_per_game = {}
        cls.RELAX_EXEC = False
        cls.CURRENT_GAME_IDX = 0

    def _formation_step(self, game: Game) -> bool:
        offense = is_offense_drive(game, self.my_team)
        if not self._situation_ok(game, offense=offense):
            return False

        need_ranked = (
            self.EXEC_FALLBACK
            or self.GUARD_WEAK_GENERATED
            or self.MIN_TEMPLATES_IN_TOP_K > 0
        )
        assignment, h, stats, source, j, ranked = pick_best_hybrid_jepa(
            game,
            self.my_team,
            scorer=self._scorer,
            offense=offense,
            min_path_prob=self.MIN_PATH_PROB,
            max_avg_dist=self.MAX_AVG_DIST,
            top_k=self.TOP_K,
            gate_delta=self.GATE_DELTA,
            pick_mode=self.PICK_MODE,
            blend_weight=self.BLEND_WEIGHT,
            templates_only=self.TEMPLATES_ONLY,
            generated_only=self.GENERATED_ONLY,
            with_template_nudges=self.WITH_TEMPLATE_NUDGES,
            nudge_step=self.NUDGE_STEP,
            nudge_max_movers=self.NUDGE_MAX_MOVERS,
            template_bias=self.TEMPLATE_BIAS,
            min_templates_in_top_k=self.MIN_TEMPLATES_IN_TOP_K,
            min_path_prob_template=self.MIN_PATH_PROB_TEMPLATE,
            guard_weak_generated=self.GUARD_WEAK_GENERATED,
            return_ranked=need_ranked or True,
        )
        if not assignment or ranked is None:
            return False

        exec_path = (
            self.MIN_PATH_PROB
            if self.EXEC_PATH_PROB is None
            else self.EXEC_PATH_PROB
        )
        if self.GUARD_WEAK_GENERATED and ranked:
            assignment, h, j, source = refine_generated_with_template_exec(
                game,
                self.my_team,
                assignment=assignment,
                h=h,
                j=j,
                source=source,
                ranked=ranked,
                max_moves=self.MAX_FORMATION_MOVES,
                exec_path_prob=exec_path,
            )

        self.__class__.PICKS += 1
        key = source if source in self.SOURCE_STATS else "unknown"
        self.__class__.SOURCE_STATS[key] += 1

        gate_passed = True
        noop_j: float | None = None
        if self.NOOP_GATE:
            noop = _noop_assignment(self.my_team)
            if not noop:
                return False
            noop_j = self._scorer.score_delta(game, self.my_team, noop)
            gate_delta = self._gate_delta_for_source(source)
            if j <= noop_j + gate_delta:
                self.__class__.GATE_SKIPS += 1
                gate_passed = False

        candidates: list[tuple[dict, str]] = [(assignment, source)]
        if self.EXEC_FALLBACK and ranked:
            for alt_assignment, _ah, _aj, alt_source in ranked[1:]:
                if alt_assignment is assignment:
                    continue
                candidates.append((alt_assignment, alt_source))
                if len(candidates) >= 3:
                    break

        moved = False
        if gate_passed:
            for cand_assignment, cand_source in candidates:
                self._formation_targets = cand_assignment
                moved = queue_formation_moves(
                    game,
                    self.my_team,
                    cand_assignment,
                    self.actions,
                    path_to_moves=_path_to_move_actions(),
                    max_moves=self.MAX_FORMATION_MOVES,
                    min_path_prob=exec_path,
                )
                if moved:
                    if cand_source != source:
                        self.__class__.EXEC_FALLBACKS += 1
                        self.__class__.SOURCE_STATS[key] -= 1
                        fb_key = (
                            cand_source
                            if cand_source in self.SOURCE_STATS
                            else "unknown"
                        )
                        self.__class__.SOURCE_STATS[fb_key] += 1
                    break

            if moved:
                self.__class__.MOVES_EXECUTED += 1
            else:
                self.__class__.EXEC_FAILS += 1

        gen_exec = preview_formation_moves(
            game,
            self.my_team,
            assignment,
            max_moves=self.MAX_FORMATION_MOVES,
            min_path_prob=exec_path,
        )
        tpl_exec: list[dict] = []
        if tpl_preview := _best_template_jepa(
            game, self.my_team, self._scorer, offense=offense
        ):
            tpl_exec = preview_formation_moves(
                game,
                self.my_team,
                tpl_preview[0],
                max_moves=self.MAX_FORMATION_MOVES,
                min_path_prob=exec_path,
            )

        self._maybe_record_example(
            game,
            assignment=assignment,
            source=source,
            j=j,
            h=h,
            ranked=ranked,
            moved=moved and gate_passed,
            gate_passed=gate_passed,
            noop_j=noop_j,
            gen_exec=gen_exec,
            tpl_exec=tpl_exec,
        )
        return moved and gate_passed

    def _maybe_record_example(
        self,
        game: Game,
        *,
        assignment: dict[Player, Square],
        source: str,
        j: float,
        h: float,
        ranked: list[PickRow],
        moved: bool,
        gate_passed: bool,
        noop_j: float | None,
        gen_exec: list[dict],
        tpl_exec: list[dict],
    ) -> None:
        if len(self.EXAMPLES) >= self.TARGET_COUNT:
            return
        if source != "generated":
            return
        if _count_movers(self.my_team, assignment) < 2:
            return
        offense = is_offense_drive(game, self.my_team)
        tpl = _best_template_jepa(
            game, self.my_team, self._scorer, offense=offense
        )
        if tpl is None:
            return
        best_tpl, j_tpl = tpl
        gi = self.CURRENT_GAME_IDX
        if self._examples_per_game.get(gi, 0) >= self.MAX_PER_GAME:
            return
        if not moved and not self.RELAX_EXEC:
            return

        own_snap = snapshot_players(game, self.my_team)
        opp_snap = snapshot_opponents(game, self.my_team)
        if not _snap_on_pitch_ok(
            own_snap,
            opp_snap,
            min_own=self.MIN_OWN_ON_PITCH,
            min_opp=self.MIN_OPP_ON_PITCH,
            balanced=self.REQUIRE_BALANCED_ON_PITCH,
        ):
            return

        j_tpl_topk = _best_template_j_in_ranked(ranked)
        j_beats_tpl = j > j_tpl
        j_beats_tpl_topk = j_tpl_topk is None or j > j_tpl_topk
        questionable_global = (not j_beats_tpl) or h < 0.0
        questionable_pick = (not j_beats_tpl_topk) or h < 0.0
        questionable = questionable_pick
        sel = self.SELECT
        if sel == "good" and questionable:
            return
        if sel == "bad" and not questionable:
            return
        if sel == "bad_global" and not questionable_global:
            return

        ranked_top = [
            {
                "source": src,
                "h": float(rh),
                "j": float(rj),
            }
            for _a, rh, rj, src in ranked[:8]
        ]
        exec_gen_ids = {m["player_id"] for m in gen_exec}
        exec_tpl_ids = {m["player_id"] for m in tpl_exec}

        hs = game.state.home_team.state.score
        aws = game.state.away_team.state.score
        meta = {
            "game_idx": gi,
            "score": f"{hs}-{aws}",
            "opponent": self.OPPONENT,
            "j_gen": float(j),
            "j_tpl": float(j_tpl),
            "h_gen": float(h),
            "executed": moved,
            "gate_passed": gate_passed,
            "noop_j": float(noop_j) if noop_j is not None else None,
            "j_tpl_topk": float(j_tpl_topk) if j_tpl_topk is not None else None,
            "j_beats_tpl": j_beats_tpl,
            "j_beats_tpl_topk": j_beats_tpl_topk,
            "questionable": questionable,
            "questionable_global": questionable_global,
            "movers": _count_movers(self.my_team, assignment),
            "own_on_pitch": len(own_snap),
            "opp_on_pitch": len(opp_snap),
        }
        idx = len(self.EXAMPLES) + 1
        png_name = f"example_{idx:02d}.png"
        png_path = self.OUT_DIR / png_name
        self.OUT_DIR.mkdir(parents=True, exist_ok=True)
        fig = render_comparison_figure(
            game,
            self.my_team,
            own_snapshot=own_snap,
            opp_snapshot=opp_snap,
            chosen_gen=assignment,
            best_tpl=best_tpl,
            meta={**meta, "opponent": self.OPPONENT},
            exec_gen_ids=exec_gen_ids,
            exec_tpl_ids=exec_tpl_ids,
        )
        save_comparison_png(png_path, fig, dpi=300)
        row = {
            "index": idx,
            "png": png_name,
            "path": _rel_path(png_path),
            **meta,
            "executable_generated": gen_exec,
            "executable_template": tpl_exec,
            "ranked_top5": ranked_top,
            "why_notes": _explain_pick(
                j=j,
                j_tpl=j_tpl,
                j_tpl_topk=j_tpl_topk,
                h=h,
                noop_j=noop_j,
                gate_passed=gate_passed,
                moved=moved,
                gen_exec=gen_exec,
                movers=_count_movers(self.my_team, assignment),
            ),
        }
        self.EXAMPLES.append(row)
        self._examples_per_game[gi] = self._examples_per_game.get(gi, 0) + 1
        log(
            f"  zapisano {png_name} (mecz {gi}, executed={moved}, "
            f"dj={j - j_tpl:+.4f}, questionable={questionable})"
        )


def _explain_pick(
    *,
    j: float,
    j_tpl: float,
    j_tpl_topk: float | None,
    h: float,
    noop_j: float | None,
    gate_passed: bool,
    moved: bool,
    gen_exec: list[dict],
    movers: int,
) -> list[str]:
    notes: list[str] = []
    if movers > 1 and len(gen_exec) <= 1:
        notes.append(
            "Plan formacji przesuwa wielu graczy, ale silnik wykonuje max 1 ruch/ture "
            "(gruba strzalka); pozostale to przerywany plan."
        )
    if j_tpl_topk is not None and j <= j_tpl_topk:
        notes.append(
            "W puli top_k jest szablon MB z wyzszym J niz wybrany generated — "
            "to realny slaby pick pickera."
        )
    elif j <= j_tpl:
        notes.append(
            "Globalny max MB (poza top_k) ma wyzszy J niz wybor — prawy panel to "
            "inna pula niz lewy; w top_k wybor moze byc poprawny."
        )
    if h < 0:
        notes.append(f"Heurystyka formacji h={h:.2f} jest slaba (ujemna).")
    if noop_j is not None and j <= noop_j:
        notes.append("JEPA generated <= noop (gate powinien odrzucic).")
    if gate_passed and not moved and movers > 0:
        notes.append(
            "Gate przeszedl, ale brak legalnego ruchu (path_prob / TZ / used)."
        )
    if not gen_exec and movers > 0:
        notes.append("Zaden zaplanowany ruch nie spelnia exec_path_prob / pathfinding.")
    return notes


def _write_index(out: Path, cfg: dict, *, hybrid_cfg: dict) -> None:
    examples = FormationExampleHybridBot.EXAMPLES
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "hybrid_formation_viz_v2",
        "hybrid_cfg": hybrid_cfg,
        "count": len(examples),
        "examples": examples,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    opp = examples[0].get("opponent", "?") if examples else "?"
    lines = [
        "# Przykłady formacji hybrid (mecz vs bot przeciwny)",
        "",
        f"Wygenerowano: {payload['created_at']}. Konfiguracja: `{cfg.get('name', DEFAULT_CFG)}`. "
        f"**Bot przeciwny w meczu:** `{opp}`. Eksport: tylko snapy z **rowna liczba** graczy "
        f"stojacych na boisku (domyslnie min. 11 vs 11).",
        "",
        f"**Uwaga:** prawy panel to **alternatywny plan szablonu MB** (ten sam scorer JEPA). "
        f"Szare kropki = `{opp}` w meczu.",
        "",
        "## Legenda",
        "",
        f"- **Niebieski** — hybrid; **szary** — `{opp}`; **różowy** — piłka.",
        "- **Gruba zielona strzałka** — ruch faktycznie wykonywany w tej turze (max 1).",
        "- **Przerywana szara** — cel w planie formacji, ale nie wykonywany od razu.",
        "",
    ]
    for ex in examples:
        why = ex.get("why_notes") or []
        why_txt = (" ".join(why)) if why else ""
        lines.append(
            f"## {ex['png']}\n\n"
            f"Mecz {ex['game_idx']}, wynik {ex['score']}. "
            f"Na boisku: {ex.get('own_on_pitch', '?')} vs {ex.get('opp_on_pitch', '?')}. "
            f"JEPA generated={ex['j_gen']:.4f}, szablon MB={ex['j_tpl']:.4f} "
            f"(Δ={ex['j_gen'] - ex['j_tpl']:+.4f}). "
            f"Ruch wykonany: {'tak' if ex['executed'] else 'nie'}. "
            f"Questionable: {ex.get('questionable', '?')}. "
            f"{why_txt}\n"
        )
    (out / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", default=DEFAULT_CFG)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--games", type=int, default=30)
    p.add_argument("--away", default="scripted")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--select",
        choices=("any", "good", "bad", "bad_global"),
        default="any",
        help="good=OK w top_k i h>=0; bad=slaby pick w top_k; bad_global=stary filtr vs cala pula MB",
    )
    p.add_argument("--min-own-on-pitch", type=int, default=11)
    p.add_argument("--min-opp-on-pitch", type=int, default=11)
    p.add_argument(
        "--allow-unbalanced-pitch",
        action="store_true",
        help="Dopuszczaj nierowne liczby stojacych (np. 10 vs 9 po CAS)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "viz" / "hybrid_generated_examples",
    )
    args = p.parse_args()

    pin_backup: str | None = None
    if PIN_PATH.is_file():
        pin_backup = PIN_PATH.read_text(encoding="utf-8")

    try:
        import numpy as np

        np.random.seed(args.seed)

        hybrid_cfg = apply_variant(args.cfg)
        register_all()
        _sync_export_bot_from_parent()

        FormationExampleHybridBot.reset_export()
        FormationExampleHybridBot.TARGET_COUNT = args.count
        FormationExampleHybridBot.OUT_DIR = args.out
        FormationExampleHybridBot.MIN_OWN_ON_PITCH = args.min_own_on_pitch
        FormationExampleHybridBot.MIN_OPP_ON_PITCH = args.min_opp_on_pitch
        FormationExampleHybridBot.REQUIRE_BALANCED_ON_PITCH = (
            not args.allow_unbalanced_pitch
        )
        FormationExampleHybridBot.SELECT = args.select
        FormationExampleHybridBot.OPPONENT = args.away

        home = botbowl.make_bot(EXPORT_BOT_ID)
        away = make_bot(args.away)

        log(
            f"Eksport formacji: cfg={args.cfg} | cel={args.count} PNG | "
            f"do {args.games} meczy vs {args.away}"
        )

        game_idx = 0
        max_games = args.games
        for relaxed in (False, True):
            FormationExampleHybridBot.RELAX_EXEC = relaxed
            if relaxed:
                log("Poluzowanie filtra: zapis także gdy exec_fail (moved=False)")
            while (
                len(FormationExampleHybridBot.EXAMPLES) < args.count
                and game_idx < max_games
            ):
                FormationExampleHybridBot.CURRENT_GAME_IDX = game_idx
                run_games(
                    home,
                    away,
                    games=1,
                    quiet=True,
                    verbose=False,
                )
                game_idx += 1
            if len(FormationExampleHybridBot.EXAMPLES) >= args.count:
                break
            if not relaxed:
                max_games = max(max_games, game_idx + args.games)

        n = len(FormationExampleHybridBot.EXAMPLES)
        if n < args.count:
            log(f"Ostrzeżenie: zebrano tylko {n}/{args.count} przykładów")
        else:
            log(f"Zebrano {n} przykładów")

        _write_index(args.out, hybrid_cfg, hybrid_cfg=hybrid_cfg)
        log(f"Index -> {args.out / 'index.json'}")
        return 0 if n > 0 else 1
    finally:
        if pin_backup is not None:
            PIN_PATH.write_text(pin_backup, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
