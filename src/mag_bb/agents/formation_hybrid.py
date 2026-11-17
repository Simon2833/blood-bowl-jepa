"""Hybrid formations: MimicBot templates + generated candidates → unified pool."""
from __future__ import annotations

from typing import TYPE_CHECKING

from botbowl.core.model import Player, Square

from mag_bb.agents.formation_filters import FilterStats, filter_and_rank
from mag_bb.agents.formation_generator import generate_assignments
from mag_bb.agents.formations import (
    assign_players_to_formation,
    defense_formations,
    expand_assignment_nudges,
    is_offense_drive,
    offense_formations,
)

if TYPE_CHECKING:
    from botbowl.core.game import Game
    from botbowl.core.model import Team


def _fingerprint(assignment: dict[Player, Square]) -> tuple[tuple[int, int, int], ...]:
    return tuple(sorted((id(p), sq.x, sq.y) for p, sq in assignment.items()))


def generate_all_candidates(
    game: Game,
    team: Team,
    *,
    offense: bool,
    with_template_nudges: bool = False,
    nudge_step: int = 1,
    nudge_max_movers: int = 2,
    templates_only: bool = False,
    generated_only: bool = False,
) -> tuple[list[dict[Player, Square]], dict[tuple[tuple[int, int, int], ...], str]]:
    """Unified candidate pool: MimicBot templates + generated.

    Returns:
        candidates: list of assignments
        source_by_fp: fingerprint -> "template" | "template_nudge" | "generated"
    """
    if templates_only and generated_only:
        raise ValueError("templates_only and generated_only are mutually exclusive")

    candidates: list[dict[Player, Square]] = []
    source_by_fp: dict[tuple[tuple[int, int, int], ...], str] = {}
    seen: set[tuple[tuple[int, int, int], ...]] = set()

    if not generated_only:
        formations = offense_formations() if offense else defense_formations()
        for formation in formations:
            assignment = assign_players_to_formation(game, team, formation)
            if not assignment:
                continue
            fp = _fingerprint(assignment)
            if fp not in seen:
                seen.add(fp)
                source_by_fp[fp] = "template"
                candidates.append(assignment)

                if with_template_nudges:
                    for nudged in expand_assignment_nudges(
                        game, team, assignment, step=nudge_step, max_movers=nudge_max_movers
                    ):
                        nfp = _fingerprint(nudged)
                        if nfp not in seen:
                            seen.add(nfp)
                            source_by_fp[nfp] = "template_nudge"
                            candidates.append(nudged)

    if not templates_only:
        generated = generate_assignments(game, team, offense=offense)
        for assignment in generated:
            fp = _fingerprint(assignment)
            if fp not in seen:
                seen.add(fp)
                source_by_fp[fp] = "generated"
                candidates.append(assignment)

    return candidates, source_by_fp


def _source_for(source_by_fp: dict[tuple[tuple[int, int, int], ...], str], assignment: dict) -> str:
    return source_by_fp.get(_fingerprint(assignment), "unknown")


class HybridSourceDiag:
    """Agregaty margin JEPA: generated vs najlepszy szablon MB."""

    PICKS = 0
    GEN_BEATS_TPL = 0
    TPL_BEATS_GEN = 0
    TIES = 0
    MARGIN_SUM = 0.0
    CHOSEN_GENERATED = 0
    CHOSEN_TEMPLATE = 0
    BEST_GEN_J_SUM = 0.0
    BEST_TPL_J_SUM = 0.0

    @classmethod
    def reset(cls) -> None:
        cls.PICKS = 0
        cls.GEN_BEATS_TPL = 0
        cls.TPL_BEATS_GEN = 0
        cls.TIES = 0
        cls.MARGIN_SUM = 0.0
        cls.CHOSEN_GENERATED = 0
        cls.CHOSEN_TEMPLATE = 0
        cls.BEST_GEN_J_SUM = 0.0
        cls.BEST_TPL_J_SUM = 0.0

    @classmethod
    def record(
        cls,
        *,
        best_template_j: float,
        best_generated_j: float,
        chosen_source: str,
        chosen_j: float,
        epsilon: float = 1e-6,
    ) -> None:
        cls.PICKS += 1
        margin = best_generated_j - best_template_j
        cls.MARGIN_SUM += margin
        cls.BEST_GEN_J_SUM += best_generated_j
        cls.BEST_TPL_J_SUM += best_template_j
        if margin > epsilon:
            cls.GEN_BEATS_TPL += 1
        elif margin < -epsilon:
            cls.TPL_BEATS_GEN += 1
        else:
            cls.TIES += 1
        if chosen_source == "generated":
            cls.CHOSEN_GENERATED += 1
        elif chosen_source in ("template", "template_nudge"):
            cls.CHOSEN_TEMPLATE += 1

    @classmethod
    def get_stats(cls) -> dict[str, int | float]:
        n = max(cls.PICKS, 1)
        return {
            "picks": cls.PICKS,
            "gen_beats_tpl": cls.GEN_BEATS_TPL,
            "tpl_beats_gen": cls.TPL_BEATS_GEN,
            "ties": cls.TIES,
            "pct_gen_beats_tpl": round(100.0 * cls.GEN_BEATS_TPL / n, 1),
            "avg_margin_gen_minus_tpl": round(cls.MARGIN_SUM / n, 4),
            "avg_best_gen_j": round(cls.BEST_GEN_J_SUM / n, 4),
            "avg_best_tpl_j": round(cls.BEST_TPL_J_SUM / n, 4),
            "chosen_generated": cls.CHOSEN_GENERATED,
            "chosen_template": cls.CHOSEN_TEMPLATE,
            "pct_chosen_generated": round(100.0 * cls.CHOSEN_GENERATED / n, 1),
        }


PickRow = tuple[dict[Player, Square], float, float, str]


def _rank_with_template_quota(
    game: Game,
    team: Team,
    raw: list[dict[Player, Square]],
    source_by_fp: dict[tuple[tuple[int, int, int], ...], str],
    *,
    offense: bool,
    min_path_prob: float,
    max_avg_dist: float,
    top_k: int,
    min_templates_in_top_k: int,
    min_path_prob_template: float | None = None,
) -> tuple[list[tuple[dict[Player, Square], float]], FilterStats]:
    """Top-K po heurystyce h, ale min N slotów dla szablonów MB (inaczej wypadają z puli JEPA)."""
    if min_templates_in_top_k <= 0:
        return filter_and_rank(
            game,
            team,
            raw,
            offense=offense,
            min_path_prob=min_path_prob,
            max_avg_dist=max_avg_dist,
            top_k=top_k,
        )

    tpl_path = (
        min_path_prob_template
        if min_path_prob_template is not None
        else min(min_path_prob, 0.33)
    )

    tpl_raw: list[dict[Player, Square]] = []
    gen_raw: list[dict[Player, Square]] = []
    for a in raw:
        src = _source_for(source_by_fp, a)
        if src in ("template", "template_nudge"):
            tpl_raw.append(a)
        elif src == "generated":
            gen_raw.append(a)

    quota = min(min_templates_in_top_k, top_k, len(tpl_raw) if tpl_raw else 0)
    gen_k = max(1, top_k - quota)

    ranked_tpl, stats = filter_and_rank(
        game,
        team,
        tpl_raw,
        offense=offense,
        min_path_prob=tpl_path,
        max_avg_dist=max_avg_dist,
        top_k=max(quota, 1) if tpl_raw else 0,
    )
    if quota > 0 and not ranked_tpl and tpl_raw:
        ranked_tpl, _ = filter_and_rank(
            game,
            team,
            tpl_raw,
            offense=offense,
            min_path_prob=min(tpl_path, 0.25),
            max_avg_dist=max_avg_dist,
            top_k=quota,
        )
    if quota > 0 and not ranked_tpl and tpl_raw:
        ranked_tpl, _ = filter_and_rank(
            game,
            team,
            tpl_raw,
            offense=offense,
            min_path_prob=0.0,
            max_avg_dist=max_avg_dist,
            top_k=quota,
        )
    ranked_gen, stats_g = filter_and_rank(
        game,
        team,
        gen_raw,
        offense=offense,
        min_path_prob=min_path_prob,
        max_avg_dist=max_avg_dist,
        top_k=gen_k,
    )
    stats.n_generated = stats_g.n_generated + len(tpl_raw) + len(gen_raw)
    stats.n_hard_pass = stats_g.n_hard_pass
    stats.n_soft_pass = stats_g.n_soft_pass

    merged: list[tuple[dict[Player, Square], float]] = []
    seen: set[tuple[tuple[int, int, int], ...]] = set()
    for block in (ranked_tpl[:quota], ranked_gen):
        for assignment, h in block:
            fp = _fingerprint(assignment)
            if fp in seen:
                continue
            seen.add(fp)
            merged.append((assignment, h))

    if len(merged) < top_k:
        fill, _ = filter_and_rank(
            game,
            team,
            raw,
            offense=offense,
            min_path_prob=min_path_prob,
            max_avg_dist=max_avg_dist,
            top_k=top_k,
        )
        for assignment, h in fill:
            if len(merged) >= top_k:
                break
            fp = _fingerprint(assignment)
            if fp in seen:
                continue
            seen.add(fp)
            merged.append((assignment, h))

    stats.n_ranked = len(merged[:top_k])
    return merged[:top_k], stats


def _guard_weak_generated_pick(rows: list[PickRow], chosen: int) -> int:
    """Generated z ujemnym h przy szablonie o podobnym J → wybierz MB (stabilniejszy plan)."""
    _a, h, j, source = rows[chosen]
    if h < -1.5 and len(rows) > 1:
        best_h_idx = max(range(len(rows)), key=lambda i: rows[i][1])
        if rows[best_h_idx][1] > h + 2.0:
            return best_h_idx
    if source != "generated":
        return chosen
    tpl_idx = [
        i for i, r in enumerate(rows) if r[3] in ("template", "template_nudge")
    ]
    if not tpl_idx:
        return chosen
    best_tpl = max(tpl_idx, key=lambda i: (rows[i][2], rows[i][1]))
    _a2, h2, j2, _s2 = rows[best_tpl]
    if h2 > h and j2 >= j - 1e-5:
        return best_tpl
    if h < -1.0 and h2 > h + 0.5:
        return best_tpl
    if h < 0.0 and h2 >= 0.0:
        return best_tpl
    return chosen


def _best_exec_pick_score(
    game: Game,
    team: Team,
    assignment: dict[Player, Square],
    *,
    max_moves: int,
    min_path_prob: float,
) -> float:
    from mag_bb.agents.formations import preview_formation_moves

    prev = preview_formation_moves(
        game,
        team,
        assignment,
        max_moves=max_moves,
        min_path_prob=min_path_prob,
    )
    if not prev:
        return 0.0
    return max(float(m["pick_score"]) for m in prev)


def refine_generated_with_template_exec(
    game: Game,
    team: Team,
    *,
    assignment: dict[Player, Square],
    h: float,
    j: float,
    source: str,
    ranked: list[PickRow],
    max_moves: int,
    exec_path_prob: float,
) -> tuple[dict[Player, Square], float, float, str]:
    """Generated z gorszym pierwszym ruchem niż szablon (MB) w puli → przełącz na MB."""
    if source != "generated":
        return assignment, h, j, source
    tpl_rows = [r for r in ranked if r[3] in ("template", "template_nudge")]
    if not tpl_rows:
        offense = is_offense_drive(game, team)
        raw_tpl, src_fp = generate_all_candidates(
            game, team, offense=offense, templates_only=True,
        )
        if raw_tpl:
            ranked_tpl, _ = filter_and_rank(
                game,
                team,
                raw_tpl,
                offense=offense,
                min_path_prob=0.0,
                max_avg_dist=8.0,
                top_k=3,
            )
            if ranked_tpl:
                tpl_a, tpl_h = ranked_tpl[0]
                tpl_src = _source_for(src_fp, tpl_a)
                tpl_rows = [(tpl_a, tpl_h, j, tpl_src)]
        if not tpl_rows:
            return assignment, h, j, source
    gen_score = _best_exec_pick_score(
        game, team, assignment, max_moves=max_moves, min_path_prob=exec_path_prob
    )
    best_tpl = max(tpl_rows, key=lambda r: (r[2], r[1]))
    tpl_a, tpl_h, tpl_j, tpl_src = best_tpl
    tpl_score = _best_exec_pick_score(
        game, team, tpl_a, max_moves=max_moves, min_path_prob=exec_path_prob
    )
    tpl_j_pool = max(r[2] for r in tpl_rows)
    j_loses_tpl_topk = j < tpl_j_pool - 1e-7
    if (
        tpl_score >= gen_score + 2.0
        or (gen_score <= 2.0 and tpl_score >= gen_score + 4.0)
        or (h <= -1.0 and tpl_score > gen_score + 1.0)
        or (h < 0.0 and tpl_score > gen_score + 0.5)
        or (j_loses_tpl_topk and tpl_score > gen_score + 2.0)
    ):
        return tpl_a, tpl_h, tpl_j, tpl_src
    return assignment, h, j, source


def pick_best_hybrid(
    game: Game,
    team: Team,
    *,
    offense: bool,
    min_path_prob: float = 0.5,
    max_avg_dist: float = 8.0,
    top_k: int = 8,
) -> tuple[dict[Player, Square], float, FilterStats, str]:
    """Heuristic-only pick from hybrid pool (baseline for hybrid)."""
    raw, source_by_fp = generate_all_candidates(game, team, offense=offense)
    ranked, stats = filter_and_rank(
        game, team, raw, offense=offense,
        min_path_prob=min_path_prob, max_avg_dist=max_avg_dist, top_k=top_k,
    )
    if not ranked:
        return {}, float("-inf"), stats, "none"

    assignment, h = ranked[0]
    source = _source_for(source_by_fp, assignment)
    return assignment, h, stats, source


def _score_hybrid_rows(
    game: Game,
    team: Team,
    ranked: list[tuple[dict[Player, Square], float]],
    source_by_fp: dict[tuple[tuple[int, int, int], ...], str],
    scorer,
    *,
    template_bias: float,
) -> list[PickRow]:
    rows: list[PickRow] = []
    for assignment, h in ranked:
        j = scorer.score_delta(game, team, assignment)
        source = _source_for(source_by_fp, assignment)
        if template_bias and source in ("template", "template_nudge"):
            j += template_bias
        rows.append((assignment, h, j, source))
    return rows


def _choose_hybrid_row(
    rows: list[PickRow],
    stats: FilterStats,
    *,
    pick_mode: str,
    gate_delta: float,
    blend_weight: float,
) -> int:
    hs = [r[1] for r in rows]
    js = [r[2] for r in rows]

    def _z(vals: list[float]) -> list[float]:
        if len(vals) < 2:
            return [0.0] * len(vals)
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / len(vals)
        s = var**0.5
        if s < 1e-9:
            return [0.0] * len(vals)
        return [(v - m) / s for v in vals]

    heuristic_idx = max(range(len(rows)), key=lambda i: (rows[i][1], rows[i][2]))
    jepa_idx = max(range(len(rows)), key=lambda i: (rows[i][2], rows[i][1]))

    if pick_mode == "blend":
        jz = _z(js)
        chosen = max(range(len(rows)), key=lambda i: hs[i] + blend_weight * jz[i])
    elif pick_mode == "jepa_max":
        chosen = jepa_idx if js[jepa_idx] > js[heuristic_idx] + gate_delta else heuristic_idx
    else:
        chosen = heuristic_idx
        if rows[jepa_idx][2] > rows[heuristic_idx][2] + gate_delta:
            chosen = jepa_idx

    h_ch = rows[chosen][1]
    h_best = rows[heuristic_idx][1]
    if h_ch < 0.0 and h_best > h_ch + 1.5:
        chosen = heuristic_idx

    if chosen != heuristic_idx:
        stats.jepa_overrides += 1
    return chosen


def pick_best_hybrid_jepa(
    game: Game,
    team: Team,
    *,
    scorer,
    offense: bool,
    min_path_prob: float = 0.5,
    max_avg_dist: float = 8.0,
    top_k: int = 8,
    gate_delta: float = 0.02,
    pick_mode: str = "tie_break",
    blend_weight: float = 0.75,
    templates_only: bool = False,
    generated_only: bool = False,
    with_template_nudges: bool = False,
    nudge_step: int = 1,
    nudge_max_movers: int = 2,
    template_bias: float = 0.0,
    min_templates_in_top_k: int = 0,
    min_path_prob_template: float | None = None,
    guard_weak_generated: bool = False,
    record_diag: bool = True,
    return_ranked: bool = False,
) -> tuple[
    dict[Player, Square],
    float,
    FilterStats,
    str,
    float,
    list[PickRow] | None,
]:
    """JEPA-informed pick from hybrid pool.

    Returns:
        assignment, heuristic_score, stats, source, jepa_score, ranked_rows (optional)
    """
    raw, source_by_fp = generate_all_candidates(
        game,
        team,
        offense=offense,
        templates_only=templates_only,
        generated_only=generated_only,
        with_template_nudges=with_template_nudges,
        nudge_step=nudge_step,
        nudge_max_movers=nudge_max_movers,
    )
    ranked, stats = _rank_with_template_quota(
        game,
        team,
        raw,
        source_by_fp,
        offense=offense,
        min_path_prob=min_path_prob,
        max_avg_dist=max_avg_dist,
        top_k=top_k,
        min_templates_in_top_k=min_templates_in_top_k,
        min_path_prob_template=min_path_prob_template,
    )
    empty_ranked: list[PickRow] | None = [] if return_ranked else None
    if not ranked:
        return {}, float("-inf"), stats, "none", float("-inf"), empty_ranked

    rows = _score_hybrid_rows(
        game, team, ranked, source_by_fp, scorer, template_bias=template_bias,
    )
    chosen = _choose_hybrid_row(
        rows, stats, pick_mode=pick_mode, gate_delta=gate_delta, blend_weight=blend_weight,
    )
    if guard_weak_generated:
        chosen = _guard_weak_generated_pick(rows, chosen)

    if record_diag:
        tpl_js = [r[2] for r in rows if r[3] in ("template", "template_nudge")]
        gen_js = [r[2] for r in rows if r[3] == "generated"]
        best_tpl = max(tpl_js) if tpl_js else None
        best_gen = max(gen_js) if gen_js else None
        assignment, _h, j, source = rows[chosen]
        if tpl_js and gen_js:
            HybridSourceDiag.record(
                best_template_j=best_tpl,
                best_generated_j=best_gen,
                chosen_source=source,
                chosen_j=j,
            )

    assignment, h, j, source = rows[chosen]
    ranked_out = rows if return_ranked else None
    return assignment, h, stats, source, j, ranked_out
