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
) -> tuple[list[dict[Player, Square]], dict[tuple[tuple[int, int, int], ...], str]]:
    """Unified candidate pool: MimicBot templates + generated.

    Returns:
        candidates: list of assignments
        source_by_fp: fingerprint -> "template" | "template_nudge" | "generated"
    """
    candidates: list[dict[Player, Square]] = []
    source_by_fp: dict[tuple[tuple[int, int, int], ...], str] = {}
    seen: set[tuple[tuple[int, int, int], ...]] = set()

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
    template_bias: float = 0.0,
) -> tuple[dict[Player, Square], float, FilterStats, str, float]:
    """JEPA-informed pick from hybrid pool.

    Returns:
        assignment, heuristic_score, stats, source, jepa_score
    """
    raw, source_by_fp = generate_all_candidates(
        game, team, offense=offense, templates_only=templates_only,
    )
    ranked, stats = filter_and_rank(
        game, team, raw, offense=offense,
        min_path_prob=min_path_prob, max_avg_dist=max_avg_dist, top_k=top_k,
    )
    if not ranked:
        return {}, float("-inf"), stats, "none", float("-inf")

    rows: list[tuple[dict[Player, Square], float, float, str]] = []
    for assignment, h in ranked:
        j = scorer.score_delta(game, team, assignment)
        source = _source_for(source_by_fp, assignment)
        if template_bias and source in ("template", "template_nudge"):
            j += template_bias
        rows.append((assignment, h, j, source))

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

    heuristic_idx = 0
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

    if chosen != heuristic_idx:
        stats.jepa_overrides += 1

    assignment, h, j, source = rows[chosen]
    return assignment, h, stats, source, j
