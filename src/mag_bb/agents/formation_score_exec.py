"""Tryb B: formacja = scoring vs noop; egzekucja tylko gdy lepsza, przez path_to_move_actions."""
from __future__ import annotations

from typing import TYPE_CHECKING

from botbowl.core.model import Player, Square

from mag_bb.agents.formation_filters import FilterStats, filter_and_rank, score_assignment
from mag_bb.agents.formation_generator import generate_assignments
from mag_bb.agents.formations import is_offense_drive, queue_formation_moves

if TYPE_CHECKING:
    from botbowl.core.game import Game
    from botbowl.core.model import Team


def _noop_assignment(game: Game, team: Team) -> dict[Player, Square]:
    return {
        p: p.position
        for p in team.players
        if p.position is not None and p.state.up and not p.state.used
    }


def score_gated_pick(
    game: Game,
    team: Team,
    *,
    scorer=None,
    offense: bool | None = None,
    min_path_prob: float = 0.25,
    max_avg_dist: float = 8.0,
    top_k: int = 8,
    score_margin: float = 0.5,
    delta_override: float = 0.0,
    pick_mode: str = "heuristic",
) -> tuple[dict[Player, Square], float, FilterStats, bool]:
    """
    Zwraca (assignment, score, stats, should_execute).
    should_execute=False → zostaw END_TURN scripted (noop lepszy / remis).
    """
    if offense is None:
        offense = is_offense_drive(game, team)

    raw = generate_assignments(game, team, offense=offense)
    ranked, stats = filter_and_rank(
        game,
        team,
        raw,
        offense=offense,
        min_path_prob=min_path_prob,
        max_avg_dist=max_avg_dist,
        top_k=top_k,
    )
    noop = _noop_assignment(game, team)
    if not noop:
        return {}, float("-inf"), stats, False

    noop_h = score_assignment(game, team, noop)

    if not ranked:
        return noop, noop_h, stats, False

    if scorer is None or pick_mode == "heuristic":
        best_a, best_h = ranked[0]
        if best_h <= noop_h + score_margin:
            stats.score_skips += 1
            return noop, noop_h, stats, False
        return best_a, best_h, stats, True

    # JEPA: porównaj score_delta best vs noop
    rows: list[tuple[dict[Player, Square], float, float]] = []
    for assignment, h in ranked:
        j = scorer.score_delta(game, team, assignment)
        rows.append((assignment, h, j))
    noop_j = scorer.score_delta(game, team, noop)

    jepa_idx = max(range(len(rows)), key=lambda i: (rows[i][2], rows[i][1]))
    best_a, best_h, best_j = rows[jepa_idx]

    if best_j > rows[0][2] + 1e-9 or jepa_idx != 0:
        # override względem samej heurystyki w top-K
        if best_j > rows[0][2]:
            stats.jepa_overrides += 1

    if best_j <= noop_j + delta_override:
        stats.score_skips += 1
        return noop, noop_h, stats, False

    return best_a, best_h, stats, True


def execute_if_better(
    game: Game,
    team: Team,
    actions: list,
    *,
    path_to_moves,
    scorer=None,
    min_path_prob: float = 0.25,
    exec_path_prob: float = 0.9,
    max_avg_dist: float = 8.0,
    top_k: int = 8,
    score_margin: float = 0.5,
    delta_override: float = 0.0,
    pick_mode: str = "heuristic",
    max_moves: int = 1,
) -> tuple[bool, FilterStats, dict[Player, Square]]:
    """Pick score-gated; jeśli warto — ruch(y) przez scripted path_to_move_actions."""
    assignment, _score, stats, should = score_gated_pick(
        game,
        team,
        scorer=scorer,
        min_path_prob=min_path_prob,
        max_avg_dist=max_avg_dist,
        top_k=top_k,
        score_margin=score_margin,
        delta_override=delta_override,
        pick_mode=pick_mode,
    )
    if not should or not assignment:
        return False, stats, assignment

    ok = queue_formation_moves(
        game,
        team,
        assignment,
        actions,
        path_to_moves=path_to_moves,
        max_moves=max_moves,
        min_path_prob=exec_path_prob,
    )
    return ok, stats, assignment
