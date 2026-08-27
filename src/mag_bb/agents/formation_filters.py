"""Szybkie filtry kandydatów formacji: legalność + nonsense → top-K."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import botbowl.core.pathfinding as pf
from botbowl.core.model import Player, Square

if TYPE_CHECKING:
    from botbowl.core.game import Game
    from botbowl.core.model import Team


@dataclass
class FilterStats:
    n_generated: int = 0
    n_hard_pass: int = 0
    n_soft_pass: int = 0
    n_ranked: int = 0
    jepa_overrides: int = 0
    score_skips: int = 0
    soft_fallback: bool = False
    hard_reject_reasons: dict[str, int] = field(default_factory=dict)
    soft_reject_reasons: dict[str, int] = field(default_factory=dict)

    def bump_hard(self, reason: str) -> None:
        self.hard_reject_reasons[reason] = self.hard_reject_reasons.get(reason, 0) + 1

    def bump_soft(self, reason: str) -> None:
        self.soft_reject_reasons[reason] = self.soft_reject_reasons.get(reason, 0) + 1

    def to_dict(self) -> dict:
        return {
            "n_generated": self.n_generated,
            "n_hard_pass": self.n_hard_pass,
            "n_soft_pass": self.n_soft_pass,
            "n_ranked": self.n_ranked,
            "jepa_overrides": self.jepa_overrides,
            "score_skips": self.score_skips,
            "soft_fallback": self.soft_fallback,
            "hard_reject_reasons": dict(self.hard_reject_reasons),
            "soft_reject_reasons": dict(self.soft_reject_reasons),
        }


@dataclass
class AggregateFilterStats:
    """Akumulacja diagnostyki w trakcie meczy."""

    activations: int = 0
    empty_picks: int = 0
    sum_generated: int = 0
    sum_hard: int = 0
    sum_soft: int = 0
    sum_ranked: int = 0
    sum_jepa_overrides: int = 0
    sum_score_skips: int = 0
    soft_fallbacks: int = 0

    def add(self, stats: FilterStats, *, picked: bool) -> None:
        self.activations += 1
        if not picked:
            self.empty_picks += 1
        self.sum_generated += stats.n_generated
        self.sum_hard += stats.n_hard_pass
        self.sum_soft += stats.n_soft_pass
        self.sum_ranked += stats.n_ranked
        self.sum_jepa_overrides += stats.jepa_overrides
        self.sum_score_skips += stats.score_skips
        if stats.soft_fallback:
            self.soft_fallbacks += 1

    def to_dict(self) -> dict:
        n = max(self.activations, 1)
        return {
            "activations": self.activations,
            "empty_picks": self.empty_picks,
            "mean_generated": round(self.sum_generated / n, 2),
            "mean_hard_pass": round(self.sum_hard / n, 2),
            "mean_soft_pass": round(self.sum_soft / n, 2),
            "mean_ranked": round(self.sum_ranked / n, 2),
            "jepa_overrides_total": self.sum_jepa_overrides,
            "score_skips_total": self.sum_score_skips,
            "soft_fallbacks": self.soft_fallbacks,
        }


def score_assignment(
    game: Game,
    team: Team,
    assignment: dict[Player, Square],
) -> float:
    if not assignment:
        return float("-inf")

    score = 0.0
    for player, target in assignment.items():
        if player.position is None:
            continue
        dist = player.position.distance(target, manhattan=True)
        score -= float(dist)
        if game.num_tackle_zones_at(player, target) == 0:
            score += 1.5

    ball = game.get_ball_position()
    carrier = game.get_ball_carrier()
    if ball is not None and carrier is not None:
        if carrier.team == team:
            ez = game.get_opp_endzone_x(team)
            score += 0.3 * sum(
                1.0 for sq in assignment.values() if abs(sq.x - ez) <= abs(ball.x - ez) + 2
            )
            # cage density: ile sojuszników na adjacent do BC (celów)
            if carrier.position is not None:
                focus = assignment.get(carrier, carrier.position)
                fx, fy = focus.x, focus.y
                adj = 0
                for p, sq in assignment.items():
                    if p is carrier:
                        continue
                    if abs(sq.x - fx) + abs(sq.y - fy) == 1:
                        adj += 1
                    elif max(abs(sq.x - fx), abs(sq.y - fy)) == 1:
                        adj += 0.5
                score += 2.0 * adj
                if adj == 0:
                    score -= 1.0
        else:
            avg_ball_dist = sum(sq.distance(ball, manhattan=True) for sq in assignment.values())
            score -= 0.15 * avg_ball_dist / len(assignment)
            # contain: bliżej linii między piłką a własnym EZ
            opp = game.get_opp_team(team)
            own_ez = game.get_opp_endzone_x(opp)
            mid_x = (ball.x + own_ez) / 2.0
            score += 0.4 * sum(1.0 for sq in assignment.values() if abs(sq.x - mid_x) <= 2.0)

    # mark: TZ na przeciwniku z bezpiecznego pola
    opp = game.get_opp_team(team)
    for p in opp.players:
        if p.position is None or not p.state.up:
            continue
        for sq in assignment.values():
            if abs(sq.x - p.position.x) <= 1 and abs(sq.y - p.position.y) <= 1:
                if (sq.x, sq.y) != (p.position.x, p.position.y):
                    score += 0.35
                    break
    return score


def hard_filter_ok(
    game: Game,
    team: Team,
    assignment: dict[Player, Square],
    *,
    min_path_prob: float,
    stats: FilterStats | None = None,
) -> bool:
    if not assignment:
        if stats:
            stats.bump_hard("empty")
        return False

    coords = [(sq.x, sq.y) for sq in assignment.values()]
    if len(coords) != len(set(coords)):
        if stats:
            stats.bump_hard("collision")
        return False

    for player, target in assignment.items():
        if player.position is None or player.state.used or not player.state.up:
            if stats:
                stats.bump_hard("player_state")
            return False
        if target is None or game.is_out_of_bounds(target):
            if stats:
                stats.bump_hard("oob")
            return False
        at = game.get_player_at(target)
        if at is not None and at.team != team:
            if stats:
                stats.bump_hard("opp_occupied")
            return False
        if at is not None and at.team == team and at is not player:
            if at not in assignment or assignment[at] == target:
                if stats:
                    stats.bump_hard("own_occupied")
                return False

        if player.position == target:
            continue
        path = pf.get_safest_path(game, player, target)
        if path is None or path.prob < min_path_prob:
            if stats:
                stats.bump_hard("no_path")
            return False

    return True


def soft_filter_ok(
    game: Game,
    team: Team,
    assignment: dict[Player, Square],
    *,
    offense: bool,
    max_avg_dist: float,
    stats: FilterStats | None = None,
) -> bool:
    """Luźniejszy soft: odrzuca tylko oczywisty nonsense."""
    if not assignment:
        if stats:
            stats.bump_soft("empty")
        return False

    dists = []
    for player, target in assignment.items():
        if player.position is None:
            if stats:
                stats.bump_soft("no_pos")
            return False
        dists.append(player.position.distance(target, manhattan=True))
    avg_dist = sum(dists) / len(dists)
    if avg_dist > max_avg_dist:
        if stats:
            stats.bump_soft("avg_dist")
        return False

    # zapaść tylko gdy wszyscy na 1 polu
    uniq = {(sq.x, sq.y) for sq in assignment.values()}
    if len(assignment) > 2 and len(uniq) <= 1:
        if stats:
            stats.bump_soft("density")
        return False

    xs = [sq.x for sq in assignment.values()]
    mean_x = sum(xs) / len(xs)
    ball = game.get_ball_position()

    if offense:
        ez = game.get_opp_endzone_x(team)
        cur_xs = [p.position.x for p in assignment if p.position is not None]
        if cur_xs:
            cur_mean = sum(cur_xs) / len(cur_xs)
            # tylko wyraźny odwrót od EZ
            if ez > cur_mean and mean_x < cur_mean - 2.5:
                if stats:
                    stats.bump_soft("retreat")
                return False
            if ez < cur_mean and mean_x > cur_mean + 2.5:
                if stats:
                    stats.bump_soft("retreat")
                return False
    else:
        if ball is not None:
            avg_ball = sum(sq.distance(ball, manhattan=True) for sq in assignment.values()) / len(
                assignment
            )
            if avg_ball > 10.0:
                if stats:
                    stats.bump_soft("far_from_ball")
                return False

    return True


def filter_and_rank(
    game: Game,
    team: Team,
    candidates: list[dict[Player, Square]],
    *,
    offense: bool,
    min_path_prob: float = 0.25,
    max_avg_dist: float = 8.0,
    top_k: int = 8,
) -> tuple[list[tuple[dict[Player, Square], float]], FilterStats]:
    stats = FilterStats(n_generated=len(candidates))
    hard_ok: list[dict[Player, Square]] = []
    for a in candidates:
        if hard_filter_ok(game, team, a, min_path_prob=min_path_prob, stats=stats):
            hard_ok.append(a)
    stats.n_hard_pass = len(hard_ok)

    soft_ok: list[dict[Player, Square]] = []
    for a in hard_ok:
        if soft_filter_ok(
            game, team, a, offense=offense, max_avg_dist=max_avg_dist, stats=stats
        ):
            soft_ok.append(a)
    if soft_ok:
        pool = soft_ok
    else:
        pool = hard_ok
        stats.soft_fallback = bool(hard_ok)
    stats.n_soft_pass = len(soft_ok)

    ranked = [(a, score_assignment(game, team, a)) for a in pool]
    ranked.sort(key=lambda x: x[1], reverse=True)
    ranked = ranked[:top_k]
    stats.n_ranked = len(ranked)
    return ranked, stats
