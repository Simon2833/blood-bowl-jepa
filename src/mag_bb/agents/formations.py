"""Kandydaci formacji i heurystyczny scorer (baseline bez JEPA)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import botbowl
from botbowl.core.model import Formation, Player, Square

if TYPE_CHECKING:
    from botbowl.core.game import Game
    from botbowl.core.model import Team


def _ensure_mimicbot_formations():
    import sys
    from pathlib import Path

    mimic = Path(__file__).resolve().parents[3] / "external" / "mimicbot-src" / "mimicbot"
    if str(mimic) not in sys.path:
        sys.path.insert(0, str(mimic))


def offense_formations() -> list[Formation]:
    _ensure_mimicbot_formations()
    from default_formations import (  # noqa: WPS433
        get_heavy_flank_offense,
        get_line_offense,
        get_wedge_offense,
    )

    return [
        get_wedge_offense(),
        get_line_offense(),
        get_heavy_flank_offense(),
    ]


def defense_formations() -> list[Formation]:
    _ensure_mimicbot_formations()
    from default_formations import (  # noqa: WPS433
        get_chevron_defense,
        get_spread_defense,
        get_zone_defense,
    )

    return [
        get_zone_defense(),
        get_spread_defense(),
        get_chevron_defense(),
    ]


def _formation_slots(game: Game, team: Team, formation: Formation) -> list[tuple[str, Square]]:
    home = team == game.state.home_team
    slots: list[tuple[str, Square]] = []
    for y, row in enumerate(formation.formation):
        for x, role in enumerate(row):
            if role == "-":
                continue
            yy = y + 1
            xx = x + 1 if not home else game.arena.width - x - 2
            slots.append((role, game.get_square(xx, yy)))
    return slots


def assign_players_to_formation(
    game: Game,
    team: Team,
    formation: Formation,
) -> dict[Player, Square]:
    """Przypisanie pionków na boisku do slotów formacji (jak przy setup)."""
    on_pitch = [
        p
        for p in team.players
        if p.position is not None and p.state.up and not p.state.used
    ]
    if not on_pitch:
        return {}

    players = list(on_pitch)
    assignment: dict[Player, Square] = {}
    for role, square in _formation_slots(game, team, formation):
        if not players:
            break
        player = formation._get_player(players, role)
        players.remove(player)
        assignment[player] = square
    return assignment


def score_formation(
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
        else:
            avg_ball_dist = sum(sq.distance(ball, manhattan=True) for sq in assignment.values())
            score -= 0.15 * avg_ball_dist / len(assignment)

    return score


def pick_best_formation(
    game: Game,
    team: Team,
    *,
    offense: bool,
) -> tuple[Formation | None, dict[Player, Square], float]:
    candidates = offense_formations() if offense else defense_formations()
    best_formation = None
    best_assignment: dict[Player, Square] = {}
    best_score = float("-inf")

    for formation in candidates:
        assignment = assign_players_to_formation(game, team, formation)
        s = score_formation(game, team, assignment)
        if s > best_score:
            best_score = s
            best_formation = formation
            best_assignment = assignment

    return best_formation, best_assignment, best_score


def is_offense_drive(game: Game, team: Team) -> bool:
    carrier = game.get_ball_carrier()
    if carrier is not None:
        return carrier.team == team
    ball = game.get_ball_position()
    if ball is None:
        return True
    return game.is_team_side(ball, team)



def _clamp_sq(game: Game, x: int, y: int) -> Square | None:
    w, h = game.arena.width, game.arena.height
    xx = max(1, min(w - 2, x))
    yy = max(1, min(h - 2, y))
    sq = game.get_square(xx, yy)
    if sq is None or game.is_out_of_bounds(sq):
        return None
    return sq


def expand_assignment_nudges(
    game: Game,
    team: Team,
    assignment: dict[Player, Square],
    *,
    step: int = 1,
    max_movers: int = 2,
) -> list[dict[Player, Square]]:
    """Lokalne przesunięcia celów szablonu (±step, max_movers graczy) — bez gen od zera."""
    if not assignment or step < 1:
        return []

    ball = game.get_ball_position()

    def _prio(p: Player) -> float:
        sq = assignment[p]
        if ball is not None:
            return float(sq.distance(ball, manhattan=True))
        if p.position is not None:
            return float(p.position.distance(sq, manhattan=True))
        return 0.0

    movers = sorted(assignment.keys(), key=_prio)[: max(1, min(max_movers, len(assignment)))]
    offsets = [(step, 0), (-step, 0), (0, step), (0, -step)]
    out: list[dict[Player, Square]] = []

    for player in movers:
        base_sq = assignment[player]
        for dx, dy in offsets:
            reserved = {(sq.x, sq.y) for p, sq in assignment.items() if p is not player}
            cand = _clamp_sq(game, base_sq.x + dx, base_sq.y + dy)
            if cand is None or (cand.x, cand.y) in reserved:
                continue
            at = game.get_player_at(cand)
            if at is not None and at.team != team and at is not player:
                continue
            if at is not None and at.team == team and at is not player:
                if at not in assignment or assignment[at] == cand:
                    continue
            new_a = dict(assignment)
            new_a[player] = cand
            out.append(new_a)

    # dwa moverów naraz (prostopadłe offsety) — kilka wariantów
    if len(movers) >= 2:
        p0, p1 = movers[0], movers[1]
        for dx0, dy0 in offsets[:2]:
            for dx1, dy1 in offsets[2:]:
                reserved: set[tuple[int, int]] = set()
                new_a = dict(assignment)
                ok = True
                for player, dx, dy in ((p0, dx0, dy0), (p1, dx1, dy1)):
                    base_sq = assignment[player]
                    cand = _clamp_sq(game, base_sq.x + dx, base_sq.y + dy)
                    if cand is None or (cand.x, cand.y) in reserved:
                        ok = False
                        break
                    at = game.get_player_at(cand)
                    if at is not None and at.team != team:
                        ok = False
                        break
                    new_a[player] = cand
                    reserved.add((cand.x, cand.y))
                if ok:
                    # zajęte pola pozostałych
                    for p, sq in new_a.items():
                        if p in (p0, p1):
                            continue
                        if (sq.x, sq.y) in reserved:
                            ok = False
                            break
                        reserved.add((sq.x, sq.y))
                    if ok:
                        out.append(new_a)
    return out


def pick_best_formation_jepa(
    game: Game,
    team: Team,
    *,
    offense: bool,
    scorer,
    top_k: int = 3,
    delta_override: float = 0.012,
    pick_mode: str = "tie_break",
    blend_weight: float = 0.75,
    with_nudges: bool = False,
    nudge_step: int = 1,
    nudge_max_movers: int = 2,
) -> tuple[Formation | None, dict[Player, Square], float]:
    """Wybór formacji: tie_break (domyślny), blend (h + w·z_j), jepa_max (max JEPA w puli)."""
    candidates = offense_formations() if offense else defense_formations()
    rows: list[tuple[Formation | None, dict[Player, Square], float, float]] = []

    for formation in candidates:
        assignment = assign_players_to_formation(game, team, formation)
        h = score_formation(game, team, assignment)
        j = scorer.score_delta(game, team, assignment)
        rows.append((formation, assignment, h, j))
        if with_nudges and assignment:
            for nudged in expand_assignment_nudges(
                game,
                team,
                assignment,
                step=nudge_step,
                max_movers=nudge_max_movers,
            ):
                hn = score_formation(game, team, nudged)
                jn = scorer.score_delta(game, team, nudged)
                rows.append((formation, nudged, hn, jn))

    if not rows:
        return None, {}, float("-inf")

    hs = [r[2] for r in rows]
    js = [r[3] for r in rows]

    def _z(vals: list[float]) -> list[float]:
        if len(vals) < 2:
            return [0.0] * len(vals)
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / len(vals)
        s = var**0.5
        if s < 1e-9:
            return [0.0] * len(vals)
        return [(v - m) / s for v in vals]

    ranked = sorted(range(len(rows)), key=lambda i: rows[i][2], reverse=True)
    heuristic_idx = ranked[0]
    # przy nudges: szersza pula pod JEPA
    pool_k = min(top_k * 2 if with_nudges else top_k, len(rows))

    if pick_mode == "blend":
        hz, jz = _z(hs), _z(js)
        chosen = max(
            range(len(rows)),
            key=lambda i: hs[i] + blend_weight * jz[i],
        )
    elif pick_mode == "jepa_max":
        pool = ranked[:pool_k]
        jepa_idx = max(pool, key=lambda i: (rows[i][3], rows[i][2]))
        chosen = jepa_idx if js[jepa_idx] > js[heuristic_idx] + delta_override else heuristic_idx
    else:
        pool = ranked[:pool_k]
        jepa_idx = max(pool, key=lambda i: (rows[i][3], rows[i][2]))
        chosen = heuristic_idx
        if rows[jepa_idx][3] > rows[heuristic_idx][3] + delta_override:
            chosen = jepa_idx

    formation, assignment, h, _j = rows[chosen]
    return formation, assignment, h


def preview_formation_moves(
    game: Game,
    team: Team,
    assignment: dict[Player, Square],
    *,
    max_moves: int = 1,
    min_path_prob: float = 0.33,
) -> list[dict]:
    """Które ruchy faktycznie trafią do kolejki (jak queue_formation_moves, bez mutacji)."""
    import botbowl.core.pathfinding as pf

    out: list[dict] = []
    used_players: set = set()
    moved = 0

    while moved < max_moves:
        candidates: list[tuple[float, Player, object]] = []
        for player, target in assignment.items():
            if player in used_players:
                continue
            if player.state.used or not player.state.up or player.position is None:
                continue
            if game.num_tackle_zones_in(player) > 0:
                continue
            if player.position == target:
                continue
            path = pf.get_safest_path(game, player, target)
            if path is None or path.prob < min_path_prob:
                continue
            gain = player.position.distance(target, manhattan=True) - path.get_last_step().distance(
                target, manhattan=True
            )
            candidates.append((gain * path.prob, player, path))

        if not candidates:
            break

        candidates.sort(key=lambda x: x[0], reverse=True)
        score, player, path = candidates[0]
        role = getattr(player, "position_type", None) or getattr(player, "role", None)
        if role is not None and hasattr(role, "name"):
            role_s = str(role.name)
        else:
            role_s = str(role) if role is not None else "?"
        out.append(
            {
                "player_id": id(player),
                "role": role_s,
                "from_x": player.position.x,
                "from_y": player.position.y,
                "to_x": assignment[player].x,
                "to_y": assignment[player].y,
                "path_prob": float(path.prob),
                "pick_score": float(score),
            }
        )
        used_players.add(player)
        moved += 1

    return out


def queue_formation_moves(
    game: Game,
    team: Team,
    assignment: dict[Player, Square],
    actions: list,
    *,
    path_to_moves,
    max_moves: int = 1,
    min_path_prob: float = 0.33,
    block_carrier: bool = False,
    max_path_squares: int | None = None,
) -> bool:
    """Dodaje do `actions` ruch(y) pionków w stronę formacji.

    `block_carrier` i `max_path_squares` są wyłączone przy pinie.
    Limit kwadratów odrzuca też ścieżkę z GFI.
    """
    from botbowl import Action, ActionType
    import botbowl.core.pathfinding as pf

    carrier = game.get_ball_carrier() if block_carrier else None
    moved = 0
    used_players: set = set()

    while moved < max_moves:
        candidates: list[tuple[float, object, object]] = []
        for player, target in assignment.items():
            if player in used_players:
                continue
            if carrier is not None and player is carrier:
                continue
            if player.state.used or not player.state.up or player.position is None:
                continue
            if game.num_tackle_zones_in(player) > 0:
                continue
            if player.position == target:
                continue
            path = pf.get_safest_path(game, player, target)
            if path is None or path.prob < min_path_prob:
                continue
            squares = max(0, len(path.steps) - 1)
            if max_path_squares is not None and (
                squares > max_path_squares or squares > player.num_moves_left()
            ):
                continue
            gain = player.position.distance(target, manhattan=True) - path.get_last_step().distance(
                target, manhattan=True
            )
            candidates.append((gain * path.prob, player, path))

        if not candidates:
            break

        candidates.sort(key=lambda x: x[0], reverse=True)
        _, player, path = candidates[0]
        actions.append(Action(ActionType.START_MOVE, player=player))
        actions.extend(path_to_moves(game, player, path))
        used_players.add(player)
        moved += 1

    return moved > 0
