"""Metryki zachowania z uwag o grze z drefsante. Nie zmieniają decyzji."""
from __future__ import annotations

import botbowl.core.pathfinding as pf
from botbowl import ActionType


def chebyshev(a, b) -> int:
    return max(abs(a.x - b.x), abs(a.y - b.y))


def our_endzone_x(game, team) -> int:
    return int(game.get_opp_endzone_x(game.get_opp_team(team)))


def cheap_phase(game, team) -> str:
    carrier = game.get_ball_carrier()
    if carrier is None:
        return "loose"
    if carrier.team == team:
        if carrier.position is not None and game.num_tackle_zones_in(carrier) > 0:
            return "attack_pressed"
        return "attack"
    if not carrier.state.up:
        return "press"
    return "defense"


def unmarked_threats(game, team) -> int:
    """Rywale na naszej połowie albo w zasięgu dwóch tur od strefy, bez naszego gracza w promieniu 2."""
    our_ez = our_endzone_x(game, team)
    own = [p for p in team.players if p.position is not None and p.state.up]
    count = 0
    for opp in game.get_opp_team(team).players:
        if opp.position is None or not opp.state.up:
            continue
        on_half = game.is_team_side(opp.position, team)
        two_turn = abs(opp.position.x - our_ez) <= (opp.get_ma() + 2) * 2
        if not on_half and not two_turn:
            continue
        covered = any(chebyshev(p.position, opp.position) <= 2 for p in own)
        if not covered:
            count += 1
    return count


def safety_present(game, team) -> bool:
    """Czy ktoś stoi głębiej (bliżej naszej strefy) niż najgłębszy rywal."""
    our_ez = our_endzone_x(game, team)
    opps = [p for p in game.get_opp_team(team).players if p.position is not None and p.state.up]
    ours = [p for p in team.players if p.position is not None and p.state.up]
    if not opps or not ours:
        return True
    deepest_opp = min(abs(p.position.x - our_ez) for p in opps)
    deepest_us = min(abs(p.position.x - our_ez) for p in ours)
    return deepest_us < deepest_opp


def carrier_exposed(game, team) -> bool:
    """Nosiciel w strefie albo dwóch rywali stoi w promieniu dwóch pól."""
    carrier = game.get_ball_carrier()
    if (
        carrier is None
        or carrier.team != team
        or carrier.position is None
        or not carrier.state.up
    ):
        return False
    if game.num_tackle_zones_in(carrier) > 0:
        return True
    near = 0
    for opp in game.get_opp_team(team).players:
        if opp.position is None or not opp.state.up:
            continue
        if chebyshev(opp.position, carrier.position) <= 2:
            near += 1
    return near >= 2


def outlets(game, team) -> int:
    """Wolni koledzy przy nosicielu: podanie ręczne albo krótkie podanie do przodu."""
    carrier = game.get_ball_carrier()
    if carrier is None or carrier.team != team or carrier.position is None:
        return 0
    end_x = game.get_opp_endzone_x(team)
    here = abs(carrier.position.x - end_x)
    count = 0
    for player in team.players:
        if player is carrier or player.position is None or not player.state.up:
            continue
        if game.num_tackle_zones_in(player) > 0:
            continue
        dist = chebyshev(player.position, carrier.position)
        progress = here - abs(player.position.x - end_x)
        if dist == 1 or (2 <= dist <= 6 and progress >= 0):
            count += 1
    return count


def _actor_id(actions) -> int | None:
    if not actions:
        return None
    player = actions[0].player
    return None if player is None else id(player)


def _dest(actions):
    for action in reversed(actions):
        if action.position is not None:
            return action.position
    return None


def plan_is_risky(game, actions) -> bool:
    """Blok, blitz, podanie albo bieg o szansie poniżej 1."""
    if not actions:
        return False
    head = actions[0]
    if head.action_type in (
        ActionType.START_BLOCK,
        ActionType.START_BLITZ,
        ActionType.START_PASS,
        ActionType.START_HANDOFF,
        ActionType.START_FOUL,
    ):
        return True
    if head.action_type != ActionType.START_MOVE or head.player is None:
        return False
    dest = _dest(actions)
    if dest is None:
        return False
    try:
        path = pf.get_safest_path(game, head.player, dest)
    except Exception:
        return True
    if path is None:
        return True
    return float(path.prob) < 1.0


def _pickup_prob(game, actions) -> float | None:
    """Szansa podniesienia, gdy plan wchodzi na pole luźnej piłki."""
    if not actions or actions[0].action_type != ActionType.START_MOVE or actions[0].player is None:
        return None
    if game.get_ball_carrier() is not None:
        return None
    ball = game.get_ball_position()
    dest = _dest(actions)
    if ball is None or dest is None or dest.x != ball.x or dest.y != ball.y:
        return None
    try:
        path = pf.get_safest_path(game, actions[0].player, dest)
    except Exception:
        return 0.0
    if path is None:
        return 0.0
    return float(path.prob)


def safe_step_exists(game, team, exclude_id: int | None) -> bool:
    """Wolny kolega ma pewny krok bliżej piłki, którego ten plan nie bierze."""
    ball = game.get_ball_position()
    if ball is None:
        return False
    for player in team.players:
        if id(player) == exclude_id or player.position is None or not player.state.up or player.state.used:
            continue
        if game.num_tackle_zones_in(player) > 0:
            continue
        here = chebyshev(player.position, ball)
        for square in game.get_adjacent_squares(player.position, occupied=False):
            if game.is_out_of_bounds(square):
                continue
            if game.num_tackle_zones_at(player, square) > 0:
                continue
            if chebyshev(square, ball) < here:
                return True
    return False


def opponent_reaches_ball(game, team) -> bool:
    ball = game.get_ball_position()
    if ball is None:
        return False
    for opp in game.get_opp_team(team).players:
        if opp.position is None or not opp.state.up:
            continue
        if chebyshev(opp.position, ball) <= opp.get_ma():
            return True
    return False


def snapshot(game, team) -> dict:
    phase = cheap_phase(game, team)
    return {
        "half": int(game.state.half),
        "turn": int(team.state.turn),
        "phase": phase,
        "unmarked_threats": unmarked_threats(game, team),
        "safety_present": int(safety_present(game, team)),
        "carrier_exposed": int(carrier_exposed(game, team)),
        "outlets": outlets(game, team),
        "us": int(team.state.score),
        "them": int(game.get_opp_team(team).state.score),
    }


class BehaviorLog:
    """Jedna linia na plan. Poprzedni plan domyka się przy następnym."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self._pending: dict | None = None
        self._ball_ours = False
        self._us = 0

    def note_plan(self, game, team, actions) -> None:
        self._close(game, team)
        row = snapshot(game, team)
        risky = plan_is_risky(game, actions)
        safe_left = safe_step_exists(game, team, _actor_id(actions))
        pickup = _pickup_prob(game, actions)
        carrier = game.get_ball_carrier()
        row["head"] = actions[0].action_type.name if actions else ""
        row["risky"] = int(risky)
        row["safe_left"] = int(safe_left)
        row["risky_before_safe"] = int(risky and safe_left)
        row["pickup_p"] = None if pickup is None else round(pickup, 3)
        row["pickup_low"] = int(pickup is not None and pickup < 0.7)
        row["opp_reaches"] = int(opponent_reaches_ball(game, team))
        row["turnover"] = 0
        row["loose_pickup_fail"] = 0
        self.rows.append(row)
        self._pending = row
        self._ball_ours = carrier is not None and carrier.team == team
        self._us = int(team.state.score)

    def _close(self, game, team) -> None:
        row = self._pending
        if row is None:
            return
        self._pending = None
        carrier = game.get_ball_carrier()
        have = carrier is not None and carrier.team == team
        scored = int(team.state.score) > self._us
        if row["risky"] and self._ball_ours and not have and not scored:
            row["turnover"] = 1
        if row["pickup_low"] and not have and not row["opp_reaches"] and not scored:
            row["loose_pickup_fail"] = 1

    def finish(self) -> None:
        self._pending = None

    def summary(self) -> dict:
        rows = self.rows
        n = len(rows)
        if n == 0:
            return {"plans": 0}

        def mean(key: str, subset=None) -> float:
            chosen = rows if subset is None else [r for r in rows if subset(r)]
            if not chosen:
                return 0.0
            return round(sum(int(r[key]) for r in chosen) / len(chosen), 3)

        cover_phases = {"defense", "loose", "press"}
        return {
            "plans": n,
            "unmarked_threats_mean": mean("unmarked_threats"),
            "safety_present_rate": mean(
                "safety_present", lambda r: r["phase"] in cover_phases
            ),
            "safety_plans": sum(1 for r in rows if r["phase"] in cover_phases),
            "risky_before_safe_rate": mean("risky_before_safe"),
            "risky_before_safe_n": sum(r["risky_before_safe"] for r in rows),
            "turnover_after_risky_n": sum(1 for r in rows if r["risky"] and r["turnover"]),
            "carrier_exposed_rate": mean(
                "carrier_exposed", lambda r: r["phase"] in ("attack", "attack_pressed")
            ),
            "outlets_mean": mean("outlets", lambda r: r["phase"] in ("attack", "attack_pressed")),
            "loose_pickup_fail_n": sum(r["loose_pickup_fail"] for r in rows),
            "pickup_low_n": sum(r["pickup_low"] for r in rows),
        }
