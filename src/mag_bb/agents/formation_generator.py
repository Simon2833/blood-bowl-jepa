"""Generowanie kandydatów formacji (bez szablonów MimicBot) → assignment Player→Square."""
from __future__ import annotations

from typing import TYPE_CHECKING

from botbowl.core.model import Player, Square

from mag_bb.agents.formation_filters import FilterStats, filter_and_rank
from mag_bb.agents.formations import is_offense_drive

if TYPE_CHECKING:
    from botbowl.core.game import Game
    from botbowl.core.model import Team

# Max Manhattan from current position when proposing a target (keeps path rate high)
_MAX_STEP = 4


def _movable_players(game: Game, team: Team) -> list[Player]:
    return [
        p
        for p in team.players
        if p.position is not None and p.state.up and not p.state.used
    ]


def _clamp_square(game: Game, x: int, y: int) -> Square | None:
    w, h = game.arena.width, game.arena.height
    xx = max(1, min(w - 2, x))
    yy = max(1, min(h - 2, y))
    sq = game.get_square(xx, yy)
    if sq is None or game.is_out_of_bounds(sq):
        return None
    return sq


def _free_square(
    game: Game,
    team: Team,
    x: int,
    y: int,
    *,
    reserved: set[tuple[int, int]],
) -> Square | None:
    """Najbliższe wolne pole (bez przeciwnika, nie w reserved), spiralnie od (x,y)."""
    for radius in range(0, 4):
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if radius > 0 and abs(dx) != radius and abs(dy) != radius:
                    continue
                sq = _clamp_square(game, x + dx, y + dy)
                if sq is None:
                    continue
                key = (sq.x, sq.y)
                if key in reserved:
                    continue
                at = game.get_player_at(sq)
                if at is not None and at.team != team:
                    continue
                return sq
    return None


def _anchor(game: Game, team: Team, offense: bool) -> tuple[int, int]:
    ball = game.get_ball_position()
    if ball is not None:
        return ball.x, ball.y
    mid_x = game.arena.width // 2
    mid_y = game.arena.height // 2
    if offense:
        ez = game.get_opp_endzone_x(team)
        mid_x = (mid_x + ez) // 2
    return mid_x, mid_y


def _toward_vec(game: Game, team: Team, offense: bool) -> tuple[int, int]:
    ax, ay = _anchor(game, team, offense)
    if offense:
        ez = game.get_opp_endzone_x(team)
        dx = 1 if ez > ax else -1
        return dx, 0
    # defense: toward ball / anchor from midfield
    return 0, 0


def _nudge_toward(
    game: Game,
    pos: Square,
    tx: int,
    ty: int,
    steps: int,
) -> tuple[int, int]:
    x, y = pos.x, pos.y
    for _ in range(steps):
        if x == tx and y == ty:
            break
        if abs(tx - x) >= abs(ty - y):
            x += 1 if tx > x else (-1 if tx < x else 0)
        else:
            y += 1 if ty > y else (-1 if ty < y else 0)
    return x, y


def _local_nudge_assignments(
    game: Game,
    team: Team,
    players: list[Player],
    *,
    offense: bool,
) -> list[dict[Player, Square]]:
    """Kandydaci: małe przesunięcia od bieżących pozycji (wysoka osiągalność)."""
    ax, ay = _anchor(game, team, offense)
    tdx, _ = _toward_vec(game, team, offense)
    out: list[dict[Player, Square]] = []

    # patterns: (step_toward_anchor, lateral_sign_pattern, label)
    step_opts = (0, 1, 2, 3)
    for steps in step_opts:
        for lateral in (0, -1, 1, -2, 2):
            reserved: set[tuple[int, int]] = set()
            assignment: dict[Player, Square] = {}
            for i, player in enumerate(players):
                assert player.position is not None
                tx, ty = _nudge_toward(game, player.position, ax, ay, steps)
                if offense and tdx != 0:
                    tx += tdx * min(steps, 2)
                ty += lateral if (i % 2 == 0) else -lateral
                # clamp distance from current
                cx, cy = player.position.x, player.position.y
                if abs(tx - cx) + abs(ty - cy) > _MAX_STEP:
                    # pull back toward current
                    dist = abs(tx - cx) + abs(ty - cy)
                    scale = _MAX_STEP / max(dist, 1)
                    tx = cx + int(round((tx - cx) * scale))
                    ty = cy + int(round((ty - cy) * scale))
                sq = _free_square(game, team, tx, ty, reserved=reserved)
                if sq is None:
                    sq = player.position
                reserved.add((sq.x, sq.y))
                assignment[player] = sq
            out.append(assignment)

    # screen / contain: half squad forward, half stay
    mid = max(1, len(players) // 2)
    for steps in (1, 2):
        reserved = set()
        assignment = {}
        for i, player in enumerate(sorted(players, key=lambda p: p.position.x)):
            assert player.position is not None
            if i < mid:
                tx, ty = _nudge_toward(game, player.position, ax, ay, steps)
                if offense and tdx:
                    tx += tdx
            else:
                tx, ty = player.position.x, player.position.y
            sq = _free_square(game, team, tx, ty, reserved=reserved) or player.position
            reserved.add((sq.x, sq.y))
            assignment[player] = sq
        out.append(assignment)

    return out


def _compact_line_assignments(
    game: Game,
    team: Team,
    players: list[Player],
    *,
    offense: bool,
) -> list[dict[Player, Square]]:
    """Krótka linia / klin blisko kotwicy, sloty snappoint do wolnych pól."""
    ax, ay = _anchor(game, team, offense)
    ez = game.get_opp_endzone_x(team)
    toward = 1 if ez > ax else -1
    out: list[dict[Player, Square]] = []
    n = len(players)

    for depth in (-1, 0, 1):
        for width in (1, 2):
            for bias in (-2, 0, 2):
                for mode in ("line", "wedge"):
                    raw: list[tuple[int, int]] = []
                    base_x = ax + toward * depth
                    base_y = ay + bias
                    if mode == "line":
                        start_y = base_y - (n // 2) * width
                        for i in range(n):
                            raw.append((base_x, start_y + i * width))
                    else:
                        mid = n // 2
                        for i in range(n):
                            dy = (i - mid) * width
                            dx = toward * min(abs(i - mid), 2)
                            raw.append((base_x + dx, base_y + dy))
                    # assign nearest player to each free slot, with max step
                    reserved: set[tuple[int, int]] = set()
                    slots: list[Square] = []
                    for x, y in raw:
                        sq = _free_square(game, team, x, y, reserved=reserved)
                        if sq is not None:
                            reserved.add((sq.x, sq.y))
                            slots.append(sq)
                    if not slots:
                        continue
                    remaining = list(players)
                    assignment: dict[Player, Square] = {}
                    for sq in slots:
                        if not remaining:
                            break
                        remaining.sort(
                            key=lambda p: p.position.distance(sq, manhattan=True)
                        )
                        player = remaining[0]
                        dist = player.position.distance(sq, manhattan=True)
                        if dist > _MAX_STEP:
                            # skip distant slot — keep player later as noop
                            continue
                        remaining.pop(0)
                        assignment[player] = sq
                    for player in remaining:
                        if player.position is not None:
                            assignment[player] = player.position
                    if assignment:
                        out.append(assignment)
    return out


def _limit_manhattan(
    pos: Square, tx: int, ty: int, *, max_step: int = _MAX_STEP
) -> tuple[int, int]:
    cx, cy = pos.x, pos.y
    dist = abs(tx - cx) + abs(ty - cy)
    if dist <= max_step:
        return tx, ty
    scale = max_step / max(dist, 1)
    return cx + int(round((tx - cx) * scale)), cy + int(round((ty - cy) * scale))


def _base_assignment(players: list[Player]) -> dict[Player, Square]:
    return {p: p.position for p in players if p.position is not None}


def _place_movers(
    game: Game,
    team: Team,
    players: list[Player],
    movers: list[Player],
    targets: list[tuple[int, int]],
) -> dict[Player, Square] | None:
    """Przypisz movers→cele (najbliższy), reszta noop. Cele clamp + max step."""
    if not movers or not targets:
        return None
    assignment = _base_assignment(players)
    reserved: set[tuple[int, int]] = {(sq.x, sq.y) for sq in assignment.values()}
    # zwolnij pola moverów — mogą je opuścić
    for m in movers:
        if m.position is not None:
            reserved.discard((m.position.x, m.position.y))

    remaining = list(movers)
    for tx, ty in targets:
        if not remaining:
            break
        remaining.sort(
            key=lambda p: abs(p.position.x - tx) + abs(p.position.y - ty)  # type: ignore[union-attr]
        )
        player = remaining[0]
        assert player.position is not None
        lx, ly = _limit_manhattan(player.position, tx, ty)
        sq = _free_square(game, team, lx, ly, reserved=reserved)
        if sq is None:
            continue
        remaining.pop(0)
        assignment[player] = sq
        reserved.add((sq.x, sq.y))
    return assignment


def _bb_principle_assignments(
    game: Game,
    team: Team,
    players: list[Player],
    *,
    offense: bool,
) -> list[dict[Player, Square]]:
    """Kandydaci z principii Blood Bowl: cage, screen, mark, lane, contain."""
    ball = game.get_ball_position()
    if ball is None:
        return []

    carrier = game.get_ball_carrier()
    opp = game.get_opp_team(team)
    opp_players = [
        p
        for p in opp.players
        if p.position is not None and p.state.up
    ]
    out: list[dict[Player, Square]] = []

    own_bc = carrier is not None and carrier.team == team and carrier.position is not None
    focus = carrier.position if own_bc else ball
    fx, fy = focus.x, focus.y
    ez = game.get_opp_endzone_x(team)
    toward = 1 if ez > fx else -1
    own_ez = game.get_opp_endzone_x(opp)  # nasze EZ = przeciwne do ich celu

    support = [
        p
        for p in players
        if p is not carrier and p.position is not None
    ]
    support.sort(key=lambda p: p.position.distance(focus, manhattan=True))

    # --- 1. Cage wokół własnego BC (klasyczny 4+ narożniki) ---
    if own_bc and support:
        cage_sets = [
            [(1, 0), (-1, 0), (0, 1), (0, -1)],
            [(1, 1), (1, -1), (-1, 1), (-1, -1)],
            [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)],
            [(toward, 0), (-toward, 0), (0, 1), (0, -1), (toward, 1), (toward, -1)],
            [(2, 0), (-1, 0), (0, 1), (0, -1)],  # drzwi / głęboki bok
        ]
        for offsets in cage_sets:
            targets = [(fx + dx, fy + dy) for dx, dy in offsets]
            for k in (2, 3, 4, min(len(offsets), len(support))):
                a = _place_movers(game, team, players, support[:k], targets[:k])
                if a:
                    out.append(a)

    # --- 2. Screen: ściana między piłką a zagrożeniem / między piłką a własnym EZ ---
    if support:
        if opp_players:
            threats = sorted(
                opp_players, key=lambda p: p.position.distance(focus, manhattan=True)
            )[:3]
            mx = sum(p.position.x for p in threats) / len(threats)
            my = sum(p.position.y for p in threats) / len(threats)
            # kierunek od focus do threat
            tdx = 1 if mx > fx else (-1 if mx < fx else 0)
            tdy = 1 if my > fy else (-1 if my < fy else 0)
            # ściana 1 krok w stronę threat, rozciągnięta prostopadle
            wx, wy = fx + tdx, fy + tdy
            if tdx != 0:  # pionowa ściana → offset w Y
                wall = [(wx, wy + o) for o in (-2, -1, 0, 1, 2)]
            elif tdy != 0:
                wall = [(wx + o, wy) for o in (-2, -1, 0, 1, 2)]
            else:
                wall = [(wx, wy + o) for o in (-2, -1, 0, 1, 2)]
            for k in (2, 3, 4):
                a = _place_movers(game, team, players, support[:k], wall[:k])
                if a:
                    out.append(a)

        # screen od własnego EZ (ochrona tyłu na offense / linia przed EZ na defense)
        back = -toward if offense else (1 if own_ez > fx else -1)
        for depth in (1, 2):
            bx = fx + back * depth
            wall = [(bx, fy + o) for o in (-2, -1, 0, 1, 2)]
            for k in (2, 3, 4):
                a = _place_movers(game, team, players, support[:k], wall[:k])
                if a:
                    out.append(a)

    # --- 3. Mark / pressure: stań adjacent do najbliższych przeciwników przy piłce ---
    if opp_players and support:
        near_opp = sorted(
            opp_players, key=lambda p: p.position.distance(focus, manhattan=True)
        )[:3]
        adj_offsets = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]
        targets: list[tuple[int, int]] = []
        for op in near_opp:
            assert op.position is not None
            # preferuj pole między op a piłką
            best = None
            best_d = 10**9
            for dx, dy in adj_offsets:
                tx, ty = op.position.x + dx, op.position.y + dy
                d = abs(tx - fx) + abs(ty - fy)
                if d < best_d:
                    best_d = d
                    best = (tx, ty)
            if best is not None:
                targets.append(best)
        for k in (1, 2, 3):
            a = _place_movers(game, team, players, support[:k], targets[:k])
            if a:
                out.append(a)

    # --- 4. Lane: kolumna / flanki w stronę EZ (offense) ---
    if offense and support:
        for lateral in (0, 1, -1, 2, -2):
            targets = [
                (fx + toward * s, fy + lateral) for s in (1, 2, 3)
            ] + [
                (fx + toward, fy + lateral + 1),
                (fx + toward, fy + lateral - 1),
            ]
            for k in (2, 3):
                a = _place_movers(game, team, players, support[:k], targets[:k])
                if a:
                    out.append(a)

    # --- 5. Contain (defense): łuk między piłką a własnym EZ ---
    if not offense and support:
        mid_x = (fx + own_ez) // 2
        for spread in (1, 2):
            targets = [
                (mid_x, fy),
                (mid_x, fy - spread),
                (mid_x, fy + spread),
                (mid_x + (1 if own_ez > fx else -1), fy),
                (fx + (1 if own_ez > fx else -1), fy),
            ]
            for k in (2, 3, 4):
                a = _place_movers(game, team, players, support[:k], targets[:k])
                if a:
                    out.append(a)

    return out


def _partial_mover_assignments(
    game: Game,
    team: Team,
    players: list[Player],
    *,
    offense: bool,
) -> list[dict[Player, Square]]:
    """Przesuń tylko k∈{2,3,4} graczy (reszta noop) — realistyczne w jednej turze."""
    ax, ay = _anchor(game, team, offense)
    tdx, _ = _toward_vec(game, team, offense)
    ball = game.get_ball_position()
    out: list[dict[Player, Square]] = []

    def _priority(p: Player) -> float:
        assert p.position is not None
        if ball is not None:
            return float(p.position.distance(ball, manhattan=True))
        return float(abs(p.position.x - ax) + abs(p.position.y - ay))

    ordered = sorted(players, key=_priority)

    for k in (2, 3, 4):
        movers = ordered[: min(k, len(ordered))]
        for steps in (1, 2, 3):
            for lateral in (0, -1, 1):
                reserved: set[tuple[int, int]] = set()
                assignment = _base_assignment(players)
                for i, player in enumerate(movers):
                    assert player.position is not None
                    tx, ty = _nudge_toward(game, player.position, ax, ay, steps)
                    if offense and tdx:
                        tx += tdx * min(steps, 2)
                    ty += lateral if (i % 2 == 0) else -lateral
                    tx, ty = _limit_manhattan(player.position, tx, ty)
                    old = assignment.get(player)
                    if old is not None:
                        reserved.discard((old.x, old.y))
                    sq = _free_square(game, team, tx, ty, reserved=reserved)
                    if sq is None:
                        sq = player.position
                    reserved.add((sq.x, sq.y))
                    assignment[player] = sq
                out.append(assignment)

    return out


def generate_assignments(
    game: Game,
    team: Team,
    *,
    offense: bool | None = None,
) -> list[dict[Player, Square]]:
    if offense is None:
        offense = is_offense_drive(game, team)
    players = _movable_players(game, team)
    if not players:
        return []

    raw_lists = (
        _bb_principle_assignments(game, team, players, offense=offense)
        + _partial_mover_assignments(game, team, players, offense=offense)
        + _local_nudge_assignments(game, team, players, offense=offense)
        + _compact_line_assignments(game, team, players, offense=offense)
    )
    out: list[dict[Player, Square]] = []
    seen: set[tuple[tuple[int, int, int], ...]] = set()
    for assignment in raw_lists:
        if not assignment:
            continue
        key = tuple(sorted((id(p), sq.x, sq.y) for p, sq in assignment.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append(assignment)

    noop = {p: p.position for p in players if p.position is not None}
    if noop:
        key = tuple(sorted((id(p), sq.x, sq.y) for p, sq in noop.items()))
        if key not in seen:
            out.append(noop)
    return out


def pick_best_generated(
    game: Game,
    team: Team,
    *,
    offense: bool | None = None,
    min_path_prob: float = 0.25,
    max_avg_dist: float = 8.0,
    top_k: int = 8,
) -> tuple[dict[Player, Square], float, FilterStats]:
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
    if not ranked:
        return {}, float("-inf"), stats
    assignment, h = ranked[0]
    return assignment, h, stats


def pick_best_generated_jepa(
    game: Game,
    team: Team,
    *,
    scorer,
    offense: bool | None = None,
    min_path_prob: float = 0.25,
    max_avg_dist: float = 8.0,
    top_k: int = 8,
    delta_override: float = 0.0,
    pick_mode: str = "jepa_only",
) -> tuple[dict[Player, Square], float, FilterStats]:
    """Wybór ML: jepa_only (domyślnie) = max score_delta w top-K po filtrze."""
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
    if not ranked:
        return {}, float("-inf"), stats

    rows: list[tuple[dict[Player, Square], float, float]] = []
    for assignment, h in ranked:
        j = scorer.score_delta(game, team, assignment)
        rows.append((assignment, h, j))

    heuristic_idx = 0
    jepa_idx = max(range(len(rows)), key=lambda i: (rows[i][2], rows[i][1]))

    if pick_mode == "jepa_only":
        chosen = jepa_idx
    elif pick_mode == "jepa_max":
        chosen = (
            jepa_idx
            if rows[jepa_idx][2] > rows[heuristic_idx][2] + delta_override
            else heuristic_idx
        )
    else:
        chosen = heuristic_idx
        if rows[jepa_idx][2] > rows[heuristic_idx][2] + delta_override:
            chosen = jepa_idx

    if chosen != heuristic_idx:
        stats.jepa_overrides += 1

    assignment, h, _j = rows[chosen]
    return assignment, h, stats
