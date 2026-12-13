"""Faza tury i role: safety, krycie zagrożeń, klatka, outlety, pressing.

Przydział liczy się raz na turę. Ruch roli wchodzi tylko ścieżką o szansie 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import botbowl.core.pathfinding as pf
from botbowl.core.model import Player, Square

UNREACHABLE = 10**6


def chebyshev(a, b) -> int:
    return max(abs(int(a.x) - int(b.x)), abs(int(a.y) - int(b.y)))


def our_endzone_x(game, team) -> int:
    return int(game.get_opp_endzone_x(game.get_opp_team(team)))


def on_pitch(game, x: int, y: int) -> Square | None:
    width, height = game.arena.width, game.arena.height
    xx = max(1, min(width - 2, int(x)))
    yy = max(1, min(height - 2, int(y)))
    square = game.get_square(xx, yy)
    if square is None or game.is_out_of_bounds(square):
        return None
    return square


def _standing(team) -> list[Player]:
    return [
        p
        for p in team.players
        if p.position is not None and p.state.up and not p.state.used
    ]


def min_steps(game, team, square) -> int | None:
    """Najkrótsze dojście stojącego gracza. Ścieżka, a gdy jej nie ma — odległość pól."""
    best = None
    for player in _standing(team):
        dist = chebyshev(player.position, square)
        if dist > player.get_ma() + 2:
            continue
        steps = dist
        try:
            path = pf.get_safest_path(game, player, square)
        except Exception:
            path = None
        if path is not None and path.steps is not None:
            steps = max(0, len(path.steps) - 1)
        if best is None or steps < best:
            best = steps
    return best


def classify_phase(game, team, last_holder: str | None) -> str:
    """attack, attack_pressed, defense, loose_ours, loose_theirs, press."""
    carrier = game.get_ball_carrier()
    ball = game.get_ball_position()
    if carrier is not None and carrier.position is not None:
        if carrier.team == team:
            if game.num_tackle_zones_in(carrier) > 0:
                return "attack_pressed"
            return "attack"
        if not carrier.state.up:
            return "press"
        return "defense"
    if last_holder == "them":
        return "press"
    if ball is None:
        return "defense"
    for opp in game.get_opp_team(team).players:
        if opp.position is not None and not opp.state.up and chebyshev(opp.position, ball) <= 2:
            return "press"
    ours = min_steps(game, team, ball)
    theirs = min_steps(game, game.get_opp_team(team), ball)
    if theirs is None or (ours is not None and ours <= theirs):
        return "loose_ours"
    return "loose_theirs"


def opponent_reaches(game, team, square) -> bool:
    for opp in game.get_opp_team(team).players:
        if opp.position is None or not opp.state.up:
            continue
        if chebyshev(opp.position, square) <= opp.get_ma():
            return True
    return False


def carrier_square_ok(game, team, carrier, square) -> bool:
    """Pole odrzucone, gdy w następnej turze sięga je dwóch rywali albo jeden na dwóch kościach."""
    if square is None or carrier is None:
        return False
    end_x = game.get_opp_endzone_x(team)
    if square.x == end_x:
        return True
    try:
        if game.num_tackle_zones_at(carrier, square) > 0:
            return False
    except Exception:
        return False
    reachers = 0
    two_dice = False
    for opp in game.get_opp_team(team).players:
        if opp.position is None or not opp.state.up:
            continue
        dist = chebyshev(opp.position, square)
        if dist - 1 > opp.get_ma():
            continue
        reachers += 1
        if dist <= 1:
            try:
                if game.num_block_dice(opp, carrier) >= 2:
                    two_dice = True
            except Exception:
                if opp.get_st() > carrier.get_st():
                    two_dice = True
        elif opp.get_st() > carrier.get_st():
            two_dice = True
    if reachers >= 2 or two_dice:
        return False
    return True


def _certain_path(game, player, square):
    try:
        path = pf.get_safest_path(game, player, square)
    except Exception:
        return None
    if path is None or path.steps is None or len(path.steps) < 2 or float(path.prob) < 1.0:
        return None
    dest = path.get_last_step()
    if dest is None or game.get_player_at(dest) not in (None, player):
        return None
    if game.num_tackle_zones_at(player, dest) > 0:
        return None
    return path


def certain_toward(game, player, target):
    """Ścieżka o szansie 1 bliżej celu. Całość, a gdy jej nie ma — jeden pewny krok."""
    if player is None or player.position is None or target is None:
        return None
    if player.position.x == target.x and player.position.y == target.y:
        return None
    direct = _certain_path(game, player, target)
    if direct is not None:
        return direct
    here = chebyshev(player.position, target)
    best = None
    best_left = here
    for square in game.get_adjacent_squares(player.position, occupied=False):
        if game.is_out_of_bounds(square):
            continue
        left = chebyshev(square, target)
        if left >= best_left:
            continue
        path = _certain_path(game, player, square)
        if path is None:
            continue
        best_left = left
        best = path
    return best


def carrier_safe_path(game, team, carrier):
    """Pewny krok do przodu na pole, którego w następnej turze nie otacza dwóch rywali."""
    if (
        carrier is None
        or carrier.position is None
        or not carrier.state.up
        or carrier.state.used
        or game.num_tackle_zones_in(carrier) > 0
    ):
        return None
    end_x = game.get_opp_endzone_x(team)
    here = abs(carrier.position.x - end_x)
    best = None
    best_gain = 0
    for square in game.get_adjacent_squares(carrier.position, occupied=False):
        if game.is_out_of_bounds(square):
            continue
        gain = here - abs(square.x - end_x)
        if gain <= best_gain:
            continue
        if not carrier_square_ok(game, team, carrier, square):
            continue
        path = _certain_path(game, carrier, square)
        if path is None:
            continue
        best_gain = gain
        best = path
    return best


def _threats(game, team) -> list[Player]:
    our_ez = our_endzone_x(game, team)
    found = []
    own = [p for p in team.players if p.position is not None and p.state.up]
    for opp in game.get_opp_team(team).players:
        if opp.position is None or not opp.state.up:
            continue
        on_half = game.is_team_side(opp.position, team)
        two_turn = abs(opp.position.x - our_ez) <= (opp.get_ma() + 2) * 2
        if not on_half and not two_turn:
            continue
        if any(chebyshev(p.position, opp.position) <= 1 for p in own):
            continue
        found.append(opp)
    found.sort(key=lambda p: abs(p.position.x - our_ez))
    return found[:4]


def _in_opp_zone(game, team, square: Square) -> bool:
    for opp in game.get_opp_team(team).players:
        if opp.position is None or not opp.state.up or not opp.has_tackle_zone():
            continue
        if chebyshev(opp.position, square) <= 1:
            return True
    return False


def _cover_squares(game, team, threat: Player) -> list[Square]:
    """Pole dwa kroki przed rywalem, bliżej naszej strefy, poza jego strefą tacklową."""
    our_ez = our_endzone_x(game, team)
    need = abs(threat.position.x - our_ez)
    squares = []
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if max(abs(dx), abs(dy)) != 2:
                continue
            square = on_pitch(game, threat.position.x + dx, threat.position.y + dy)
            if square is None or game.get_player_at(square) is not None:
                continue
            if abs(square.x - our_ez) >= need:
                continue
            if _in_opp_zone(game, team, square):
                continue
            squares.append(square)
    squares.sort(key=lambda sq: (abs(sq.x - our_ez), abs(sq.y - threat.position.y)))
    return squares[:4]


def _path_cost(game, player: Player, squares: list[Square]) -> tuple[int, Square | None]:
    best_steps = UNREACHABLE
    best_sq = None
    for square in squares:
        if player.position.x == square.x and player.position.y == square.y:
            return 0, square
        try:
            path = pf.get_safest_path(game, player, square)
        except Exception:
            continue
        if path is None or float(path.prob) < 1.0 or path.steps is None:
            continue
        steps = max(0, len(path.steps) - 1)
        if steps < best_steps:
            best_steps = steps
            best_sq = square
    if best_sq is not None:
        return best_steps, best_sq
    if not squares or player.position is None:
        return UNREACHABLE, None
    square = min(squares, key=lambda sq: chebyshev(player.position, sq))
    return 20 + chebyshev(player.position, square), square


def hungarian(cost: list[list[int]]) -> list[tuple[int, int]]:
    """Minimalny koszt. Wiersze do kolumn. Koszt UNREACHABLE pomija parę."""
    if not cost or not cost[0]:
        return []
    n = len(cost)
    m = len(cost[0])
    if n > m:
        flipped = hungarian([list(col) for col in zip(*cost)])
        return [(col, row) for row, col in flipped]
    inf = 10**9
    a = [[inf] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a[i][j] = int(cost[i - 1][j - 1])
    u = [0] * (n + 1)
    v = [0] * (m + 1)
    parent = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        parent[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = parent[j0]
            delta = inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = a[i0][j] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            if delta >= inf // 2:
                break
            for j in range(m + 1):
                if used[j]:
                    u[parent[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if parent[j0] == 0:
                break
        while True:
            j1 = way[j0]
            parent[j0] = parent[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = []
    for j in range(1, m + 1):
        i = parent[j]
        if i == 0 or a[i][j] >= UNREACHABLE:
            continue
        pairs.append((i - 1, j - 1))
    return pairs


def _safety_pair(game, team, reserved: set[Player]) -> tuple[Player, Square] | None:
    our_ez = our_endzone_x(game, team)
    opps = [p for p in game.get_opp_team(team).players if p.position is not None and p.state.up]
    if not opps:
        return None
    threat = min(opps, key=lambda p: abs(p.position.x - our_ez))
    need = abs(threat.position.x - our_ez)
    step = 1 if our_ez > threat.position.x else -1
    ideal = None
    for extra in (2, 3, 4, 5, 1):
        for dy in (0, 1, -1, 2, -2):
            square = on_pitch(game, threat.position.x + step * extra, threat.position.y + dy)
            if square is None or abs(square.x - our_ez) >= need:
                continue
            occ = game.get_player_at(square)
            if occ is not None and not (occ.state.up and occ.team == team):
                continue
            if _in_opp_zone(game, team, square):
                continue
            ideal = square
            break
        if ideal is not None:
            break
    pool = [p for p in _standing(team) if game.num_tackle_zones_in(p) == 0 and p not in reserved]
    best = None
    best_key = None
    for player in pool:
        deeper = abs(player.position.x - our_ez) < need
        dist = chebyshev(player.position, ideal) if ideal is not None else 0
        key = (1 if deeper else 0, player.get_ma(), -dist)
        if best_key is None or key > best_key:
            best_key = key
            best = player
    if best is None:
        return None
    if abs(best.position.x - our_ez) < need:
        return best, best.position
    if ideal is None:
        return best, best.position
    return best, ideal


def _cage_squares(game, carrier: Player) -> list[Square]:
    end_x = game.get_opp_endzone_x(carrier.team)
    here = abs(carrier.position.x - end_x)
    found = []
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)):
        square = on_pitch(game, carrier.position.x + dx, carrier.position.y + dy)
        if square is None:
            continue
        occ = game.get_player_at(square)
        if occ is not None and occ.team != carrier.team:
            continue
        if abs(square.x - end_x) < here:
            continue
        found.append(square)
    clean = [sq for sq in found if not _in_opp_zone(game, carrier.team, sq)]
    return clean or found


def _outlet_squares(game, team, carrier: Player) -> list[Square]:
    end_x = game.get_opp_endzone_x(team)
    direction = 1 if end_x > carrier.position.x else -1
    wings = (2, game.arena.height - 3)
    found = []
    for y in wings:
        for ahead in (3, 4, 2):
            square = on_pitch(game, carrier.position.x + direction * ahead, y)
            if square is None or game.get_player_at(square) is not None:
                continue
            try:
                if game.num_tackle_zones_at(carrier, square) > 0:
                    continue
            except Exception:
                continue
            found.append(square)
            break
    return found


def _around(game, square: Square | None, limit: int) -> list[Square]:
    if square is None:
        return []
    found = []
    for sq in game.get_adjacent_squares(square, occupied=False):
        if game.is_out_of_bounds(sq):
            continue
        found.append(sq)
    found.sort(key=lambda sq: (sq.y, sq.x))
    return found[:limit]


@dataclass
class Roles:
    phase: str
    safety: Player | None = None
    safety_target: Square | None = None
    markers: list[tuple[Player, Square]] = field(default_factory=list)
    cage: list[tuple[Player, Square]] = field(default_factory=list)
    outlets: list[tuple[Player, Square]] = field(default_factory=list)
    press: list[tuple[Player, Square]] = field(default_factory=list)
    ball: Player | None = None

    def player_ids(self) -> set[int]:
        ids = set()
        if self.safety is not None:
            ids.add(id(self.safety))
        for player, _sq in self.markers + self.cage + self.outlets + self.press:
            ids.add(id(player))
        return ids

    def is_role(self, player: Player) -> bool:
        return player is not None and id(player) in self.player_ids()

    def ordered_targets(self) -> list[tuple[str, Player, Square]]:
        rows: list[tuple[str, Player, Square]] = []
        if self.safety is not None and self.safety_target is not None:
            rows.append(("safety", self.safety, self.safety_target))
        for player, square in self.markers:
            rows.append(("marker", player, square))
        for player, square in self.cage:
            rows.append(("cage", player, square))
        for player, square in self.outlets:
            rows.append(("outlet", player, square))
        for player, square in self.press:
            rows.append(("press", player, square))
        return rows

    def to_assignment(self) -> dict[Player, Square]:
        out: dict[Player, Square] = {}
        for _name, player, square in self.ordered_targets():
            out[player] = square
        return out


def _nearest(game, players: list[Player], square: Square, reserved: set[Player]) -> Player | None:
    best = None
    best_dist = 99
    for player in players:
        if player in reserved or player.position is None:
            continue
        dist = chebyshev(player.position, square)
        if dist < best_dist and dist <= player.get_ma() + 2:
            best_dist = dist
            best = player
    return best


def assign_roles(
    game,
    team,
    phase: str,
    *,
    safety: bool = True,
    mark: bool = True,
    outlets: bool = True,
    press: bool = True,
    loose_screen: bool = True,
) -> Roles:
    roles = Roles(phase=phase)
    reserved: set[Player] = set()
    carrier = game.get_ball_carrier()
    if carrier is not None and carrier.team == team:
        roles.ball = carrier
        reserved.add(carrier)
    free = [p for p in _standing(team) if game.num_tackle_zones_in(p) == 0]

    if safety and phase in ("defense", "loose_ours", "loose_theirs", "press", "attack_pressed"):
        pair = _safety_pair(game, team, reserved)
        if pair is not None:
            roles.safety, roles.safety_target = pair
            reserved.add(pair[0])

    if mark:
        threats = _threats(game, team)
        candidates = [p for p in free if p not in reserved]
        if threats and candidates:
            covers = [_cover_squares(game, team, threat) for threat in threats]
            cost = []
            chosen_sq: list[list[Square | None]] = []
            for threat_i, _threat in enumerate(threats):
                row = []
                squares_for = []
                for player in candidates:
                    steps, square = _path_cost(game, player, covers[threat_i])
                    row.append(steps)
                    squares_for.append(square)
                cost.append(row)
                chosen_sq.append(squares_for)
            for row_i, col_i in hungarian(cost):
                square = chosen_sq[row_i][col_i]
                player = candidates[col_i]
                if square is None or cost[row_i][col_i] >= UNREACHABLE:
                    continue
                if player in reserved:
                    continue
                roles.markers.append((player, square))
                reserved.add(player)
                if len(roles.markers) >= 3:
                    break

    if outlets and phase in ("attack", "attack_pressed") and roles.ball is not None:
        for square in _outlet_squares(game, team, roles.ball):
            player = _nearest(game, free, square, reserved)
            if player is None:
                continue
            roles.outlets.append((player, square))
            reserved.add(player)
            if len(roles.outlets) >= 2:
                break

    if phase in ("attack", "attack_pressed") and roles.ball is not None and roles.ball.position is not None:
        for square in _cage_squares(game, roles.ball):
            occ = game.get_player_at(square)
            if occ is not None and occ.team == team and occ.state.up:
                reserved.add(occ)
                continue
            player = _nearest(game, free, square, reserved)
            if player is None:
                continue
            roles.cage.append((player, square))
            reserved.add(player)
            if len(roles.cage) >= 4:
                break

    screen = False
    limit = 0
    anchor = None
    if press and phase == "press":
        screen = True
        limit = 3
        anchor = game.get_ball_position()
    elif loose_screen and phase == "loose_ours":
        screen = True
        limit = 2
        anchor = game.get_ball_position()
    if screen and anchor is not None:
        taken = 0
        for square in _around(game, anchor, 6):
            player = _nearest(game, free, square, reserved)
            if player is None:
                continue
            roles.press.append((player, square))
            reserved.add(player)
            taken += 1
            if taken >= limit:
                break
    return roles


def role_variants(game, team, phase: str, flags: dict) -> list[Roles]:
    """Pełny przydział i warianty z jedną wyłączoną rolą. Do głowy zagrożenia."""
    base = {
        "safety": bool(flags.get("safety", True)),
        "mark": bool(flags.get("mark", True)),
        "outlets": bool(flags.get("outlets", True)),
        "press": bool(flags.get("press", True)),
        "loose_screen": bool(flags.get("loose_screen", True)),
    }
    specs = [dict(base)]
    for key in ("safety", "mark", "outlets"):
        alt = dict(base)
        alt[key] = not base[key]
        specs.append(alt)
    found: list[Roles] = []
    seen: set[tuple] = set()
    for spec in specs:
        roles = assign_roles(game, team, phase, **spec)
        key = tuple(sorted((id(p), sq.x, sq.y) for p, sq in roles.to_assignment().items()))
        if key in seen:
            continue
        seen.add(key)
        found.append(roles)
    return found or [assign_roles(game, team, phase)]
