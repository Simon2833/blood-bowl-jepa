"""Agent turniejowy: JEPA + gate vs noop (+ opcjonalnie situational gate).

Plan piłki jest osobnym eksperymentem (BALL_PLAN). Pin formacji zostaje
0.02 / 0.5 / offense_only. Latent v1 nie rozróżnia przesunięcia piłki.
"""
from __future__ import annotations

from pathlib import Path

import botbowl
import botbowl.core.pathfinding as pf
from botbowl import Action, ActionType, Game
from botbowl.core.model import Formation, Player, Square

from mag_bb.agents.formation_baseline import FormationBaselineBot, _path_to_move_actions
from mag_bb.agents.formations import is_offense_drive, pick_best_formation_jepa, queue_formation_moves
from mag_bb.agents.jepa_scorer import clear_jepa_scorer_cache, get_jepa_scorer
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

ROOT = Path(__file__).resolve().parents[3]
TOUR_GATE_PIN = ROOT / "runs" / "eval" / "tour_gate_config.json"


def tour_gate_defaults() -> dict:
    """Pin tour: 0.02 / 0.5 / offense_only.

    Pięć kluczy z runs/eval/tour_gate_config.json nadpisuje te wartości,
    gdy plik jest. Reszta zostaje z kodu.
    """
    cfg = {
        "gate_delta": 0.020,
        "min_path_prob": 0.50,
        "offense_only": True,
        "require_own_bc": False,
        "use_nudges": False,
        "top_k": 3,
        "delta_override": 0.020,
        "pick_mode": "tie_break",
        "blend_weight": 0.75,
        "max_formation_moves": 1,
        "noop_gate": True,
        "proxy_steps": 3,
    }
    if TOUR_GATE_PIN.is_file():
        import json

        pin = json.loads(TOUR_GATE_PIN.read_text(encoding="utf-8"))
        for key in (
            "gate_delta",
            "min_path_prob",
            "offense_only",
            "require_own_bc",
            "use_nudges",
            "noop_gate",
        ):
            if key in pin:
                cfg[key] = pin[key]
    return cfg


def _deep_wall_offense() -> Formation:
    """Trzech na linii, ściana w poprzek środka, nosiciel z Pewnymi Dłońmi za ścianą."""
    rows = [["-"] * 13 for _ in range(15)]
    rows[6][12] = "x"
    rows[7][12] = "S"
    rows[8][12] = "x"
    for y in range(4, 11):
        rows[y][10] = "x"
    rows[7][6] = "s"
    return Formation("Deep Wall Offense", rows)


def _scripted_handles_ball(actions: list, carrier) -> bool:
    """Scripted sam rusza piłkę albo robi swój blitz. Resztę można podmienić."""
    if not actions or carrier is None:
        return False
    first = actions[0]
    if first.action_type == ActionType.START_BLITZ:
        return True
    if first.player is not carrier:
        return False
    return first.action_type in (
        ActionType.START_MOVE,
        ActionType.START_HANDOFF,
        ActionType.START_PASS,
    )


def _mark_opp_carrier(game: Game, team, carrier: Player):
    """Wejście w kontakt z nosicielem przeciwnika. Scripted staje obok tylko przy p==1, więc klatka zostaje nietknięta."""
    if carrier.position is None or not carrier.state.up:
        return None
    if game.num_tackle_zones_in(carrier) >= 2:
        return None
    adjacent = {
        (sq.x, sq.y)
        for sq in game.get_adjacent_squares(carrier.position, occupied=False)
    }
    if not adjacent:
        return None
    best = None
    best_key: tuple[float, int] | None = None
    for player in team.players:
        if player.position is None or not player.state.up or player.state.used:
            continue
        if game.num_tackle_zones_in(player) > 0:
            continue
        for path in pf.get_all_paths(game, player):
            if path is None or len(path.steps) < 2 or float(path.prob) < 0.65:
                continue
            dest = path.get_last_step()
            if (dest.x, dest.y) not in adjacent:
                continue
            key = (float(path.prob), -len(path.steps))
            if best_key is None or key > best_key:
                best_key = key
                best = (player, path)
    return best


def _handoff_to_open(game: Game, team, carrier: Player):
    """Piłka od oznaczonego nosiciela do wolnego gracza bliżej pola punktowego."""
    if (
        carrier.position is None
        or not carrier.state.up
        or carrier.state.used
        or game.num_tackle_zones_in(carrier) <= 0
        or not game.is_handoff_available()
    ):
        return None
    end_x = game.get_opp_endzone_x(team)
    here = abs(carrier.position.x - end_x)
    best = None
    best_key: tuple[float, int] | None = None
    for player in team.players:
        if player is carrier or player.position is None or not player.state.up or player.state.used:
            continue
        if game.num_tackle_zones_in(player) > 0:
            continue
        progress = here - abs(player.position.x - end_x)
        if progress < 2:
            continue
        path = pf.get_safest_path(game, carrier, player.position, allow_team_reroll=True)
        if path is None or path.handoff_roll is None or float(path.prob) < 0.65:
            continue
        catch = float(
            game.get_catch_prob(
                player, handoff=True, allow_catch_reroll=True, allow_team_reroll=True
            )
        )
        combined = float(path.prob) * catch
        if combined < 0.5:
            continue
        key = (combined, progress)
        if best_key is None or key > best_key:
            best_key = key
            best = (player, path, combined)
    return best


def _wall_defense() -> Formation:
    """Siódemka na całej linii wznowienia, po dwóch na skrzydle krok za linią."""
    rows = []
    for y in range(15):
        row = ["-"] * 13
        if 4 <= y <= 10:
            row[12] = "S" if y == 7 else "x"
        elif y in (1, 2, 12, 13):
            row[11] = "x"
        rows.append(row)
    return Formation("Wall Defense", rows)


def _clearance(game: Game, team, sq: Square) -> int:
    best = 99
    for player in game.get_opp_team(team).players:
        if player.position is None or not player.state.up:
            continue
        dist = max(abs(player.position.x - sq.x), abs(player.position.y - sq.y))
        if dist < best:
            best = dist
    return best


def _noop_assignment(team) -> dict[Player, Square]:
    return {
        p: p.position
        for p in team.players
        if p.position is not None and p.state.up and not p.state.used
    }


class FormationJepaTourBot(FormationBaselineBot):
    """
    Jak formation-jepa, ale ruch formacji tylko gdy JEPA score_delta(assignment)
    bije noop o GATE_DELTA. Opcjonalnie: tylko offense / tylko przy wlasnym BC.
    """

    BOT_ID = "formation-jepa-tour"
    CHECKPOINT: str | None = None
    TOP_K = 3
    DELTA_OVERRIDE = 0.020
    GATE_DELTA = 0.020
    PICK_MODE = "tie_break"
    BLEND_WEIGHT = 0.75
    MAX_FORMATION_MOVES = 1
    MIN_PATH_PROB = 0.50
    NOOP_GATE = True
    OFFENSE_ONLY = False
    REQUIRE_OWN_BC = False
    USE_NUDGES = False
    NUDGE_STEP = 1
    NUDGE_MAX_MOVERS = 2
    # Wyłączone po #91–#95: latent ślepy, ucieczka p=0.51, blitz bez wolnego gracza, punkt 1/161.
    BALL_PLAN = False
    SCORE_MIN_PROB = 0.55
    # #97: wejście w kontakt p>=0.65 wzięte 23/294, TD bez ruchu. Wyłączone.
    MARK_OPP = False
    # #98: podanie do wolnego 5/250, TD bez ruchu. Wyłączone.
    HANDOFF_OPEN = False
    # #99: 8g 1-1-6 TD 0.375, confirm 20g 0-2-18 TD 0.05. Wyłączone.
    WIDE_RUN = False
    # #100: 20g 2-1-17, TD 0.15:1.25. Poniżej progu, wyłączone.
    WALL_DEF = False
    # Odczyt kolumny piłki. Włączany tylko po progu 70% na zbiorze trzymającym.
    BALL_READOUT = False
    READOUT_CKPT: str | None = None
    READOUT_MODE = "now"
    READOUT_MIN_PROB = 0.5
    READOUT_DRY = False
    # Wolny gracz staje przy tym, kto kryje naszego nosiciela. Domyślnie wyłączone.
    ASSIST_MARK = False
    # Blok w zawodnika, który kryje naszego nosiciela. Domyślnie wyłączone.
    FREE_CARRIER = False
    FREE_CARRIER_FLOOR = 0.33
    FREE_CARRIER_SELF = False
    # Spis legalnych akcji przy krytym nosicielu. Nie zmienia planu.
    CENSUS = False
    # Przy kryciu weź ścieżkę p>=0.5 bliżej endzone, jeśli scripted nie blokuje.
    FORWARD_MARKED = False
    # Raz na turę: zbij kryjącego, zanim scripted ruszy kogoś innego. #121: 15 bloków, TD 0.0. Wyłączone.
    MARKER_FIRST = False
    # Wejście do endzone od p=0.5. Scripted bierze dopiero od 0.7.
    SCORE_OPEN = False
    # Obrona: wolny gracz na ścieżce p==1 między ich nosicielem a naszą endzone.
    SCREEN_LANE = False
    # Podanie do kolegi bliżej endzone, gdy łączna szansa >= 0.5.
    PASS_OPEN = False
    # Asysta od p=0.5, blok w kryjącego tylko przy dwóch kościach.
    ASSIST_DICE = False
    # Kop w róg ich połowy, przy linii bocznej.
    KICK_CORNER = False
    # Ustawienie ataku: linia zamiast klina.
    LINE_OFFENSE = False
    # Obrona: raz na turę blitz w klatkę ich nosiciela, dwie kości, ścieżka od 0.5.
    CAGE_BLITZ = False
    # Odbiór: ściana między linią a miejscem kopu, nosiciel za nią.
    DEEP_WALL = False

    def __init__(self, name: str | None = None):
        super().__init__(name or self.BOT_ID)
        if self.WALL_DEF:
            self.def_formation = _wall_defense()
        if self.LINE_OFFENSE:
            from mag_bb.agents.formations import offense_formations

            self.off_formation = offense_formations()[1]
        if self.DEEP_WALL:
            self.off_formation = _deep_wall_offense()
        if self.CHECKPOINT is None:
            raise RuntimeError("FormationJepaTourBot nie zarejestrowany — wywołaj register_bot()")
        self._scorer = get_jepa_scorer(self.CHECKPOINT)
        self.ball_stats: dict[str, int] = {
            "plans": 0,
            "marked_carrier": 0,
            "scripted_kept": 0,
            "stuck_own_ball": 0,
            "escape_offered": 0,
            "blitz_offered": 0,
            "escape_taken": 0,
            "blitz_taken": 0,
            "jepa_held": 0,
            "escape_low_prob": 0,
            "blitz_scan": 0,
            "blitz_unavailable": 0,
            "blitz_no_marker": 0,
            "blitz_no_open": 0,
            "blitz_no_path": 0,
            "blitz_odds": 0,
            "defense_turns": 0,
            "mark_taken": 0,
            "mark_none": 0,
            "handoff_taken": 0,
            "handoff_none": 0,
            "wide_taken": 0,
            "wide_kept": 0,
            "readout_taken": 0,
            "readout_none": 0,
            "readout_error": 0,
            "free_taken": 0,
            "free_none": 0,
            "readout_would": 0,
            "assist_taken": 0,
            "assist_none": 0,
            "forward_taken": 0,
            "forward_none": 0,
            "marker_taken": 0,
            "marker_none": 0,
            "score_taken": 0,
            "score_none": 0,
            "screen_taken": 0,
            "screen_none": 0,
            "pass_taken": 0,
            "pass_none": 0,
            "dice_move": 0,
            "dice_block": 0,
            "dice_none": 0,
            "cage_taken": 0,
            "cage_none": 0,
        }
        self._marker_turn: tuple[int, int] | None = None
        self._dice_turn: tuple[int, int] | None = None
        self._pass_turn: tuple[int, int] | None = None
        self._cage_turn: tuple[int, int] | None = None
        self._readout = None
        if self.BALL_READOUT and self.READOUT_CKPT:
            from mag_bb.jepa.ball_head import load_shift_net

            self._readout = load_shift_net(self.READOUT_CKPT)
        self.goal_deltas: list[float] = []
        self.escape_probs: list[float] = []
        self.drive_rows: list[dict] | None = None
        self._drive_seen: tuple[int, int] | None = None
        self._drive_match = 0
        self.census_rows: list[dict] = []
        self._census_seen: tuple[int, int] | None = None
        self.behavior = None

    def new_game(self, game, team):
        beh = getattr(self, "behavior", None)
        if beh is not None:
            beh.finish()
        super().new_game(game, team)

    def turn(self, game):
        """Pin bez zmian. Gdy `behavior` jest ustawione, zapisuje plan tury."""
        beh = getattr(self, "behavior", None)
        if beh is None:
            return super().turn(game)
        key_before = (self.last_half, self.last_turn)
        n_before = len(self.actions)
        action = super().turn(game)
        if self.my_team is None:
            return action
        new_turn = (self.last_half, self.last_turn) != key_before
        if new_turn or n_before == 0:
            beh.note_plan(game, self.my_team, [action, *self.actions])
        return action

    def _log_drive(self, game: Game, ball_carrier) -> None:
        """Jedna linia na turę: kiedy nosiciel dostaje pierwszą strefę."""
        if self.drive_rows is None:
            return
        half = int(game.state.half)
        turn = int(self.my_team.state.turn)
        key = (half, turn)
        if self._drive_seen is not None and key < self._drive_seen:
            self._drive_match += 1
        if key == self._drive_seen:
            return
        self._drive_seen = key
        own_up = [
            p
            for p in self.my_team.players
            if p.position is not None and p.state.up
        ]
        open_n = sum(1 for p in own_up if game.num_tackle_zones_in(p) == 0)
        own_ball = ball_carrier is not None and ball_carrier.team == self.my_team
        carrier_tz = None
        carrier_dist = None
        if ball_carrier is not None and ball_carrier.position is not None:
            carrier_tz = int(game.num_tackle_zones_in(ball_carrier))
            if own_ball:
                carrier_dist = int(game.get_distance_to_endzone(ball_carrier))
        opp = game.get_opp_team(self.my_team)
        self.drive_rows.append(
            {
                "match": self._drive_match,
                "half": half,
                "turn": turn,
                "own_ball": own_ball,
                "carrier_tz": carrier_tz,
                "carrier_dist": carrier_dist,
                "open_own": open_n,
                "up_own": len(own_up),
                "us": int(self.my_team.state.score),
                "them": int(opp.state.score),
            }
        )

    def _census(self, game: Game, ball_carrier) -> None:
        """Jedna linia na turę: co wolno zrobić, gdy nasz nosiciel jest w strefie."""
        if not self.CENSUS:
            return
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or game.num_tackle_zones_in(carrier) <= 0
        ):
            return
        half = int(game.state.half)
        turn = int(self.my_team.state.turn)
        key = (half, turn)
        if key == self._census_seen:
            return
        self._census_seen = key
        types = []
        n_block = n_move = n_blitz = n_handoff = n_pass = 0
        for choice in game.get_available_actions():
            name = choice.action_type.name
            types.append(name)
            count = len(choice.players)
            if choice.action_type == ActionType.START_BLOCK:
                n_block = count
            elif choice.action_type == ActionType.START_MOVE:
                n_move = count
            elif choice.action_type == ActionType.START_BLITZ:
                n_blitz = count
            elif choice.action_type == ActionType.START_HANDOFF:
                n_handoff = count
            elif choice.action_type == ActionType.START_PASS:
                n_pass = count
        markers = {
            id(p)
            for p in game.get_adjacent_opponents(carrier, down=False)
            if p.position is not None
        }
        blocks = up94 = up50 = down50 = on_marker = marker_down50 = 0
        for attacker in self.my_team.players:
            if attacker.position is None or not attacker.state.up or attacker.state.used:
                continue
            for defender in game.get_adjacent_opponents(attacker, down=False):
                if defender.position is None:
                    continue
                p_self, p_opp, _fs, _fo = game.get_block_probs(attacker, defender)
                p_up = 1.0 - float(p_self)
                blocks += 1
                if p_up > 0.94:
                    up94 += 1
                if p_up >= 0.5:
                    up50 += 1
                if float(p_opp) >= 0.5:
                    down50 += 1
                if id(defender) in markers:
                    on_marker += 1
                    if float(p_opp) >= 0.5:
                        marker_down50 += 1
        end_x = int(game.get_opp_endzone_x(self.my_team))
        here = abs(int(carrier.position.x) - end_x)
        paths = closer25 = closer50 = 0
        path_max = 0.0
        try:
            for path in pf.get_all_paths(game, carrier):
                if path is None or len(path.steps) < 2:
                    continue
                dest = path.get_last_step()
                if dest is None:
                    continue
                prob = float(path.prob)
                paths += 1
                path_max = max(path_max, prob)
                if abs(int(dest.x) - end_x) >= here:
                    continue
                if prob >= 0.25:
                    closer25 += 1
                if prob >= 0.5:
                    closer50 += 1
        except Exception:
            paths = -1
        scripted = self.actions[0].action_type.name if self.actions else ""
        self.census_rows.append(
            {
                "half": half,
                "turn": turn,
                "tz": int(game.num_tackle_zones_in(carrier)),
                "dist": int(game.get_distance_to_endzone(carrier)),
                "scripted": scripted,
                "types": types,
                "n_block": n_block,
                "n_move": n_move,
                "n_blitz": n_blitz,
                "n_handoff": n_handoff,
                "n_pass": n_pass,
                "blocks": blocks,
                "up94": up94,
                "up50": up50,
                "down50": down50,
                "on_marker": on_marker,
                "marker_down50": marker_down50,
                "paths": paths,
                "closer25": closer25,
                "closer50": closer50,
                "path_max": round(path_max, 3),
            }
        )

    def _cage_blitz(self, game: Game, ball_carrier) -> bool:
        """Blitz w ich nosiciela albo w zawodnika klatki. Dwie kości, dojście od 0.5."""
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team == self.my_team
            or carrier.position is None
            or not carrier.state.up
            or game.num_tackle_zones_in(carrier) > 0
            or not game.is_blitz_available()
        ):
            return False
        if self.actions and self.actions[0].action_type in (ActionType.START_BLOCK, ActionType.START_BLITZ):
            self.ball_stats["cage_none"] += 1
            return False
        key = (game.state.half, game.state.round)
        if self._cage_turn == key:
            return False
        best = None
        best_key = None
        for player in self.my_team.players:
            if player.position is None or not player.state.up or player.state.used:
                continue
            start = Action(ActionType.START_BLITZ, player=player)
            if not game._is_action_allowed(start):
                continue
            for path in pf.get_all_paths(game, player, blitz=True):
                if path is None or path.block_dice is None or int(path.block_dice) < 2:
                    continue
                if float(path.prob) < 0.5 or len(path.steps) < 2:
                    continue
                defender = game.get_player_at(path.get_last_step())
                if defender is None or defender.team != carrier.team or not defender.state.up:
                    continue
                if defender is not carrier and defender.position.distance(carrier.position) != 1:
                    continue
                rank = (1 if defender is carrier else 0, int(path.block_dice), float(path.prob))
                if best_key is None or rank > best_key:
                    best_key = rank
                    best = (player, path, start)
        if best is None:
            self.ball_stats["cage_none"] += 1
            return False
        player, path, start = best
        self.actions = [start, *_path_to_move_actions()(game, player, path)]
        self.ball_stats["cage_taken"] += 1
        self._cage_turn = key
        return True

    def place_ball(self, game: Game):
        if not self.KICK_CORNER or self.opp_team is None:
            return super().place_ball(game)
        end_x = game.get_opp_endzone_x(self.my_team)
        legal = []
        for choice in game.state.available_actions:
            if choice.action_type == ActionType.PLACE_BALL:
                legal.extend(choice.positions or [])
        if not legal:
            return super().place_ball(game)
        best = min(legal, key=lambda sq: (min(sq.y, game.arena.height - 1 - sq.y), abs(sq.x - end_x)))
        return Action(ActionType.PLACE_BALL, position=best)

    def _screen_lane(self, game: Game, ball_carrier) -> bool:
        """Wolny gracz staje na pewnej ścieżce między ich nosicielem a naszą endzone."""
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team == self.my_team
            or carrier.position is None
            or not carrier.state.up
            or game.num_tackle_zones_in(carrier) > 0
        ):
            return False
        score_x = game.get_opp_endzone_x(carrier.team)
        cx, cy = carrier.position.x, carrier.position.y
        direction = 1 if score_x > cx else -1

        def lane_cost(x: int, y: int) -> int | None:
            if (x - cx) * direction <= 0:
                return None
            return abs(y - cy) * 4 + abs(x - cx)

        best = None
        best_key = None
        for player in self.my_team.players:
            if player.position is None or not player.state.up or player.state.used:
                continue
            if game.num_tackle_zones_in(player) > 0:
                continue
            here = lane_cost(player.position.x, player.position.y)
            start = Action(ActionType.START_MOVE, player=player)
            if not game._is_action_allowed(start):
                continue
            for path in pf.get_all_paths(game, player):
                if path is None or len(path.steps) < 2 or float(path.prob) < 1.0:
                    continue
                dest = path.get_last_step()
                if dest is None or game.get_player_at(dest) not in (None, player):
                    continue
                cost = lane_cost(dest.x, dest.y)
                if cost is None or (here is not None and cost >= here):
                    continue
                key = (cost, len(path.steps))
                if best_key is None or key < best_key:
                    best_key = key
                    best = (player, path, start)
        if best is None:
            self.ball_stats["screen_none"] += 1
            return False
        player, path, start = best
        self.actions = [start, *_path_to_move_actions()(game, player, path)]
        self.ball_stats["screen_taken"] += 1
        return True

    def _pass_open(self, game: Game, ball_carrier) -> bool:
        """Podanie do kolegi bliżej endzone, gdy szansa podania razy złapania >= 0.5."""
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
            or not game.is_pass_available()
        ):
            return False
        key = (game.state.half, game.state.round)
        if self._pass_turn == key:
            return False
        start = Action(ActionType.START_PASS, player=carrier)
        if not game._is_action_allowed(start):
            self.ball_stats["pass_none"] += 1
            return False
        piece = game.get_ball_at(carrier.position)
        if piece is None:
            self.ball_stats["pass_none"] += 1
            return False
        end_x = game.get_opp_endzone_x(self.my_team)
        here = abs(carrier.position.x - end_x)
        legal = {(sq.x, sq.y) for sq in game.get_pass_distances(carrier, piece)[0]}
        best = None
        best_key = None
        for mate in self.my_team.players:
            if mate is carrier or mate.position is None or not mate.state.up or not mate.can_catch():
                continue
            progress = here - abs(mate.position.x - end_x)
            if progress < 1 or (mate.position.x, mate.position.y) not in legal:
                continue
            p_pass = game.get_pass_prob(carrier, piece, mate.position, allow_pass_reroll=True, allow_team_reroll=True)
            p_catch = game.get_catch_prob(mate, accurate=True, allow_catch_reroll=True, allow_team_reroll=False)
            combined = float(p_pass) * float(p_catch)
            if combined < 0.5:
                continue
            key = (combined, progress)
            if best_key is None or key > best_key:
                best_key = key
                best = mate
        if best is None:
            self.ball_stats["pass_none"] += 1
            return False
        self.actions = [start, Action(ActionType.PASS, position=best.position)]
        self.ball_stats["pass_taken"] += 1
        self._pass_turn = key
        return True

    def _assist_dice(self, game: Game, ball_carrier) -> bool:
        """Dojście na asystę od p=0.5. Blok w kryjącego tylko przy dwóch kościach."""
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
        ):
            return False
        markers = [p for p in game.get_adjacent_opponents(carrier, down=False) if p.position is not None]
        if not markers:
            return False
        key = (game.state.half, game.state.round)
        if self._dice_turn == key:
            for marker in markers:
                for player in self.my_team.players:
                    if (
                        player.position is None
                        or not player.state.up
                        or player.state.used
                        or player.position.distance(marker.position) != 1
                    ):
                        continue
                    if game.num_block_dice(player, marker) < 2:
                        continue
                    action = Action(ActionType.START_BLOCK, player=player, position=marker.position)
                    if not game._is_action_allowed(action):
                        continue
                    self.actions = [action]
                    self.ball_stats["dice_block"] += 1
                    return True
            self.ball_stats["dice_none"] += 1
            return False
        if _scripted_handles_ball(self.actions, carrier):
            self.ball_stats["dice_none"] += 1
            return False
        squares = []
        for marker in markers:
            for sq in game.get_adjacent_squares(marker.position, occupied=False):
                if game.get_player_at(sq) is not None:
                    continue
                opps = game.get_adjacent_players(sq, team=self.opp_team, down=False)
                if len(opps) == 1 and opps[0] is marker:
                    squares.append(sq)
        best = None
        best_prob = 0.0
        for player in self.my_team.players:
            if player is carrier or player.position is None or not player.state.up or player.state.used:
                continue
            if game.num_tackle_zones_in(player) > 0:
                continue
            start = Action(ActionType.START_MOVE, player=player)
            if not game._is_action_allowed(start):
                continue
            targets = {(sq.x, sq.y): sq for sq in squares}
            for path in pf.get_all_paths(game, player):
                if path is None or len(path.steps) < 2 or float(path.prob) < 0.5:
                    continue
                dest = path.get_last_step()
                if dest is None or (dest.x, dest.y) not in targets:
                    continue
                if float(path.prob) <= best_prob:
                    continue
                best_prob = float(path.prob)
                best = (player, path, start)
        if best is None:
            self.ball_stats["dice_none"] += 1
            return False
        player, path, start = best
        self.actions = [start, *_path_to_move_actions()(game, player, path)]
        self.ball_stats["dice_move"] += 1
        self._dice_turn = key
        return True

    def _make_plan(self, game: Game, ball_carrier):
        self._log_drive(game, ball_carrier)
        super(FormationBaselineBot, self)._make_plan(game, ball_carrier)
        self._census(game, ball_carrier)
        self.ball_stats["plans"] += 1
        scripted = list(self.actions)
        if _scripted_handles_ball(scripted, ball_carrier):
            self.ball_stats["scripted_kept"] += 1
            if self.WIDE_RUN and self._widen_run(game, ball_carrier, scripted):
                return
        elif self.HANDOFF_OPEN and self._handoff_open(game, ball_carrier):
            return
        elif self.MARK_OPP and self._mark_opp(game, ball_carrier):
            return
        elif self.BALL_PLAN:
            self.actions = []
            if self._ball_plan(game, ball_carrier):
                return
            self.actions = scripted
        elif self.BALL_READOUT and self._readout_escape(game, ball_carrier):
            return
        elif (
            self.FREE_CARRIER
            and self.actions
            and self.actions[-1].action_type == ActionType.END_TURN
            and self._free_carrier(game, ball_carrier)
        ):
            return
        elif (
            self.ASSIST_MARK
            and self.actions
            and self.actions[-1].action_type == ActionType.END_TURN
            and self._assist_marker(game, ball_carrier)
        ):
            return
        if self.SCORE_OPEN and self._score_open(game, ball_carrier):
            return
        if (
            self.MARKER_FIRST
            and self.actions
            and self.actions[0].action_type not in (ActionType.START_BLOCK, ActionType.START_BLITZ)
            and self._marker_first(game, ball_carrier)
        ):
            return
        if (
            self.FORWARD_MARKED
            and self.actions
            and self.actions[0].action_type not in (ActionType.START_BLOCK, ActionType.START_BLITZ)
            and self._forward_marked(game, ball_carrier)
        ):
            return
        if self.CAGE_BLITZ and self._cage_blitz(game, ball_carrier):
            return
        if self.PASS_OPEN and self._pass_open(game, ball_carrier):
            return
        if self.SCREEN_LANE and self._screen_lane(game, ball_carrier):
            return
        if self.ASSIST_DICE and self._assist_dice(game, ball_carrier):
            return
        if self.actions and self.actions[-1].action_type == ActionType.END_TURN:
            self._gate_add("end_turn_slot")
            self.actions.clear()
            if self._formation_step(game):
                return
            self.actions.append(Action(ActionType.END_TURN))

    def _readout_escape(self, game: Game, ball_carrier) -> bool:
        """Weź ucieczkę, gdy odczyt widzi piłkę bliżej endzone niż na obecnym polu."""
        carrier = ball_carrier
        if (
            self._readout is None
            or carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
            or game.num_tackle_zones_in(carrier) <= 0
        ):
            return False
        try:
            return self._readout_escape_inner(game, carrier)
        except Exception:
            self.ball_stats["readout_error"] += 1
            return False

    def _readout_escape_inner(self, game: Game, carrier) -> bool:
        import numpy as np
        import torch

        from mag_bb.jepa.ball_head import stamp_ball_carrier
        from mag_bb.jepa.obs import observation_from_game
        from mag_bb.agents.jepa_scorer import _layer_indices, _xy

        obs = observation_from_game(self._scorer.env, game)
        if obs is None:
            self.ball_stats["readout_none"] += 1
            return False
        spatial, _ns = obs
        layers = _layer_indices(self._scorer.env)
        ball_i = layers.get("balls")
        own_i = layers.get("own players")
        if ball_i is None or own_i is None:
            self.ball_stats["readout_none"] += 1
            return False
        flip = bool(self._scorer.env.away_team_active())
        width = int(spatial.shape[2])
        ball = spatial[ball_i]
        if float(ball.max()) <= 0:
            self.ball_stats["readout_none"] += 1
            return False
        cy, cx = np.unravel_index(int(ball.argmax()), ball.shape)
        end_game = int(game.get_opp_endzone_x(self.my_team))
        end_x, _end_y = _xy(end_game, 0, flip=flip, width=width)

        def pred_at(ny: int, nx: int) -> float:
            board = stamp_ball_carrier(spatial, ball_i, own_i, int(cy), int(cx), ny, nx)
            board_t = torch.from_numpy(board).unsqueeze(0)
            with torch.no_grad():
                if self.READOUT_MODE == "future":
                    value = self._readout.forward_future(board_t)
                else:
                    value = self._readout(board_t)
            return float(value.reshape(-1)[0])

        here = pred_at(int(cy), int(cx))
        best_path = None
        best_dist = abs(here - end_x)
        for path in pf.get_all_paths(game, carrier):
            if path is None or len(path.steps) < 2 or float(path.prob) < self.READOUT_MIN_PROB:
                continue
            dest = path.get_last_step()
            if dest is None or game.get_player_at(dest) not in (None, carrier):
                continue
            dx, dy = _xy(int(dest.x), int(dest.y), flip=flip, width=width)
            if not (0 <= dy < spatial.shape[1] and 0 <= dx < width):
                continue
            dist = abs(pred_at(dy, dx) - end_x)
            if dist + 0.5 < best_dist:
                best_dist = dist
                best_path = path
        if best_path is None:
            self.ball_stats["readout_none"] += 1
            return False
        if self.READOUT_DRY:
            self.ball_stats["readout_would"] += 1
            return False
        start = Action(ActionType.START_MOVE, player=carrier)
        if not game._is_action_allowed(start):
            self.ball_stats["readout_none"] += 1
            return False
        self.actions = [start, *_path_to_move_actions()(game, carrier, best_path)]
        self.ball_stats["readout_taken"] += 1
        return True

    def _free_carrier(self, game: Game, ball_carrier) -> bool:
        """Zbij krycie nosiciela blokiem sąsiada. Scripted przy END_TURN tego progu nie bierze."""
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or game.num_tackle_zones_in(carrier) <= 0
        ):
            self.ball_stats["free_none"] += 1
            return False
        markers = list(game.get_adjacent_opponents(carrier, down=False))
        best = None
        best_key = None
        for attacker in self.my_team.players:
            if attacker.position is None or not attacker.state.up or attacker.state.used:
                continue
            if attacker is carrier and not self.FREE_CARRIER_SELF:
                continue
            for marker in markers:
                if marker.position is None:
                    continue
                if attacker.position.distance(marker.position) > 1:
                    continue
                start = Action(ActionType.START_BLOCK, player=attacker)
                if not game._is_action_allowed(start):
                    continue
                p_self, p_opp, _fumble_self, _fumble_opp = game.get_block_probs(attacker, marker)
                p_up = 1.0 - float(p_self)
                p_down = float(p_opp)
                if p_down < self.FREE_CARRIER_FLOOR and p_up < 0.5:
                    continue
                key = (p_down, p_up)
                if best_key is None or key > best_key:
                    best_key = key
                    best = (attacker, marker)
        if best is None:
            self.ball_stats["free_none"] += 1
            return False
        attacker, marker = best
        self.actions = [
            Action(ActionType.START_BLOCK, player=attacker),
            Action(ActionType.BLOCK, position=marker.position),
        ]
        self.ball_stats["free_taken"] += 1
        return True

    def _marker_first(self, game: Game, ball_carrier) -> bool:
        """Jedna próba na turę: sąsiad zbija kryjącego, próg zbicia 0.5."""
        carrier = ball_carrier
        half = int(game.state.half)
        turn = int(self.my_team.state.turn)
        if self._marker_turn == (half, turn):
            return False
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or game.num_tackle_zones_in(carrier) <= 0
        ):
            self.ball_stats["marker_none"] += 1
            return False
        markers = [p for p in game.get_adjacent_opponents(carrier, down=False) if p.position is not None]
        best = None
        best_key = None
        for attacker in self.my_team.players:
            if attacker is carrier or attacker.position is None or not attacker.state.up or attacker.state.used:
                continue
            for marker in markers:
                if attacker.position.distance(marker.position) > 1:
                    continue
                start = Action(ActionType.START_BLOCK, player=attacker)
                if not game._is_action_allowed(start):
                    continue
                _p_self, p_opp, _fumble_self, _fumble_opp = game.get_block_probs(attacker, marker)
                p_down = float(p_opp)
                if p_down < 0.5:
                    continue
                p_up = 1.0 - float(_p_self)
                key = (p_down, p_up)
                if best_key is None or key > best_key:
                    best_key = key
                    best = (attacker, marker)
        if best is None:
            self.ball_stats["marker_none"] += 1
            return False
        attacker, marker = best
        self._marker_turn = (half, turn)
        self.actions = [
            Action(ActionType.START_BLOCK, player=attacker),
            Action(ActionType.BLOCK, position=marker.position),
        ]
        self.ball_stats["marker_taken"] += 1
        return True

    def _score_open(self, game: Game, ball_carrier) -> bool:
        """Weź wejście do endzone, gdy szansa jest od 0.5 do progu scripted."""
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
        ):
            return False
        path = pf.get_safest_path_to_endzone(game, carrier, allow_team_reroll=True)
        if path is None or len(path.steps) < 2:
            self.ball_stats["score_none"] += 1
            return False
        prob = float(path.prob)
        if prob < 0.5 or prob >= 0.7:
            self.ball_stats["score_none"] += 1
            return False
        start = Action(ActionType.START_MOVE, player=carrier)
        if not game._is_action_allowed(start):
            self.ball_stats["score_none"] += 1
            return False
        self.actions = [start, *_path_to_move_actions()(game, carrier, path)]
        self.ball_stats["score_taken"] += 1
        return True

    def _assist_marker(self, game: Game, ball_carrier) -> bool:
        """Wolny gracz staje przy tym, kto kryje naszego nosiciela."""
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or game.num_tackle_zones_in(carrier) <= 0
        ):
            self.ball_stats["assist_none"] += 1
            return False
        markers = [p for p in game.get_adjacent_opponents(carrier, down=False) if p.position is not None]
        if not markers:
            self.ball_stats["assist_none"] += 1
            return False
        targets = set()
        for marker in markers:
            for square in game.get_adjacent_squares(marker.position, occupied=False):
                targets.add((square.x, square.y))
        best = None
        best_prob = 0.0
        for player in self.my_team.players:
            if player is carrier or player.position is None or not player.state.up or player.state.used:
                continue
            if game.num_tackle_zones_in(player) > 0:
                continue
            start = Action(ActionType.START_MOVE, player=player)
            if not game._is_action_allowed(start):
                continue
            for path in pf.get_all_paths(game, player):
                if path is None or len(path.steps) < 2 or float(path.prob) < 0.5:
                    continue
                dest = path.get_last_step()
                if dest is None or (dest.x, dest.y) not in targets:
                    continue
                if float(path.prob) > best_prob:
                    best_prob = float(path.prob)
                    best = (player, path)
        if best is None:
            self.ball_stats["assist_none"] += 1
            return False
        player, path = best
        start = Action(ActionType.START_MOVE, player=player)
        self.actions = [start, *_path_to_move_actions()(game, player, path)]
        self.ball_stats["assist_taken"] += 1
        return True

    def _forward_marked(self, game: Game, ball_carrier) -> bool:
        """Ścieżka p>=0.5 bliżej endzone, gdy nosiciel już stoi w strefie."""
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
            or game.num_tackle_zones_in(carrier) <= 0
        ):
            self.ball_stats["forward_none"] += 1
            return False
        end_x = int(game.get_opp_endzone_x(self.my_team))
        here = abs(int(carrier.position.x) - end_x)
        scripted_gain = -1
        if (
            self.actions
            and self.actions[0].action_type == ActionType.START_MOVE
            and self.actions[0].player is carrier
        ):
            dest = next((a.position for a in reversed(self.actions) if a.position is not None), None)
            scripted_gain = here - abs(int(dest.x) - end_x) if dest is not None else 0
        best = None
        best_key = None
        start = Action(ActionType.START_MOVE, player=carrier)
        if not game._is_action_allowed(start):
            self.ball_stats["forward_none"] += 1
            return False
        for path in pf.get_all_paths(game, carrier):
            if path is None or len(path.steps) < 2 or float(path.prob) < 0.5:
                continue
            dest = path.get_last_step()
            if dest is None or game.get_player_at(dest) not in (None, carrier):
                continue
            gain = here - abs(int(dest.x) - end_x)
            if gain < 1 or gain <= scripted_gain:
                continue
            key = (gain, float(path.prob))
            if best_key is None or key > best_key:
                best_key = key
                best = path
        if best is None:
            self.ball_stats["forward_none"] += 1
            return False
        self.actions = [start, *_path_to_move_actions()(game, carrier, best)]
        self.ball_stats["forward_taken"] += 1
        return True

    def _widen_run(self, game: Game, ball_carrier, scripted: list) -> bool:
        """Zamień najkrótszy bieg p==1 na bieg dalej od obrońców, jeśli oddaje co najwyżej 2 pola."""
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not scripted
            or scripted[0].action_type != ActionType.START_MOVE
            or scripted[0].player is not carrier
            or game.num_tackle_zones_in(carrier) > 0
        ):
            return False
        scripted_dest = next(
            (a.position for a in reversed(scripted) if a.position is not None),
            None,
        )
        if scripted_dest is None:
            return False
        end_x = game.get_opp_endzone_x(self.my_team)
        if scripted_dest.x == end_x:
            return False
        here = abs(carrier.position.x - end_x)
        scripted_gain = here - abs(scripted_dest.x - end_x)
        scripted_clear = _clearance(game, self.my_team, scripted_dest)
        best = None
        best_key: tuple[int, int] | None = None
        for path in pf.get_all_paths(game, carrier):
            if path is None or len(path.steps) < 2 or float(path.prob) < 1.0:
                continue
            dest = path.get_last_step()
            if game.get_player_at(dest) not in (None, carrier):
                continue
            if game.num_tackle_zones_at(carrier, dest) != 0:
                continue
            gain = here - abs(dest.x - end_x)
            if gain < max(1, scripted_gain - 2):
                continue
            clear = _clearance(game, self.my_team, dest)
            if clear < scripted_clear + 1:
                continue
            key = (clear, gain)
            if best_key is None or key > best_key:
                best_key = key
                best = path
        if best is None:
            self.ball_stats["wide_kept"] += 1
            return False
        start = Action(ActionType.START_MOVE, player=carrier)
        if not game._is_action_allowed(start):
            self.ball_stats["wide_kept"] += 1
            return False
        self.actions = [start, *_path_to_move_actions()(game, carrier, best)]
        self.ball_stats["wide_taken"] += 1
        return True

    def _handoff_open(self, game: Game, ball_carrier) -> bool:
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or game.num_tackle_zones_in(carrier) <= 0
        ):
            return False
        self.ball_stats["stuck_own_ball"] += 1
        found = _handoff_to_open(game, self.my_team, carrier)
        if found is None:
            self.ball_stats["handoff_none"] += 1
            return False
        _player, path, _combined = found
        start = Action(ActionType.START_HANDOFF, player=carrier)
        if not game._is_action_allowed(start):
            self.ball_stats["handoff_none"] += 1
            return False
        self.actions = [start, *_path_to_move_actions()(game, carrier, path)]
        self.ball_stats["handoff_taken"] += 1
        return True

    def _mark_opp(self, game: Game, ball_carrier) -> bool:
        carrier = ball_carrier
        if carrier is None or carrier.team == self.my_team or carrier.position is None:
            return False
        self.ball_stats["defense_turns"] += 1
        mark = _mark_opp_carrier(game, self.my_team, carrier)
        if mark is None:
            self.ball_stats["mark_none"] += 1
            return False
        player, path = mark
        start = Action(ActionType.START_MOVE, player=player)
        if not game._is_action_allowed(start):
            self.ball_stats["mark_none"] += 1
            return False
        self.actions = [start, *_path_to_move_actions()(game, player, path)]
        self.ball_stats["mark_taken"] += 1
        return True

    def _ball_plan(self, game: Game, ball_carrier) -> bool:
        """Wejście do pola punktowego poniżej progu scripted (0.7), od 0.55 w górę."""
        carrier = ball_carrier
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or carrier.state.used
            or not carrier.state.up
        ):
            return False
        self.ball_stats["stuck_own_ball"] += 1
        td_path = pf.get_safest_path_to_endzone(game, carrier, allow_team_reroll=True)
        if td_path is None:
            self.ball_stats["jepa_held"] += 1
            return False
        prob = float(td_path.prob)
        self.escape_probs.append(prob)
        if prob < self.SCORE_MIN_PROB:
            self.ball_stats["escape_low_prob"] += 1
            self.ball_stats["jepa_held"] += 1
            return False
        start = Action(ActionType.START_MOVE, player=carrier)
        if not game._is_action_allowed(start):
            self.ball_stats["jepa_held"] += 1
            return False
        self.actions.append(start)
        self.actions.extend(_path_to_move_actions()(game, carrier, td_path))
        self.ball_stats["escape_offered"] += 1
        self.ball_stats["escape_taken"] += 1
        return True

    def _situation_ok(self, game: Game, *, offense: bool) -> bool:
        if self.OFFENSE_ONLY and not offense:
            return False
        if self.REQUIRE_OWN_BC:
            carrier = game.get_ball_carrier()
            if carrier is None or carrier.team != self.my_team:
                return False
        return True

    def _gate_add(self, key: str) -> None:
        log = getattr(self, "gate_log", None)
        if log is None:
            return
        log[key] = int(log.get(key, 0)) + 1

    def _note_formation_cost(self, game: Game, assignment) -> None:
        if getattr(self, "gate_log", None) is None:
            return
        from mag_bb.agents.formations import preview_formation_moves

        preview = preview_formation_moves(
            game,
            self.my_team,
            assignment,
            max_moves=1,
            min_path_prob=0.0,
        )
        carrier = game.get_ball_carrier()
        row = preview[0] if preview else None
        if row is None:
            self._gate_add("preview_empty")
            return
        player = next((p for p in assignment if id(p) == row["player_id"]), None)
        squares = None
        gfi = None
        if player is not None and player.position is not None:
            target = assignment[player]
            import botbowl.core.pathfinding as pf

            path = pf.get_safest_path(game, player, target)
            if path is not None and path.steps is not None:
                squares = max(0, len(path.steps) - 1)
                gfi = max(0, squares - int(player.num_moves_left()))
        bucket = getattr(self, "gate_preview", None)
        if bucket is not None:
            bucket.append(
                {
                    "is_carrier": player is not None and player is carrier,
                    "path_len": squares,
                    "gfi": gfi,
                    "path_prob": row.get("path_prob"),
                    "below_floor": float(row.get("path_prob") or 0) < self.MIN_PATH_PROB,
                    "role": row.get("role"),
                }
            )

    def _formation_step(self, game: Game) -> bool:
        offense = is_offense_drive(game, self.my_team)
        if not self._situation_ok(game, offense=offense):
            self._gate_add("situation")
            return False

        _formation, assignment, _score = pick_best_formation_jepa(
            game,
            self.my_team,
            offense=offense,
            scorer=self._scorer,
            top_k=self.TOP_K,
            delta_override=self.DELTA_OVERRIDE,
            pick_mode=self.PICK_MODE,
            blend_weight=self.BLEND_WEIGHT,
            with_nudges=self.USE_NUDGES,
            nudge_step=self.NUDGE_STEP,
            nudge_max_movers=self.NUDGE_MAX_MOVERS,
        )
        if not assignment:
            self._gate_add("no_assignment")
            return False
        self._note_formation_cost(game, assignment)

        if self.NOOP_GATE:
            noop = _noop_assignment(self.my_team)
            if not noop:
                self._gate_add("no_noop")
                return False
            best_j = self._scorer.score_delta(game, self.my_team, assignment)
            noop_j = self._scorer.score_delta(game, self.my_team, noop)
            if best_j <= noop_j + self.GATE_DELTA:
                self._gate_add("gate")
                return False

        self._formation_targets = assignment
        queued = queue_formation_moves(
            game,
            self.my_team,
            assignment,
            self.actions,
            path_to_moves=_path_to_move_actions(),
            max_moves=self.MAX_FORMATION_MOVES,
            min_path_prob=self.MIN_PATH_PROB,
            block_carrier=bool(getattr(self, "block_carrier_formation", False)),
            max_path_squares=getattr(self, "max_path_squares", None),
        )
        self._gate_add("queued" if queued else "queue_empty")
        return queued

    @classmethod
    def register_bot(
        cls,
        checkpoint: Path | str | None = None,
        *,
        top_k: int = 3,
        delta_override: float = 0.020,
        gate_delta: float = 0.020,
        pick_mode: str = "tie_break",
        blend_weight: float = 0.75,
        max_formation_moves: int = 1,
        min_path_prob: float = 0.50,
        noop_gate: bool = True,
        offense_only: bool = False,
        require_own_bc: bool = False,
        use_nudges: bool = False,
        nudge_step: int = 1,
        nudge_max_movers: int = 2,
        proxy_steps: int = 3,
    ) -> None:
        ckpt = (
            resolve_jepa_checkpoint(checkpoint)
            if checkpoint is not None
            else resolve_jepa_checkpoint(pin="scripted")
        )
        cls.CHECKPOINT = str(ckpt)
        cls.TOP_K = top_k
        cls.DELTA_OVERRIDE = delta_override
        cls.GATE_DELTA = gate_delta
        cls.PICK_MODE = pick_mode
        cls.BLEND_WEIGHT = blend_weight
        cls.MAX_FORMATION_MOVES = max_formation_moves
        cls.MIN_PATH_PROB = min_path_prob
        cls.NOOP_GATE = noop_gate
        cls.OFFENSE_ONLY = offense_only
        cls.REQUIRE_OWN_BC = require_own_bc
        cls.USE_NUDGES = use_nudges
        cls.NUDGE_STEP = nudge_step
        cls.NUDGE_MAX_MOVERS = nudge_max_movers
        clear_jepa_scorer_cache()
        import mag_bb.agents.jepa_scorer as js

        js.PROXY_STEPS = proxy_steps
        get_jepa_scorer(cls.CHECKPOINT)
        if cls.BOT_ID.lower() not in [b.lower() for b in botbowl.list_bots()]:
            botbowl.register_bot(cls.BOT_ID, cls)


def register_tour_variant(
    bot_id: str,
    checkpoint: Path | str,
    **overrides,
) -> type[FormationJepaTourBot]:
    """Zarejestruj kopię tour z własnym BOT_ID i checkpointem (mecze gen vs prev)."""
    ckpt = resolve_jepa_checkpoint(checkpoint)
    cfg = tour_gate_defaults()
    cfg.update(overrides)
    class_name = "TourVariant_" + "".join(ch if ch.isalnum() else "_" for ch in bot_id)
    variant = type(
        class_name,
        (FormationJepaTourBot,),
        {
            "BOT_ID": bot_id,
            "CHECKPOINT": str(ckpt),
            "TOP_K": int(cfg["top_k"]),
            "DELTA_OVERRIDE": float(cfg["delta_override"]),
            "GATE_DELTA": float(cfg["gate_delta"]),
            "PICK_MODE": str(cfg["pick_mode"]),
            "BLEND_WEIGHT": float(cfg["blend_weight"]),
            "MAX_FORMATION_MOVES": int(cfg["max_formation_moves"]),
            "MIN_PATH_PROB": float(cfg["min_path_prob"]),
            "NOOP_GATE": bool(cfg["noop_gate"]),
            "OFFENSE_ONLY": bool(cfg["offense_only"]),
            "REQUIRE_OWN_BC": bool(cfg["require_own_bc"]),
            "USE_NUDGES": bool(cfg["use_nudges"]),
        },
    )
    import mag_bb.agents.jepa_scorer as js

    js.PROXY_STEPS = int(cfg["proxy_steps"])
    get_jepa_scorer(str(ckpt))
    registered = [b.lower() for b in botbowl.list_bots()]
    if bot_id.lower() not in registered:
        botbowl.register_bot(bot_id, variant)
    return variant
