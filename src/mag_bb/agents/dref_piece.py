"""Scripted zostaje. Dokładamy faul, którego ten plan nie ma, i późny krok z piłką.

Faul leżącego o pancerzu do 9 wchodzi zamiast ruchu, który nie jest blokiem,
blitzem ani grą piłką. Późny krok wchodzi, gdy zostaje co najwyżej dwóch
kolegów, a scripted nie rusza nosiciela. Na końcu tury zostaje formacja z JEPA.
"""
from __future__ import annotations

import sys
from pathlib import Path

import botbowl.core.pathfinding as pf
from botbowl import Action, ActionType, Skill
from botbowl.core.pathfinding.python_pathfinding import Pathfinder

_MIMIC = Path(__file__).resolve().parents[3] / "external" / "mimicbot-src" / "mimicbot"
if str(_MIMIC) not in sys.path:
    sys.path.insert(0, str(_MIMIC))

from scripted_bot import ScriptedBot, path_to_move_actions  # noqa: E402

from mag_bb.agents.formation_jepa_tour import FormationJepaTourBot  # noqa: E402
from mag_bb.agents.formations import (  # noqa: E402
    is_offense_drive,
    pick_best_formation_jepa,
    queue_formation_moves,
)


class DrefPieceBot(FormationJepaTourBot):
    def __init__(self, name: str, mode: str = "both"):
        super().__init__(name)
        self.mode = mode
        self.piece_stats = {
            "plans": 0,
            "scripted": 0,
            "late": 0,
            "foul": 0,
            "formation": 0,
            "ended": 0,
            "late_no_ball": 0,
            "late_crowd": 0,
            "late_no_path": 0,
            "foul_no_chance": 0,
            "foul_no_target": 0,
            "throw": 0,
            "scoop": 0,
            "hunt": 0,
            "loose": 0,
            "loose_blitz": 0,
            "loose_pickup": 0,
            "loose_none": 0,
            "lob": 0,
            "lob_skip": 0,
            "lob_ball": 0,
            "lob_none": 0,
            "lob_best": 0.0,
        }
        self._lob_turn = None
        if mode == "gateboth":
            self.OFFENSE_ONLY = False

    def _make_plan(self, game, ball_carrier):
        self.piece_stats["plans"] += 1
        if self.mode == "throw" and self._throw(game, ball_carrier):
            self.piece_stats["throw"] += 1
            return
        ScriptedBot._make_plan(self, game, ball_carrier)
        scripted = list(self.actions)
        if self.mode == "loose" and self._loose(game, ball_carrier, scripted):
            self.piece_stats["loose"] += 1
            return
        if self.mode == "lob":
            if not self._lob_ok(scripted):
                self.piece_stats["lob_skip"] += 1
            elif self._lob(game, ball_carrier):
                self.piece_stats["lob"] += 1
                return
        if (
            self.mode == "press"
            and scripted
            and scripted[0].action_type == ActionType.START_BLOCK
            and ball_carrier is not None
            and ball_carrier.team != self.my_team
            and self._hunt(game, ball_carrier, floor=0.5, need_block=False)
        ):
            self.piece_stats["hunt"] += 1
            return
        if (
            self.mode in ("ballfirst", "press", "balloff", "poke", "genpass", "gateboth", "defsoft")
            and scripted
            and scripted[0].action_type == ActionType.START_BLOCK
            and self._lob(game, ball_carrier, floor=0.5)
        ):
            self.piece_stats["lob"] += 1
            return
        if self._keep_scripted(scripted, ball_carrier):
            self.piece_stats["scripted"] += 1
            return
        if self.mode == "midthrow" and self._throw(game, ball_carrier):
            self.piece_stats["throw"] += 1
            return
        if self.mode == "scoop" and self._scoop(game, ball_carrier, scripted):
            self.piece_stats["scoop"] += 1
            return
        if self.mode == "hunt" and self._hunt(game, ball_carrier):
            self.piece_stats["hunt"] += 1
            return
        if self.mode in ("foul", "both") and self._foul(game, ball_carrier):
            self.piece_stats["foul"] += 1
            return
        if self.mode in ("late", "open", "early", "push", "throw", "scoop", "endthrow", "midthrow", "hunt", "loose", "lob", "offopen", "ballfirst", "press", "balloff", "poke", "gateboth", "defsoft", "both") and self._late(game, ball_carrier):
            self.piece_stats["late"] += 1
            return
        self.actions = scripted
        if not self._scripted_ends():
            self.piece_stats["scripted"] += 1
            return
        self.actions = []
        if self.mode == "endthrow" and self._throw(game, ball_carrier):
            self.piece_stats["throw"] += 1
            return
        if self.mode == "poke" and self._poke(game):
            self.piece_stats["foul"] += 1
            return
        if self.mode == "genpass":
            if self._formation_gen(game):
                self.piece_stats["formation"] += 1
                return
            self.actions = [Action(ActionType.END_TURN)]
            self.piece_stats["ended"] += 1
            return
        if self.mode == "defsoft" and self._formation_split(game):
            self.piece_stats["formation"] += 1
            return
        if self.mode in ("offopen", "balloff", "poke"):
            if is_offense_drive(game, self.my_team) and self._formation_open(game):
                self.piece_stats["formation"] += 1
                return
        elif self.mode in ("open", "form", "push", "throw", "scoop", "endthrow", "midthrow", "hunt", "loose", "lob", "ballfirst", "press") and self._formation_open(game):
            self.piece_stats["formation"] += 1
            return
        if self._formation_step(game):
            self.piece_stats["formation"] += 1
            return
        self.actions = [Action(ActionType.END_TURN)]
        self.piece_stats["ended"] += 1

    def _keep_scripted(self, actions, carrier) -> bool:
        if not actions:
            return False
        first = actions[0]
        if first.action_type in (
            ActionType.START_BLOCK,
            ActionType.START_BLITZ,
            ActionType.START_HANDOFF,
            ActionType.START_PASS,
        ):
            return True
        return (
            first.action_type == ActionType.START_MOVE
            and carrier is not None
            and first.player is carrier
        )

    def _scripted_ends(self) -> bool:
        return (
            len(self.actions) == 1
            and self.actions[0].action_type == ActionType.END_TURN
        )

    def _late(self, game, carrier) -> bool:
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or carrier.state.used
            or not carrier.state.up
        ):
            self.piece_stats["late_no_ball"] += 1
            return False
        others = 0
        for player in self.my_team.players:
            if player is carrier:
                continue
            if player.position is not None and not player.state.used and player.state.up:
                others += 1
        if others not in self._floors():
            self.piece_stats["late_crowd"] += 1
            return False
        floor = self._floors()[others]
        start = Action(ActionType.START_MOVE, player=carrier)
        if not game._is_action_allowed(start):
            return False
        end_x = int(game.get_opp_endzone_x(self.my_team))
        here = abs(int(carrier.position.x) - end_x)
        best = None
        best_key = None
        try:
            paths = pf.get_all_paths(game, carrier, allow_team_reroll=True)
        except Exception:
            return False
        for path in paths:
            if path is None or len(path.steps) < 2 or float(path.prob) < floor:
                continue
            dest = path.get_last_step()
            if dest is None or game.get_player_at(dest) not in (None, carrier):
                continue
            gain = here - abs(int(dest.x) - end_x)
            if gain < 1:
                continue
            key = (float(path.prob), gain)
            if best_key is None or key > best_key:
                best_key = key
                best = path
        if best is None:
            self.piece_stats["late_no_path"] += 1
            return False
        self.actions = [start, *path_to_move_actions(game, carrier, best, do_assertions=False)]
        return True

    def _floors(self) -> dict[int, float]:
        if self.mode in ("early", "push"):
            return {0: 0.5, 1: 0.67, 2: 0.83, 3: 0.9, 4: 0.94}
        return {0: 0.5, 1: 0.67, 2: 0.83}

    def _formation_split(self, game) -> bool:
        if is_offense_drive(game, self.my_team):
            return self._formation_open(game)
        previous_only = self.OFFENSE_ONLY
        previous_gate = self.GATE_DELTA
        self.OFFENSE_ONLY = False
        self.GATE_DELTA = 0.0
        try:
            return self._formation_step(game)
        finally:
            self.OFFENSE_ONLY = previous_only
            self.GATE_DELTA = previous_gate

    def _formation_gen(self, game) -> bool:
        from mag_bb.agents.formation_gen import FormationGenBot

        self.MIN_PATH_PROB = FormationGenBot.MIN_PATH_PROB
        self.EXEC_PATH_PROB = FormationGenBot.EXEC_PATH_PROB
        self.MAX_AVG_DIST = FormationGenBot.MAX_AVG_DIST
        self.TOP_K = FormationGenBot.TOP_K
        self.SCORE_MARGIN = FormationGenBot.SCORE_MARGIN
        if not hasattr(type(self), "AGG_FILTER_STATS"):
            type(self).AGG_FILTER_STATS = None
            type(self).LAST_FILTER_STATS = None
        return FormationGenBot._formation_step(self, game)

    def _formation_open(self, game) -> bool:
        offense = is_offense_drive(game, self.my_team)
        _formation, assignment, _score = pick_best_formation_jepa(
            game,
            self.my_team,
            offense=offense,
            scorer=self._scorer,
            top_k=3,
            delta_override=0.02,
            pick_mode="tie_break",
            blend_weight=0.75,
        )
        if not assignment:
            return False
        self._formation_targets = assignment
        return queue_formation_moves(
            game,
            self.my_team,
            assignment,
            self.actions,
            path_to_moves=path_to_move_actions,
            max_moves=1,
            min_path_prob=0.33,
        )

    def _throw(self, game, carrier) -> bool:
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
            or not game.is_handoff_available()
        ):
            return False
        start = Action(ActionType.START_HANDOFF, player=carrier)
        if not game._is_action_allowed(start):
            return False
        here = int(game.get_distance_to_endzone(carrier))
        best = None
        best_gain = 1
        for player in self.my_team.players:
            if (
                player is carrier
                or player.position is None
                or player.state.used
                or not player.state.up
                or game.num_tackle_zones_in(player) > 0
            ):
                continue
            gain = here - int(game.get_distance_to_endzone(player))
            if gain < 2 or gain < best_gain:
                continue
            try:
                path = pf.get_safest_path(game, carrier, player.position, allow_team_reroll=True)
                catch = game.get_catch_prob(
                    player, handoff=True, allow_catch_reroll=True, allow_team_reroll=True
                )
            except Exception:
                continue
            if path is None or float(path.prob) < 0.5 or float(catch) < 0.5:
                continue
            best = path
            best_gain = gain
        if best is None:
            return False
        self.actions = [start, *path_to_move_actions(game, carrier, best, do_assertions=False)]
        return True

    def _scoop(self, game, carrier, scripted) -> bool:
        if carrier is not None or not game.is_blitz_available():
            return False
        ball = game.get_ball_position()
        if ball is None:
            return False
        if scripted and scripted[0].action_type == ActionType.START_MOVE:
            return False
        best = None
        for blitzer in self.my_team.players:
            if (
                blitzer.position is None
                or blitzer.state.used
                or not blitzer.state.up
                or game.num_tackle_zones_in(blitzer) > 0
                or not blitzer.has_skill(Skill.BLOCK)
            ):
                continue
            start = Action(ActionType.START_BLITZ, player=blitzer)
            if not game._is_action_allowed(start):
                continue
            try:
                paths = pf.get_all_paths(game, blitzer, blitz=True)
            except Exception:
                continue
            for path in paths:
                if path is None or len(path.steps) < 2 or float(path.prob) < 0.5:
                    continue
                defender = game.get_player_at(path.get_last_step())
                if defender is None or defender.team == self.my_team or not defender.state.up:
                    continue
                near = defender.position.distance(ball)
                frm = path.steps[-2]
                p_self, p_opp, p_fumble_self, p_fumble_opp = game.get_blitz_probs(blitzer, frm, defender)
                score = float(path.prob) * (1 - p_self) + float(path.prob) * p_opp + p_fumble_opp * float(path.prob) - p_fumble_self
                if score < 0.75:
                    continue
                key = (score, -near)
                if best is not None and key <= best[0]:
                    continue
                best = (key, start, blitzer, path)
        if best is None:
            return False
        start, blitzer, path = best[1], best[2], best[3]
        self.actions = [start, *path_to_move_actions(game, blitzer, path, do_assertions=False)]
        return True

    def _hunt(self, game, carrier, floor: float = 0.9, need_block: bool = True) -> bool:
        if (
            carrier is None
            or carrier.team == self.my_team
            or carrier.position is None
            or not carrier.state.up
            or not game.is_blitz_available()
        ):
            return False
        best = None
        best_score = floor
        for blitzer in self.my_team.players:
            if (
                blitzer.position is None
                or blitzer.state.used
                or not blitzer.state.up
                or game.num_tackle_zones_in(blitzer) > 0
                or (need_block and not blitzer.has_skill(Skill.BLOCK))
            ):
                continue
            start = Action(ActionType.START_BLITZ, player=blitzer)
            if not game._is_action_allowed(start):
                continue
            try:
                paths = pf.get_all_paths(game, blitzer, blitz=True)
            except Exception:
                continue
            for path in paths:
                if path is None or len(path.steps) < 2 or float(path.prob) < 0.5:
                    continue
                if game.get_player_at(path.get_last_step()) is not carrier:
                    continue
                frm = path.steps[-2]
                p_self, p_opp, p_fumble_self, p_fumble_opp = game.get_blitz_probs(blitzer, frm, carrier)
                score = (
                    float(path.prob) * (1 - p_self)
                    + float(path.prob) * p_opp
                    + p_fumble_opp * float(path.prob)
                    - p_fumble_self
                )
                if score < best_score:
                    continue
                best_score = score
                best = (start, blitzer, path)
        if best is None:
            return False
        start, blitzer, path = best
        self.actions = [start, *path_to_move_actions(game, blitzer, path, do_assertions=False)]
        return True

    def _open_pickup(self, game, ball) -> bool:
        for player in self.my_team.players:
            if (
                player.position is None
                or player.state.used
                or not player.state.up
                or player.position.distance(ball) > player.get_ma() + 2
            ):
                continue
            try:
                path = pf.get_safest_path(game, player, ball)
            except Exception:
                continue
            if path is not None and float(path.prob) >= 0.5:
                return True
        return False

    def _loose(self, game, carrier, scripted) -> bool:
        if carrier is not None or not game.is_blitz_available():
            return False
        if scripted and scripted[0].action_type == ActionType.START_BLITZ:
            self.piece_stats["loose_blitz"] += 1
            return False
        ball = game.get_ball_position()
        if ball is None:
            return False
        if scripted and scripted[0].action_type == ActionType.START_MOVE:
            mover = scripted[0].player
            if mover is not None and mover.position is not None:
                try:
                    pickup = pf.get_safest_path(game, mover, ball)
                except Exception:
                    pickup = None
                if pickup is not None and float(pickup.prob) >= 0.67:
                    self.piece_stats["loose_pickup"] += 1
                    return False
        best = None
        for blitzer in self.my_team.players:
            if (
                blitzer.position is None
                or blitzer.state.used
                or not blitzer.state.up
                or not blitzer.has_skill(Skill.BLOCK)
            ):
                continue
            start = Action(ActionType.START_BLITZ, player=blitzer)
            if not game._is_action_allowed(start):
                continue
            try:
                paths = pf.get_all_paths(game, blitzer, blitz=True)
            except Exception:
                continue
            for path in paths:
                if path is None or len(path.steps) < 2 or float(path.prob) < 0.67:
                    continue
                defender = game.get_player_at(path.get_last_step())
                if defender is None or defender.team == self.my_team or not defender.state.up:
                    continue
                near = defender.position.distance(ball)
                frm = path.steps[-2]
                p_self, p_opp, p_fumble_self, p_fumble_opp = game.get_blitz_probs(blitzer, frm, defender)
                score = (
                    float(path.prob) * (1 - p_self)
                    + float(path.prob) * p_opp
                    + p_fumble_opp * float(path.prob)
                    - p_fumble_self
                )
                if score < 0.5:
                    continue
                key = (-near, score)
                if best is not None and key <= best[0]:
                    continue
                best = (key, start, blitzer, path)
        if best is None:
            self.piece_stats["loose_none"] += 1
            return False
        _, start, blitzer, path = best
        self.actions = [start, *path_to_move_actions(game, blitzer, path, do_assertions=False)]
        return True

    def _lob_ok(self, scripted) -> bool:
        if not scripted:
            return True
        return scripted[0].action_type not in (
            ActionType.START_BLOCK,
            ActionType.START_BLITZ,
            ActionType.START_HANDOFF,
            ActionType.START_PASS,
        )

    def _lob(self, game, carrier, floor: float = 0.5) -> bool:
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
            or not game.is_pass_available()
        ):
            self.piece_stats["lob_ball"] += 1
            return False
        turn = (game.state.half, game.state.round)
        if self._lob_turn == turn:
            return False
        start = Action(ActionType.START_PASS, player=carrier)
        if not game._is_action_allowed(start):
            self.piece_stats["lob_ball"] += 1
            return False
        piece = game.get_ball_at(carrier.position)
        if piece is None:
            self.piece_stats["lob_ball"] += 1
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
            if combined > float(self.piece_stats["lob_best"]):
                self.piece_stats["lob_best"] = round(combined, 3)
            if combined < floor:
                continue
            key = (combined, progress)
            if best_key is None or key > best_key:
                best_key = key
                best = mate
        if best is None:
            self.piece_stats["lob_none"] += 1
            return False
        self.actions = [start, Action(ActionType.PASS, position=best.position)]
        self._lob_turn = turn
        return True

    def _poke(self, game) -> bool:
        if not game.is_foul_available():
            return False
        best = None
        best_key = None
        for player in self.my_team.players:
            if (
                player.position is None
                or player.state.used
                or not player.state.up
                or game.num_tackle_zones_in(player) > 0
            ):
                continue
            start = Action(ActionType.START_FOUL, player=player)
            if not game._is_action_allowed(start):
                continue
            try:
                paths = Pathfinder(game, player, can_foul=True).get_paths()
            except Exception:
                continue
            for path in paths:
                if path is None or path.foul_roll is None or int(path.foul_roll) > 8:
                    continue
                if float(path.prob) < 0.8:
                    continue
                target = game.get_player_at(path.get_last_step())
                if target is None or target.team == self.my_team or target.state.up:
                    continue
                key = (-int(path.foul_roll), float(path.prob))
                if best_key is None or key > best_key:
                    best_key = key
                    best = (start, player, path)
        if best is None:
            return False
        start, player, path = best
        self.actions = [start, *path_to_move_actions(game, player, path, do_assertions=False)]
        return True

    def _foul(self, game, carrier) -> bool:
        if carrier is None or carrier.team == self.my_team or not game.is_foul_available():
            self.piece_stats["foul_no_chance"] += 1
            return False
        best = None
        best_key = None
        for player in self.my_team.players:
            if (
                player.position is None
                or player.state.used
                or not player.state.up
                or game.num_tackle_zones_in(player) > 0
            ):
                continue
            start = Action(ActionType.START_FOUL, player=player)
            if not game._is_action_allowed(start):
                continue
            try:
                paths = Pathfinder(game, player, can_foul=True).get_paths()
            except Exception:
                continue
            for path in paths:
                if path is None or path.foul_roll is None or int(path.foul_roll) > 9:
                    continue
                if float(path.prob) < 0.67:
                    continue
                target = game.get_player_at(path.get_last_step())
                if target is None or target.team == self.my_team or target.state.up:
                    continue
                key = (-int(path.foul_roll), float(path.prob))
                if best_key is None or key > best_key:
                    best_key = key
                    best = (start, player, path)
        if best is None:
            self.piece_stats["foul_no_target"] += 1
            return False
        start, player, path = best
        self.actions = [start, *path_to_move_actions(game, player, path, do_assertions=False)]
        return True
