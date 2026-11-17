"""Agent, który wycenia legalne akcje funkcjami silnika.

Bezpieczne akcje idą pierwsze. Ostatnia akcja tury bierze najwyższą wartość,
także punkt, podanie i blitz poniżej progów scripted. Bez kopii stanu.
"""
from __future__ import annotations

import sys
from pathlib import Path

import botbowl
import botbowl.core.pathfinding as pf
from botbowl import Action, ActionType

_MIMIC = Path(__file__).resolve().parents[3] / "external" / "mimicbot-src" / "mimicbot"
if str(_MIMIC) not in sys.path:
    sys.path.insert(0, str(_MIMIC))

from scripted_bot import ScriptedBot, path_to_move_actions  # noqa: E402

PITCH = 13
SAFE_TURNOVER = 0.06
OPEN_PATH = 0.9
MIN_RISK = 0.33


class _Cand:
    def __init__(self, kind: str, ball: bool, value: float, p_turn: float, actions: list):
        self.kind = kind
        self.ball = ball
        self.value = value
        self.p_turn = p_turn
        self.actions = actions

    def key(self) -> tuple[float, int]:
        return (self.value, 1 if self.ball else 0)


class ProbEvBot(ScriptedBot):
    BOT_ID = "prob-ev"

    def __init__(self, name: str):
        super().__init__(name)
        self.ball_stats = {
            "ev_score": 0,
            "ev_pass": 0,
            "ev_move": 0,
            "ev_blitz": 0,
            "ev_safe": 0,
            "ev_risky": 0,
        }

    @staticmethod
    def register_bot() -> None:
        names = [b.lower() for b in botbowl.list_bots()]
        if ProbEvBot.BOT_ID.lower() not in names:
            botbowl.register_bot(ProbEvBot.BOT_ID, ProbEvBot)

    def _make_plan(self, game, ball_carrier):
        if self._stand_up(game):
            return
        cands = []
        cands.extend(self._score_cands(game, ball_carrier))
        cands.extend(self._pass_cands(game, ball_carrier))
        cands.extend(self._move_cands(game, ball_carrier))
        cands.extend(self._pickup_cands(game))
        cands.extend(self._blitz_cands(game, ball_carrier))
        cands.extend(self._block_cands(game))
        cands.extend(self._open_cands(game, ball_carrier))
        chosen, risky = self._select(game, cands)
        if chosen is None:
            self.actions = [Action(ActionType.END_TURN)]
            return
        self.actions = list(chosen.actions)
        stat = {
            "score": "ev_score",
            "pass": "ev_pass",
            "move": "ev_move",
            "blitz": "ev_blitz",
        }.get(chosen.kind, "ev_safe")
        self.ball_stats[stat] += 1
        if risky:
            self.ball_stats["ev_risky"] += 1

    def _select(self, game, cands: list[_Cand]) -> tuple[_Cand | None, bool]:
        safe = [c for c in cands if c.p_turn < SAFE_TURNOVER and c.value > 0]
        if safe:
            return max(safe, key=lambda c: c.key()), False
        unused = self._unused(game)
        open_paths = [c for c in cands if c.kind == "open" and c.value > 0]
        if unused and open_paths:
            return max(open_paths, key=lambda c: c.key()), False
        risky = [c for c in cands if c.kind != "open" and c.value > 0]
        if risky:
            return max(risky, key=lambda c: c.key()), True
        return None, False

    def _unused(self, game) -> bool:
        for player in self.my_team.players:
            if player.position is not None and player.state.up and not player.state.used:
                return True
        return False

    def _stand_up(self, game) -> bool:
        for player in self.my_team.players:
            if player.position is None or player.state.up or player.state.stunned or player.state.used:
                continue
            if game.num_tackle_zones_in(player) <= 0:
                continue
            start = Action(ActionType.START_MOVE, player=player)
            if not game._is_action_allowed(start):
                continue
            self.actions = [start, Action(ActionType.STAND_UP)]
            self.ball_stats["ev_safe"] += 1
            return True
        return False

    def _score_cands(self, game, carrier) -> list[_Cand]:
        if not self._our_carrier(carrier):
            return []
        path = pf.get_safest_path_to_endzone(game, carrier, allow_team_reroll=True)
        if path is None or float(path.prob) <= 0:
            return []
        actions = self._move_actions(game, carrier, path, ActionType.START_MOVE)
        if actions is None:
            return []
        prob = float(path.prob)
        return [_Cand("score", True, prob * PITCH, 1.0 - prob, actions)]

    def _pass_cands(self, game, carrier) -> list[_Cand]:
        if not self._our_carrier(carrier) or not game.is_pass_available():
            return []
        piece = game.get_ball_at(carrier.position)
        if piece is None:
            return []
        out = []
        direct = self._pass_choice(game, carrier, piece, 1.0, None)
        if direct is not None:
            out.append(direct)
        if game.num_tackle_zones_in(carrier) <= 0:
            return out
        here_tz = game.num_tackle_zones_in(carrier)
        origin = game.get_square(carrier.position.x, carrier.position.y)
        seen: set[tuple[int, int]] = set()
        try:
            paths = pf.get_all_paths(game, carrier, allow_team_reroll=True)
        except Exception:
            return out
        for path in paths:
            if path is None or len(path.steps) < 2 or float(path.prob) < MIN_RISK:
                continue
            dest = path.get_last_step()
            if dest is None or (dest.x, dest.y) in seen:
                continue
            if game.get_player_at(dest) not in (None, carrier):
                continue
            if game.num_tackle_zones_at(carrier, dest) >= here_tz:
                continue
            seen.add((dest.x, dest.y))
            try:
                game.move(carrier, dest)
                target = self._best_pass(game, carrier, game.get_ball_at(dest), float(path.prob))
            finally:
                game.move(carrier, origin)
            if target is None:
                continue
            actions = self._move_actions(game, carrier, path, ActionType.START_PASS)
            if actions is None:
                continue
            actions.append(Action(ActionType.PASS, position=target[0].position))
            out.append(_Cand("pass", True, target[1], 1.0 - target[2], actions))
        return out

    def _pass_choice(self, game, carrier, piece, path_prob: float, path) -> _Cand | None:
        target = self._best_pass(game, carrier, piece, path_prob)
        if target is None:
            return None
        mate, value, combined = target
        start = Action(ActionType.START_PASS, player=carrier)
        if not game._is_action_allowed(start):
            return None
        actions = [start, Action(ActionType.PASS, position=mate.position)]
        return _Cand("pass", True, value, 1.0 - combined, actions)

    def _best_pass(self, game, carrier, piece, path_prob: float):
        if piece is None:
            return None
        end_x = game.get_opp_endzone_x(self.my_team)
        here = abs(carrier.position.x - end_x)
        try:
            legal = {(sq.x, sq.y) for sq in game.get_pass_distances(carrier, piece)[0]}
        except Exception:
            return None
        best = None
        best_key = None
        for mate in self.my_team.players:
            if mate is carrier or mate.position is None or not mate.state.up or not mate.can_catch():
                continue
            if (mate.position.x, mate.position.y) not in legal:
                continue
            progress = here - abs(mate.position.x - end_x)
            if progress < 1:
                continue
            combined = float(game.get_pass_prob(carrier, piece, mate.position, allow_pass_reroll=True, allow_team_reroll=True))
            combined *= float(game.get_catch_prob(mate, accurate=True, allow_catch_reroll=True, allow_team_reroll=False))
            combined *= path_prob
            if combined <= 0:
                continue
            key = (combined * progress, progress)
            if best_key is None or key > best_key:
                best_key = key
                best = mate
                best_combined = combined
        if best is None:
            return None
        return best, best_key[0], best_combined

    def _move_cands(self, game, carrier) -> list[_Cand]:
        if not self._our_carrier(carrier):
            return []
        end_x = game.get_opp_endzone_x(self.my_team)
        here = abs(carrier.position.x - end_x)
        best = None
        best_key = None
        try:
            paths = pf.get_all_paths(game, carrier, allow_team_reroll=True)
        except Exception:
            return []
        for path in paths:
            if path is None or len(path.steps) < 2 or float(path.prob) < MIN_RISK:
                continue
            dest = path.get_last_step()
            if dest is None or game.get_player_at(dest) not in (None, carrier):
                continue
            yards = here - abs(dest.x - end_x)
            if yards < 1:
                continue
            prob = float(path.prob)
            key = (prob * yards, yards)
            if best_key is None or key > best_key:
                best_key = key
                best = path
                best_prob = prob
        if best is None:
            return []
        actions = self._move_actions(game, carrier, best, ActionType.START_MOVE)
        if actions is None:
            return []
        return [_Cand("move", True, best_key[0], 1.0 - best_prob, actions)]

    def _pickup_cands(self, game) -> list[_Cand]:
        if game.get_ball_carrier() is not None or game.get_ball_position() is None:
            return []
        ball = game.get_ball_position()
        best = None
        best_key = None
        for player in self.my_team.players:
            if player.position is None or not player.state.up or player.state.used:
                continue
            if player.position.distance(ball) > player.get_ma() + 2:
                continue
            path = pf.get_safest_path(game, player, ball, allow_team_reroll=True)
            if path is None or float(path.prob) < MIN_RISK:
                continue
            prob = float(path.prob)
            if best_key is None or prob > best_key:
                best_key = prob
                best = (player, path, prob)
        if best is None:
            return []
        player, path, prob = best
        actions = self._move_actions(game, player, path, ActionType.START_MOVE)
        if actions is None:
            return []
        return [_Cand("move", True, prob * PITCH, 1.0 - prob, actions)]

    def _blitz_cands(self, game, carrier) -> list[_Cand]:
        if carrier is None or carrier.team == self.my_team or carrier.position is None or not carrier.state.up:
            return []
        if not game.is_blitz_available():
            return []
        our_ball = False
        best = None
        best_key = None
        for player in self.my_team.players:
            if player.position is None or not player.state.up or player.state.used:
                continue
            start = Action(ActionType.START_BLITZ, player=player)
            if not game._is_action_allowed(start):
                continue
            try:
                paths = pf.get_all_paths(game, player, blitz=True)
            except Exception:
                continue
            for path in paths:
                if path is None or path.block_dice is None or len(path.steps) < 2:
                    continue
                if float(path.prob) < MIN_RISK:
                    continue
                defender = game.get_player_at(path.get_last_step())
                if defender is None or defender.team != carrier.team or not defender.state.up:
                    continue
                if defender is not carrier and defender.position.distance(carrier.position) != 1:
                    continue
                from_sq = path.steps[-2]
                p_self, p_opp, _, _ = game.get_blitz_probs(player, from_sq, defender)
                prob = float(path.prob)
                value = prob * float(p_opp)
                if our_ball:
                    value -= prob * float(p_self)
                p_turn = 1.0 - prob * (1.0 - float(p_self))
                key = (value, 1 if defender is carrier else 0, prob)
                if value <= 0 or best_key is None or key > best_key:
                    if value <= 0:
                        continue
                    best_key = key
                    best = (player, path, value, p_turn, start)
        if best is None:
            return []
        player, path, value, p_turn, start = best
        actions = self._move_actions(game, player, path, ActionType.START_BLITZ)
        if actions is None:
            return []
        return [_Cand("blitz", True, value, p_turn, actions)]

    def _block_cands(self, game) -> list[_Cand]:
        attacker, defender, p_self_up, p_opp, fumble_self, _fumble_opp = self._get_safest_block(game)
        if attacker is None or defender is None or p_self_up is None:
            return []
        if p_self_up <= 0.94 or fumble_self != 0:
            return []
        action = Action(ActionType.START_BLOCK, player=attacker)
        hit = Action(ActionType.BLOCK, position=defender.position)
        if not game._is_action_allowed(action):
            return []
        return [_Cand("block", False, float(p_opp), 1.0 - float(p_self_up), [action, hit])]

    def _open_cands(self, game, carrier) -> list[_Cand]:
        end_x = game.get_opp_endzone_x(self.my_team)
        target = None
        if carrier is not None and carrier.position is not None and carrier.team != self.my_team:
            target = carrier.position
        elif game.get_ball_position() is not None:
            target = game.get_ball_position()
        best = None
        best_key = None
        for player in self.my_team.players:
            if player.position is None or not player.state.up or player.state.used:
                continue
            if carrier is not None and player is carrier:
                continue
            try:
                paths = pf.get_all_paths(game, player)
            except Exception:
                continue
            here = player.position.distance(target) if target is not None else 0
            for path in paths:
                if path is None or len(path.steps) < 2 or float(path.prob) < OPEN_PATH:
                    continue
                dest = path.get_last_step()
                if dest is None or game.get_player_at(dest) not in (None, player):
                    continue
                if target is None:
                    continue
                gain = here - dest.distance(target)
                if gain < 1:
                    continue
                prob = float(path.prob)
                key = (prob * gain, gain)
                if best_key is None or key > best_key:
                    best_key = key
                    best = (player, path, prob)
        if best is None:
            return []
        player, path, prob = best
        actions = self._move_actions(game, player, path, ActionType.START_MOVE)
        if actions is None:
            return []
        return [_Cand("open", False, best_key[0], 1.0 - prob, actions)]

    def _our_carrier(self, carrier) -> bool:
        return (
            carrier is not None
            and carrier.team == self.my_team
            and carrier.position is not None
            and carrier.state.up
            and not carrier.state.used
        )

    def _move_actions(self, game, player, path, start_type) -> list | None:
        start = Action(start_type, player=player)
        if not game._is_action_allowed(start):
            return None
        return [start, *path_to_move_actions(game, player, path)]
