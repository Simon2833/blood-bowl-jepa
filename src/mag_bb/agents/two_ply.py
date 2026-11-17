"""Dwukrokowa wycena. Sukces liczy się razem z tym, co jest po ruchu.

Oddanie piłki kosztuje punkt, gdy cel jest w strefie przeciwnika, a pół punktu,
gdy pole jest wolne. Bezpieczne akcje idą pierwsze. Ryzyko wchodzi tylko,
gdy po odjęciu tego kosztu wartość zostaje dodatnia.
Pin tour się nie zmienia.
"""
from __future__ import annotations

import botbowl
import botbowl.core.pathfinding as pf
from botbowl import Action, ActionType

from mag_bb.agents.prob_ev import MIN_RISK, PITCH, SAFE_TURNOVER, ProbEvBot, _Cand
from scripted_bot import ScriptedBot

THREAT_CONTACT = 13.0
THREAT_OPEN = 6.0


class TwoPlyBot(ProbEvBot):
    BOT_ID = "two-ply"

    def __init__(self, name: str):
        super().__init__(name)
        self.ball_stats = {
            "plans": 0,
            "ev_safe": 0,
            "ply_safe": 0,
            "ply_risky": 0,
            "ply_end": 0,
            "score": 0,
            "pass": 0,
            "move": 0,
            "blitz": 0,
            "block": 0,
            "open": 0,
            "scripted": 0,
        }

    @staticmethod
    def register_bot() -> None:
        names = [b.lower() for b in botbowl.list_bots()]
        if TwoPlyBot.BOT_ID.lower() not in names:
            botbowl.register_bot(TwoPlyBot.BOT_ID, TwoPlyBot)

    def _make_plan(self, game, ball_carrier):
        self.ball_stats["plans"] += 1
        if self._stand_up(game):
            return
        ScriptedBot._make_plan(self, game, ball_carrier)
        if self.actions and self.actions[0].action_type != ActionType.END_TURN:
            self.ball_stats["scripted"] += 1
            return
        cands: list[_Cand] = []
        cands.extend(self._score_cands(game, ball_carrier))
        cands.extend(self._pass_cands(game, ball_carrier))
        cands.extend(self._move_cands(game, ball_carrier))
        cands.extend(self._pickup_cands(game))
        cands.extend(self._blitz_cands(game, ball_carrier))
        cands.extend(self._block_cands(game))
        for cand in cands:
            cand.value = self._ply(game, cand)
        chosen = self._pick(cands)
        if chosen is None:
            self.actions = [Action(ActionType.END_TURN)]
            self.ball_stats["ply_end"] += 1
            return
        self.actions = list(chosen.actions)
        kind = chosen.kind if chosen.kind in self.ball_stats else "move"
        self.ball_stats[kind] += 1
        if chosen.p_turn < SAFE_TURNOVER:
            self.ball_stats["ply_safe"] += 1
        else:
            self.ball_stats["ply_risky"] += 1

    def _stand_up(self, game) -> bool:
        before = self.ball_stats["ev_safe"]
        stood = super()._stand_up(game)
        if stood and self.ball_stats["ev_safe"] == before:
            self.ball_stats["ev_safe"] += 1
        return stood

    def _move_cands(self, game, carrier) -> list[_Cand]:
        """Najdalszy bieg i, osobno, najpewniejszy krok do przodu."""
        if not self._our_carrier(carrier):
            return []
        end_x = game.get_opp_endzone_x(self.my_team)
        here = abs(carrier.position.x - end_x)
        best = None
        best_key = None
        safest = None
        safest_p = -1.0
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
            if prob > safest_p:
                safest_p = prob
                safest = path
            key = (prob * yards, yards)
            if best_key is None or key > best_key:
                best_key = key
                best = path
        out = []
        seen: set[tuple[int, int]] = set()
        for path in (best, safest):
            if path is None:
                continue
            dest = path.get_last_step()
            if dest is None or (dest.x, dest.y) in seen:
                continue
            actions = self._move_actions(game, carrier, path, ActionType.START_MOVE)
            if actions is None:
                continue
            seen.add((dest.x, dest.y))
            prob = float(path.prob)
            yards = here - abs(dest.x - end_x)
            out.append(_Cand("move", True, prob * yards, 1.0 - prob, actions))
        return out

    def _pick(self, cands: list[_Cand]) -> _Cand | None:
        safe = [c for c in cands if c.p_turn < SAFE_TURNOVER and c.value > 0]
        if safe:
            return max(safe, key=lambda c: c.value)
        risky = [c for c in cands if c.kind != "open" and c.value > 0]
        if risky:
            return max(risky, key=lambda c: c.value)
        return None

    def _ply(self, game, cand: _Cand) -> float:
        p_ok = max(0.0, 1.0 - float(cand.p_turn))
        if cand.kind == "blitz":
            return float(cand.value) - float(cand.p_turn) * THREAT_CONTACT
        if cand.kind == "block":
            return float(cand.value) - float(cand.p_turn) * 2.0
        player, move_dest, pass_to = _split(cand)
        if pass_to is not None:
            cont, contact = self._after_pass(game, player, move_dest, pass_to)
        elif player is not None and move_dest is not None:
            cont, contact = self._after_player(game, player, move_dest)
        else:
            return -1.0
        if cont is None:
            return -1.0
        threat = THREAT_CONTACT if contact else THREAT_OPEN
        return p_ok * cont - (1.0 - p_ok) * threat

    def _after_player(self, game, player, dest):
        if player.position is None or game.get_player_at(dest) not in (None, player):
            return None, False
        origin = game.get_square(player.position.x, player.position.y)
        try:
            game.move(player, dest)
            return self._here_value(game), game.num_tackle_zones_in(player) > 0
        finally:
            if player.position != origin:
                game.move(player, origin)

    def _after_pass(self, game, player, move_dest, pass_to):
        if player is not None and move_dest is not None and player.position is not None:
            if game.get_player_at(move_dest) not in (None, player):
                return None, False
            origin = game.get_square(player.position.x, player.position.y)
            try:
                game.move(player, move_dest)
                cont, contact = self._ball_on(game, pass_to)
                contact = contact or game.num_tackle_zones_in(player) > 0
                return cont, contact
            finally:
                if player.position != origin:
                    game.move(player, origin)
        return self._ball_on(game, pass_to)

    def _ball_on(self, game, dest):
        ball_pos = game.get_ball_position()
        if ball_pos is None or dest is None:
            return None, False
        ball = game.get_ball_at(ball_pos)
        if ball is None:
            return None, False
        origin = game.get_square(ball_pos.x, ball_pos.y)
        carried = ball.is_carried
        try:
            game.move(ball, dest)
            return self._here_value(game), False
        finally:
            if ball.position != origin:
                game.move(ball, origin)
            ball.is_carried = carried

    def _here_value(self, game) -> float:
        carrier = game.get_ball_carrier()
        if carrier is None or carrier.team != self.my_team or carrier.position is None:
            if game.get_ball_position() is not None:
                return 1.0
            return 0.0
        try:
            path = pf.get_safest_path_to_endzone(game, carrier, allow_team_reroll=True)
        except Exception:
            path = None
        score_p = float(path.prob) if path is not None else 0.0
        left = abs(carrier.position.x - game.get_opp_endzone_x(self.my_team))
        return score_p * PITCH + (PITCH - min(left, PITCH)) * 0.15


def _split(cand: _Cand):
    player = next((a.player for a in cand.actions if a.player is not None), None)
    move_dest = None
    pass_to = None
    for action in cand.actions:
        if action.action_type == ActionType.MOVE and action.position is not None:
            move_dest = action.position
        elif action.action_type == ActionType.PASS:
            pass_to = action.position
            break
        elif action.action_type in (ActionType.BLOCK, ActionType.HANDOFF, ActionType.FOUL):
            break
    return player, move_dest, pass_to
