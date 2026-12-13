"""Agent turniejowy z rolami: safety, krycie, klatka, outlety, safe moves przed kostką.

Pin formation-jepa-tour zostaje osobnym botem. Tu formacja JEPA rusza tylko graczy bez roli.
"""
from __future__ import annotations

import json
from pathlib import Path

from botbowl import Action, ActionType

from mag_bb.agents.formation_baseline import _path_to_move_actions
from mag_bb.agents.formation_jepa_tour import FormationJepaTourBot
from mag_bb.agents.role_planner import (
    Roles,
    assign_roles,
    carrier_safe_path,
    carrier_square_ok,
    certain_toward,
    classify_phase,
    opponent_reaches,
    role_variants,
)
from scripted_bot import ScriptedBot

_ROOT = Path(__file__).resolve().parents[3]
_DANGER_PT = _ROOT / "runs" / "jepa" / "danger" / "danger.pt"
_DANGER_HOLDOUT = _ROOT / "runs" / "eval" / "danger_head_holdout.json"
_COVER = ("defense", "loose_ours", "loose_theirs", "attack_pressed")


class FormationJepaRolesBot(FormationJepaTourBot):
    BOT_ID = "formation-jepa-roles"
    SAFETY = True
    MARK_THREATS = True
    OUTLETS = True
    SAFE_FIRST = True
    CARRIER_SAFE = True
    LOOSE_SECURE = True
    PRESS_LOOSE = True
    DANGER_HEAD = True

    def __init__(self, name: str | None = None):
        super().__init__(name or self.BOT_ID)
        self._roles: Roles | None = None
        self._role_key: tuple[int, int] | None = None
        self._last_holder: str | None = None
        self._danger = None
        self.role_stats = {
            "plans": 0,
            "stand": 0,
            "safety": 0,
            "marker": 0,
            "cage": 0,
            "outlet": 0,
            "press": 0,
            "ball": 0,
            "scripted": 0,
            "rejected": 0,
            "formation": 0,
            "end": 0,
            "danger_picks": 0,
            "safety_assigned": 0,
            "marker_assigned": 0,
            "cage_assigned": 0,
            "outlet_assigned": 0,
            "press_assigned": 0,
            "rej_safety": 0,
            "rej_carrier": 0,
            "rej_block": 0,
            "rej_pickup": 0,
        }
        self._load_danger()

    def _load_danger(self) -> None:
        if not self.DANGER_HEAD or not _DANGER_PT.is_file() or not _DANGER_HOLDOUT.is_file():
            return
        try:
            report = json.loads(_DANGER_HOLDOUT.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not report.get("passes"):
            return
        from mag_bb.jepa.danger_head import DangerScorer

        self._danger = DangerScorer(_DANGER_PT)

    def new_game(self, game, team):
        self._roles = None
        self._role_key = None
        self._last_holder = None
        super().new_game(game, team)

    def _flags(self) -> dict:
        return {
            "safety": self.SAFETY,
            "mark": self.MARK_THREATS,
            "outlets": self.OUTLETS,
            "press": self.PRESS_LOOSE,
            "loose_screen": self.LOOSE_SECURE,
        }

    def _active(self) -> bool:
        return any(self._flags().values()) or self.SAFE_FIRST or self.CARRIER_SAFE

    def _sync_holder(self, game) -> None:
        carrier = game.get_ball_carrier()
        if carrier is None:
            return
        self._last_holder = "us" if carrier.team == self.my_team else "them"

    def _ensure_roles(self, game) -> None:
        self._sync_holder(game)
        key = (int(game.state.half), int(self.my_team.state.turn))
        if self._roles is not None and self._role_key == key:
            return
        phase = classify_phase(game, self.my_team, self._last_holder)
        chosen = None
        if self._danger is not None and phase in _COVER:
            variants = role_variants(game, self.my_team, phase, self._flags())
            if len(variants) > 1:
                scored = []
                for roles in variants:
                    value = self._danger.score_roles(game, self.my_team, roles.to_assignment())
                    scored.append((value, roles))
                scored.sort(key=lambda row: row[0])
                chosen = scored[0][1]
                self.role_stats["danger_picks"] += 1
        if chosen is None:
            chosen = assign_roles(game, self.my_team, phase, **self._flags())
        self._roles = chosen
        self._role_key = key
        if chosen.safety is not None:
            self.role_stats["safety_assigned"] += 1
        self.role_stats["marker_assigned"] += len(chosen.markers)
        self.role_stats["cage_assigned"] += len(chosen.cage)
        self.role_stats["outlet_assigned"] += len(chosen.outlets)
        self.role_stats["press_assigned"] += len(chosen.press)

    def _queue(self, game, player, path) -> bool:
        start = Action(ActionType.START_MOVE, player=player)
        if not game._is_action_allowed(start):
            return False
        self.actions = [start, *_path_to_move_actions()(game, player, path)]
        return True

    def _stand_marked(self, game) -> bool:
        for player in self.my_team.players:
            if player.position is None or player.state.up or player.state.stunned or player.state.used:
                continue
            if game.num_tackle_zones_in(player) <= 0:
                continue
            start = Action(ActionType.START_MOVE, player=player)
            if not game._is_action_allowed(start):
                continue
            self.actions = [start, Action(ActionType.STAND_UP)]
            self.role_stats["stand"] += 1
            return True
        return False

    def _role_move(self, game) -> bool:
        roles = self._roles
        if roles is None:
            return False
        allowed = {
            "safety": self.SAFETY,
            "marker": self.MARK_THREATS,
            "cage": True,
            "outlet": self.OUTLETS,
            "press": self.PRESS_LOOSE or self.LOOSE_SECURE,
        }
        for name, player, target in roles.ordered_targets():
            if not allowed.get(name, False):
                continue
            if player.position is None or not player.state.up or player.state.used:
                continue
            if game.num_tackle_zones_in(player) > 0:
                continue
            path = certain_toward(game, player, target)
            if path is None:
                continue
            if self._queue(game, player, path):
                self.role_stats[name] += 1
                return True
        return False

    def _carrier_move(self, game, carrier) -> bool:
        if not self.CARRIER_SAFE or carrier is None or carrier.team != self.my_team:
            return False
        path = carrier_safe_path(game, self.my_team, carrier)
        if path is None:
            return False
        if self._queue(game, carrier, path):
            self.role_stats["ball"] += 1
            return True
        return False

    def _dest(self, actions):
        for action in reversed(actions):
            if action.position is not None:
                return action.position
        return None

    def _is_pickup(self, game, actions) -> bool:
        if game.get_ball_carrier() is not None or not actions:
            return False
        ball = game.get_ball_position()
        dest = self._dest(actions)
        return ball is not None and dest is not None and dest.x == ball.x and dest.y == ball.y

    def _safe_block(self, game, actions) -> bool:
        attacker = actions[0].player if actions else None
        dest = self._dest(actions)
        if attacker is None or dest is None:
            return False
        defender = game.get_player_at(dest)
        if defender is None:
            return False
        try:
            p_self, _p_opp, fum_self, _fum_opp = game.get_block_probs(attacker, defender)
        except Exception:
            return False
        return (1.0 - float(p_self)) > 0.94 and float(fum_self) == 0

    def _violates(self, game, carrier) -> bool:
        actions = self.actions
        if not actions:
            return False
        head = actions[0]
        if head.action_type == ActionType.END_TURN:
            return False
        actor = head.player
        roles = self._roles
        if self.SAFETY and roles is not None and actor is not None and actor is roles.safety:
            self.role_stats["rej_safety"] += 1
            return True
        if self._score_action(game, actions, carrier):
            return False
        if (
            self.CARRIER_SAFE
            and carrier is not None
            and actor is carrier
            and head.action_type == ActionType.START_MOVE
        ):
            dest = self._dest(actions)
            if dest is not None and dest.x != game.get_opp_endzone_x(self.my_team):
                if not carrier_square_ok(game, self.my_team, carrier, dest):
                    self.role_stats["rej_carrier"] += 1
                    return True
        phase = roles.phase if roles is not None else ""
        if phase in ("defense", "loose_theirs") and head.action_type in (
            ActionType.START_BLOCK,
            ActionType.START_BLITZ,
        ):
            if roles is not None and actor is not None and roles.is_role(actor):
                if not self._safe_block(game, actions):
                    self.role_stats["rej_block"] += 1
                    return True
        if self.LOOSE_SECURE and phase in ("loose_ours", "loose_theirs", "press") and self._is_pickup(game, actions):
            ball = game.get_ball_position()
            reaches = ball is not None and opponent_reaches(game, self.my_team, ball)
            prob = _move_prob(game, actor, ball)
            if prob is not None and prob < 0.7 and not reaches:
                self.role_stats["rej_pickup"] += 1
                return True
        return False

    def _score_action(self, game, actions, carrier) -> bool:
        if carrier is None or not actions or actions[0].player is not carrier:
            return False
        if actions[0].action_type not in (ActionType.START_MOVE, ActionType.START_HANDOFF):
            return False
        dest = self._dest(actions)
        if dest is None:
            return False
        return dest.x == game.get_opp_endzone_x(self.my_team)

    def _scripted_once(self, game, carrier, banned: set[int]) -> None:
        saved = []
        for player in self.my_team.players:
            if id(player) in banned and not player.state.used:
                saved.append(player)
                player.state.used = True
        try:
            self.actions = []
            ScriptedBot._make_plan(self, game, carrier)
        finally:
            for player in saved:
                player.state.used = False

    def _scripted_filtered(self, game, carrier) -> None:
        banned: set[int] = set()
        for _ in range(8):
            self._scripted_once(game, carrier, banned)
            if not self.actions:
                break
            if not self._violates(game, carrier):
                only_end = (
                    len(self.actions) == 1 and self.actions[0].action_type == ActionType.END_TURN
                )
                if not only_end:
                    self.role_stats["scripted"] += 1
                return
            self.role_stats["rejected"] += 1
            actor = self.actions[0].player
            if actor is None:
                break
            banned.add(id(actor))
        self.actions = [Action(ActionType.END_TURN)]

    def _formation_for_free(self, game) -> bool:
        saved = []
        ids = self._roles.player_ids() if self._roles is not None else set()
        for player in self.my_team.players:
            if id(player) in ids and not player.state.used:
                saved.append(player)
                player.state.used = True
        try:
            return super()._formation_step(game)
        finally:
            for player in saved:
                player.state.used = False

    def turn(self, game):
        action = super().turn(game)
        if action is None or game._is_action_allowed(action):
            return action
        self.actions = [Action(ActionType.END_TURN)]
        self.role_stats["rejected"] += 1
        return Action(ActionType.END_TURN)

    def _make_plan(self, game, ball_carrier):
        self.role_stats["plans"] += 1
        if not self._active():
            super()._make_plan(game, ball_carrier)
            return
        self._log_drive(game, ball_carrier)
        self._ensure_roles(game)
        if self._stand_marked(game):
            return
        phase = self._roles.phase if self._roles is not None else ""
        if self.SAFE_FIRST and self._role_move(game):
            return
        if phase in ("attack", "attack_pressed") and self._carrier_move(game, ball_carrier):
            return
        self._scripted_filtered(game, ball_carrier)
        if self.actions and self.actions[-1].action_type == ActionType.END_TURN:
            self.actions.clear()
            if self._formation_for_free(game):
                self.role_stats["formation"] += 1
                return
            self.actions = [Action(ActionType.END_TURN)]
            self.role_stats["end"] += 1


def _move_prob(game, player, square) -> float | None:
    if player is None or square is None:
        return None
    import botbowl.core.pathfinding as pf

    try:
        path = pf.get_safest_path(game, player, square)
    except Exception:
        return None
    if path is None:
        return None
    return float(path.prob)


def register_bot() -> None:
    from mag_bb.agents.formation_jepa_tour import tour_gate_defaults
    from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

    pin = tour_gate_defaults()
    FormationJepaRolesBot.register_bot(
        resolve_jepa_checkpoint(pin="scripted"),
        gate_delta=float(pin["gate_delta"]),
        min_path_prob=float(pin["min_path_prob"]),
        offense_only=bool(pin["offense_only"]),
        require_own_bc=bool(pin["require_own_bc"]),
        use_nudges=bool(pin["use_nudges"]),
        noop_gate=bool(pin.get("noop_gate", True)),
    )
