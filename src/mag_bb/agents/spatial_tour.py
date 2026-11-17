"""Tour na spatial JEPA. Pin formation-jepa-tour i CHECKPOINT_SCRIPTED zostają.

Formacja wchodzi, gdy odczyt kolumny piłki na pełnej planszy jest bliżej
endzone niż stanie w miejscu. Ten sam odczyt wyprowadza nosiciela ze strefy,
gdy plan nie rusza piłki.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from botbowl import Action, ActionType
from botbowl.ai.env import BotBowlEnv
import botbowl.core.pathfinding as pf

from mag_bb.agents.formation_baseline import _path_to_move_actions
from mag_bb.agents.formation_jepa_tour import FormationJepaTourBot, _scripted_handles_ball
from mag_bb.agents.formations import is_offense_drive
from mag_bb.agents.jepa_scorer import (
    _layer_indices,
    _own_player_layer_index,
    _xy,
    apply_ball_proxy,
    build_formation_proxy_spatial,
)
from mag_bb.competition import competition_conf
from mag_bb.jepa.obs import observation_from_game
from mag_bb.jepa.spatial import SpatialJEPA, load_spatial
from mag_bb.jepa.checkpoint import resolve_jepa_checkpoint

from botbowl.core.game import Game
from botbowl.core.model import Player, Square, Team


class SpatialFormationScorer:
    def __init__(self, model: SpatialJEPA, *, score_from: str, device: torch.device):
        self.model = model
        self.score_from = score_from
        self.device = device
        self.env = BotBowlEnv(env_conf=competition_conf())
        self._own_layer = _own_player_layer_index(self.env)
        self._layers = _layer_indices(self.env)

    @classmethod
    def from_checkpoint(cls, path: Path | str) -> SpatialFormationScorer:
        device = torch.device("cpu")
        model, ckpt = load_spatial(path, device=device)
        score_from = str(ckpt.get("score_from") or "now")
        return cls(model, score_from=score_from, device=device)

    def _column(self, spatial: np.ndarray, non_spatial: np.ndarray) -> float:
        sp = torch.from_numpy(np.ascontiguousarray(spatial)).unsqueeze(0).to(self.device)
        nsp = torch.from_numpy(np.ascontiguousarray(non_spatial)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if self.score_from == "future":
                col = self.model.ball_future(sp, nsp)
            else:
                col = self.model.ball_now(sp, nsp)
        return float(col.squeeze().item())

    @torch.no_grad()
    def score_delta(
        self,
        game: Game,
        team: Team,
        assignment: dict[Player, Square],
        steps: int = 3,
        **_ignored,
    ) -> float:
        if not assignment:
            return float("-inf")
        obs = observation_from_game(self.env, game)
        if obs is None:
            return float("-inf")
        spatial, non_spatial = obs
        flip = bool(self.env.away_team_active())
        width = int(spatial.shape[2])
        end_game = int(game.get_opp_endzone_x(team))
        end_x, _end_y = _xy(end_game, 0, flip=flip, width=width)
        direction = 1.0 if end_x >= width / 2 else -1.0

        noop = {p: p.position for p in assignment if p.position is not None}
        spatial_noop = build_formation_proxy_spatial(
            spatial, game, team, noop, layer_idx=self._own_layer, flip=flip, steps=0,
        )
        spatial_form = build_formation_proxy_spatial(
            spatial, game, team, assignment, layer_idx=self._own_layer, flip=flip, steps=steps,
        )
        apply_ball_proxy(
            spatial_form, game, assignment, layers=self._layers, flip=flip,
            steps=steps, move_ball=True, down_at=None,
        )
        moved = self._column(spatial_form, non_spatial)
        stayed = self._column(spatial_noop, non_spatial)
        return direction * (moved - stayed)


class SpatialTourBot(FormationJepaTourBot):
    """Plan scripted. Ścieżka nosiciela przy końcu tury albo wyjście ze strefy."""

    SPATIAL_CKPT: str | None = None
    GATE_DELTA = 0.5

    def __init__(self, name: str | None = None):
        super().__init__(name)
        if not self.SPATIAL_CKPT:
            raise RuntimeError("SpatialTourBot bez SPATIAL_CKPT")
        self._scorer = SpatialFormationScorer.from_checkpoint(self.SPATIAL_CKPT)
        self.ball_stats["path_calls"] = 0
        self.ball_stats["path_taken"] = 0
        self.ball_stats["path_none"] = 0
        self.ball_stats["path_best"] = 0.0
        self.ball_stats["path_mark_calls"] = 0
        self.ball_stats["path_mark_taken"] = 0
        self.ball_stats["path_mark_none"] = 0

    def _make_plan(self, game: Game, ball_carrier):
        super()._make_plan(game, ball_carrier)
        if self._carrier_path(game, ball_carrier):
            return
        self._marked_escape(game, ball_carrier)

    def _carrier_ready(self, game: Game, carrier) -> bool:
        offense = is_offense_drive(game, self.my_team)
        if not self._situation_ok(game, offense=offense):
            return False
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
        ):
            return False
        return game._is_action_allowed(Action(ActionType.START_MOVE, player=carrier))

    def _pick_path(self, game: Game, carrier, *, fewer_zones: bool):
        here = game.num_tackle_zones_in(carrier) if fewer_zones else 0
        best = None
        best_gain = float(self.GATE_DELTA)
        by_dest: dict[tuple[int, int], object] = {}
        for path in pf.get_all_paths(game, carrier):
            if path is None or len(path.steps) < 2 or float(path.prob) < self.MIN_PATH_PROB:
                continue
            if path.handoff_roll is not None or path.block_dice is not None or path.foul_roll is not None:
                continue
            dest = path.get_last_step()
            if dest is None or game.get_player_at(dest) not in (None, carrier):
                continue
            if fewer_zones and game.num_tackle_zones_at(carrier, dest) >= here:
                continue
            key = (int(dest.x), int(dest.y))
            prev = by_dest.get(key)
            if prev is None or float(path.prob) > float(prev.prob):
                by_dest[key] = path
        for path in by_dest.values():
            gain = self._scorer.score_delta(
                game, self.my_team, {carrier: path.get_last_step()}, steps=99,
            )
            if gain > self.ball_stats["path_best"]:
                self.ball_stats["path_best"] = float(gain)
            if gain > best_gain:
                best_gain = gain
                best = path
        return best

    def _take_path(self, game: Game, carrier, path) -> None:
        start = Action(ActionType.START_MOVE, player=carrier)
        self.actions = [start, *_path_to_move_actions()(game, carrier, path)]

    def _carrier_path(self, game: Game, ball_carrier) -> bool:
        """Jedna ścieżka nosiciela, gdy scripted zostawił sam END_TURN."""
        actions = self.actions
        if len(actions) != 1 or actions[0].action_type != ActionType.END_TURN:
            return False
        if not self._carrier_ready(game, ball_carrier):
            return False
        self.ball_stats["path_calls"] += 1
        best = self._pick_path(game, ball_carrier, fewer_zones=False)
        if best is None:
            self.ball_stats["path_none"] += 1
            return False
        self._take_path(game, ball_carrier, best)
        self.ball_stats["path_taken"] += 1
        return True

    def _block_hits_marker(self, game: Game, carrier) -> bool:
        actions = self.actions
        if len(actions) < 2 or actions[0].action_type != ActionType.START_BLOCK:
            return False
        square = actions[1].position
        if square is None or carrier is None or carrier.position is None:
            return False
        target = game.get_player_at(square)
        if target is None:
            return False
        return target in game.get_adjacent_opponents(carrier, down=False)

    def _marked_escape(self, game: Game, ball_carrier) -> bool:
        """Wyjście ze strefy. Blok w znacznika zostaje."""
        if _scripted_handles_ball(self.actions, ball_carrier):
            return False
        if self._block_hits_marker(game, ball_carrier):
            return False
        if not self._carrier_ready(game, ball_carrier):
            return False
        if game.num_tackle_zones_in(ball_carrier) <= 0:
            return False
        self.ball_stats["path_mark_calls"] += 1
        best = self._pick_path(game, ball_carrier, fewer_zones=True)
        if best is None:
            self.ball_stats["path_mark_none"] += 1
            return False
        self._take_path(game, ball_carrier, best)
        self.ball_stats["path_mark_taken"] += 1
        return True


def make_spatial_bot(bot_id: str, checkpoint: Path | str) -> SpatialTourBot:
    """Nie rejestruje bota jako pin. CHECKPOINT klasy zostaje przy v1, żeby __init__ pina wstał."""
    from mag_bb.bots.loaders import load_formation_jepa_tour

    load_formation_jepa_tour()
    ckpt = Path(checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    resolve_jepa_checkpoint(None, pin="scripted")
    variant = type(
        "Spatial_" + "".join(ch if ch.isalnum() else "_" for ch in bot_id),
        (SpatialTourBot,),
        {"BOT_ID": bot_id, "SPATIAL_CKPT": str(ckpt)},
    )
    return variant()
