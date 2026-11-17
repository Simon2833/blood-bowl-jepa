"""Scorer formacji z JEPA — delta predykcji vs proxy ruchu formacji."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import botbowl.core.pathfinding as pf
import numpy as np
import torch
import torch.nn.functional as F
from botbowl.ai.env import BotBowlEnv
from botbowl.ai.layers import OwnPlayerLayer
from botbowl.core.model import Player, Square

from mag_bb.competition import competition_conf
from mag_bb.jepa.checkpoint import load_jepa_checkpoint
from mag_bb.jepa.model import JEPAModel
from mag_bb.jepa.obs import observation_from_game

from botbowl.core.game import Game
from botbowl.core.model import Team

# Środek horyzontów treningowych (ks=1..5) — ile kroków pathfindingu w proxy
PROXY_STEPS = 3


def _proxy_position(game: Game, player: Player, target: Square, steps: int) -> Square:
    pos = player.position
    if pos is None:
        return target
    if pos == target or steps <= 0:
        return pos
    path = pf.get_safest_path(game, player, target)
    if path is not None and len(path.steps) > 1:
        idx = min(steps, len(path.steps) - 1)
        return path.steps[idx]
    for _ in range(steps):
        if pos == target:
            break
        pos = _one_step_toward(game, pos, target)
    return pos


def _one_step_toward(game: Game, pos: Square, target: Square) -> Square:
    if pos == target:
        return pos
    best = pos
    best_d = pos.distance(target, manhattan=True)
    for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        sq = game.get_square(pos.x + dx, pos.y + dy)
        if sq is None or game.is_out_of_bounds(sq):
            continue
        d = sq.distance(target, manhattan=True)
        if d < best_d:
            best_d = d
            best = sq
    return best


def _own_player_layer_index(env: BotBowlEnv) -> int:
    for i, layer in enumerate(env.env_conf.layers):
        if isinstance(layer, OwnPlayerLayer):
            return i
    raise ValueError("Brak OwnPlayerLayer w EnvConf")


def _layer_indices(env: BotBowlEnv) -> dict[str, int]:
    return {layer.name(): i for i, layer in enumerate(env.env_conf.layers)}


def _xy(x: int, y: int, *, flip: bool, width: int) -> tuple[int, int]:
    if flip:
        x = width - 1 - x
    return x, y


def _set_cell(proxy: np.ndarray, layer: int, x: int, y: int, value: float) -> None:
    height, width = proxy.shape[1], proxy.shape[2]
    if 0 <= y < height and 0 <= x < width:
        proxy[layer, y, x] = value


def _add_cell(proxy: np.ndarray, layer: int, x: int, y: int, delta: float) -> None:
    height, width = proxy.shape[1], proxy.shape[2]
    if 0 <= y < height and 0 <= x < width:
        proxy[layer, y, x] = max(0.0, float(proxy[layer, y, x]) + delta)


def _shift_zone(proxy: np.ndarray, layer: int, game: Game, origin: Square, dest: Square, *, flip: bool, width: int) -> None:
    for square in game.get_adjacent_squares(origin):
        x, y = _xy(square.x, square.y, flip=flip, width=width)
        _add_cell(proxy, layer, x, y, -0.125)
    for square in game.get_adjacent_squares(dest):
        x, y = _xy(square.x, square.y, flip=flip, width=width)
        _add_cell(proxy, layer, x, y, 0.125)


def apply_ball_proxy(
    proxy: np.ndarray,
    game: Game,
    assignment: dict[Player, Square],
    *,
    layers: dict[str, int],
    flip: bool,
    steps: int,
    move_ball: bool,
    down_at: Square | None,
) -> None:
    """Dopisz do proxy piłkę, strefy i powalenie. Warstwa własnych graczy jest już przepisana."""
    width = proxy.shape[2]
    own_tz = layers.get("own tackle zones")
    up = layers.get("standing players")
    occupied = layers.get("occupied")
    for player, target in assignment.items():
        if player.position is None or target is None:
            continue
        dest = _proxy_position(game, player, target, steps)
        if dest.x == player.position.x and dest.y == player.position.y:
            continue
        ox, oy = _xy(player.position.x, player.position.y, flip=flip, width=width)
        dx, dy = _xy(dest.x, dest.y, flip=flip, width=width)
        if up is not None:
            _set_cell(proxy, up, ox, oy, 0.0)
            if player.state.up:
                _set_cell(proxy, up, dx, dy, 1.0)
        if occupied is not None:
            _set_cell(proxy, occupied, ox, oy, 0.0)
            _set_cell(proxy, occupied, dx, dy, 1.0)
        if own_tz is not None and player.has_tackle_zone():
            _shift_zone(proxy, own_tz, game, player.position, dest, flip=flip, width=width)

    if move_ball:
        ball_layer = layers.get("balls")
        carrier = game.get_ball_carrier()
        if ball_layer is not None and carrier is not None and carrier in assignment and carrier.position is not None:
            dest = _proxy_position(game, carrier, assignment[carrier], steps)
            proxy[ball_layer, :, :] = 0.0
            bx, by = _xy(dest.x, dest.y, flip=flip, width=width)
            _set_cell(proxy, ball_layer, bx, by, 1.0)

    if down_at is not None:
        opp_tz = layers.get("opp tackle zones")
        dx, dy = _xy(down_at.x, down_at.y, flip=flip, width=width)
        if up is not None:
            _set_cell(proxy, up, dx, dy, 0.0)
        if opp_tz is not None:
            for square in game.get_adjacent_squares(down_at):
                sx, sy = _xy(square.x, square.y, flip=flip, width=width)
                _add_cell(proxy, opp_tz, sx, sy, -0.125)


def build_formation_proxy_spatial(
    spatial: np.ndarray,
    game: Game,
    team: Team,
    assignment: dict[Player, Square],
    *,
    layer_idx: int,
    flip: bool,
    steps: int = PROXY_STEPS,
) -> np.ndarray:
    proxy = spatial.copy()
    proxy[layer_idx, :, :] = 0.0
    width = spatial.shape[2]
    for player in game.get_players_on_pitch(team, up=True):
        if player.position is None:
            continue
        if player in assignment:
            pos = _proxy_position(game, player, assignment[player], steps)
        else:
            pos = player.position
        y, x = pos.y, pos.x
        if flip:
            x = width - 1 - x
        proxy[layer_idx, y, x] = 1.0
    return proxy


class JEPAFormationScorer:
    def __init__(self, model: JEPAModel, env: BotBowlEnv, *, device: torch.device, fresh: bool = False):
        self.model = model
        self.env = env
        self.device = device
        self.fresh = fresh
        self._own_layer = _own_player_layer_index(env)
        self._layers = _layer_indices(env)
        self._ctx_cache_key: tuple | None = None
        self._pred: torch.Tensor | None = None
        self._stale_key: tuple | None = None
        self._stale_pred: torch.Tensor | None = None
        self.fresh_stats = {"compared": 0, "sign_diff": 0, "formation_moves": 0}

    @classmethod
    def from_checkpoint(cls, path: Path | str, *, fresh: bool = False) -> JEPAFormationScorer:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = load_jepa_checkpoint(path, device=device)
        env = BotBowlEnv(env_conf=competition_conf())
        return cls(model, env, device=device, fresh=fresh)

    def _turn_key(self, game: Game) -> tuple:
        return (
            id(game),
            game.state.home_team.state.turn,
            game.state.away_team.state.turn,
            game.state.round,
        )

    def _board_key(self, game: Game) -> tuple:
        cells = []
        for team in (game.state.home_team, game.state.away_team):
            for player in team.players:
                if player.position is None:
                    continue
                cells.append(
                    (
                        int(player.position.x),
                        int(player.position.y),
                        bool(player.state.up),
                        bool(player.state.used),
                    )
                )
        return tuple(cells)

    def _cache_key(self, game: Game) -> tuple:
        base = self._turn_key(game)
        if not self.fresh:
            return base
        return base + self._board_key(game)

    def _predict_future(self, game: Game) -> torch.Tensor | None:
        key = self._cache_key(game)
        if key == self._ctx_cache_key and self._pred is not None:
            return self._pred

        obs = observation_from_game(self.env, game)
        if obs is None:
            return None

        spatial, non_spatial = obs
        sp = torch.from_numpy(spatial).unsqueeze(0).to(self.device)
        nsp = torch.from_numpy(non_spatial).unsqueeze(0).to(self.device)
        z = self.model.encode_context(sp, nsp)
        pred = self.model.predict(z)

        self._ctx_cache_key = key
        self._pred = pred
        return pred

    def _predict_stale(self, game: Game) -> torch.Tensor | None:
        key = self._turn_key(game)
        if key == self._stale_key and self._stale_pred is not None:
            return self._stale_pred
        obs = observation_from_game(self.env, game)
        if obs is None:
            return None
        spatial, non_spatial = obs
        sp = torch.from_numpy(spatial).unsqueeze(0).to(self.device)
        nsp = torch.from_numpy(non_spatial).unsqueeze(0).to(self.device)
        pred = self.model.predict(self.model.encode_context(sp, nsp))
        self._stale_key = key
        self._stale_pred = pred
        return pred

    @torch.no_grad()
    def _alignment(self, pred: torch.Tensor, spatial: np.ndarray, non_spatial: np.ndarray) -> float:
        sp = torch.from_numpy(spatial).unsqueeze(0).to(self.device)
        nsp = torch.from_numpy(non_spatial).unsqueeze(0).to(self.device)
        z_tgt = self.model.encode_target(sp, nsp)
        mse = F.mse_loss(pred, z_tgt).item()
        cos = F.cosine_similarity(pred, z_tgt, dim=-1).item()
        return -mse + 0.5 * cos

    @torch.no_grad()
    def score_delta(
        self,
        game: Game,
        team: Team,
        assignment: dict[Player, Square],
        *,
        steps: int = PROXY_STEPS,
        move_ball: bool = False,
        down_at: Square | None = None,
    ) -> float:
        """Ile formacja zbliża proxy stan do predykcji modelu vs pozostanie na miejscu.

        move_ball: przenieś warstwę piłki na pole, na które proxy stawia nosiciela.
        down_at: potraktuj przeciwnika na tym polu jako powalonego (bez strefy).
        """
        if not assignment:
            return float("-inf")

        pred = self._predict_future(game)
        if pred is None:
            return float("-inf")

        obs = observation_from_game(self.env, game)
        if obs is None:
            return float("-inf")

        spatial, non_spatial = obs
        flip = self.env.away_team_active()

        noop_assign = {
            p: p.position
            for p in assignment
            if p.position is not None
        }
        spatial_noop = build_formation_proxy_spatial(
            spatial, game, team, noop_assign,
            layer_idx=self._own_layer, flip=flip, steps=0,
        )
        spatial_form = build_formation_proxy_spatial(
            spatial, game, team, assignment,
            layer_idx=self._own_layer, flip=flip, steps=steps,
        )
        if move_ball or down_at is not None:
            apply_ball_proxy(
                spatial_form,
                game,
                assignment,
                layers=self._layers,
                flip=flip,
                steps=steps,
                move_ball=move_ball,
                down_at=down_at,
            )

        align_noop = self._alignment(pred, spatial_noop, non_spatial)
        align_form = self._alignment(pred, spatial_form, non_spatial)
        delta = align_form - align_noop
        if self.fresh:
            stale = self._predict_stale(game)
            if stale is not None:
                stale_delta = self._alignment(stale, spatial_form, non_spatial) - self._alignment(
                    stale, spatial_noop, non_spatial
                )
                self.fresh_stats["compared"] += 1
                if (delta > 0) != (stale_delta > 0):
                    self.fresh_stats["sign_diff"] += 1
        return delta

    @torch.no_grad()
    def score_goal_delta(
        self,
        game: Game,
        team: Team,
        assignment: dict[Player, Square],
        *,
        steps: int = PROXY_STEPS,
        move_ball: bool = False,
        down_at: Square | None = None,
    ) -> float:
        """Czy proxy jest bliżej stanu „piłka w polu punktowym” niż stanie w miejscu.

        Predykcja v1 powtarza scripted (przy kryciu: stój), więc score_delta odrzuca ucieczkę.
        Tu oba stany mierzymy do kodowania celu, nie do predykcji następnego kroku.
        """
        if not assignment:
            return float("-inf")

        obs = observation_from_game(self.env, game)
        if obs is None:
            return float("-inf")

        spatial, non_spatial = obs
        flip = self.env.away_team_active()
        carrier = game.get_ball_carrier()
        if (
            carrier is None
            or carrier.team != team
            or carrier.position is None
        ):
            return float("-inf")

        end_x = game.get_opp_endzone_x(team)
        goal_sq = game.get_square(end_x, carrier.position.y)
        if goal_sq is None:
            return float("-inf")

        goal_assign = {carrier: goal_sq}
        spatial_goal = build_formation_proxy_spatial(
            spatial, game, team, goal_assign,
            layer_idx=self._own_layer, flip=flip, steps=99,
        )
        apply_ball_proxy(
            spatial_goal,
            game,
            goal_assign,
            layers=self._layers,
            flip=flip,
            steps=99,
            move_ball=True,
            down_at=None,
        )

        noop_assign = {
            p: p.position
            for p in assignment
            if p.position is not None
        }
        spatial_noop = build_formation_proxy_spatial(
            spatial, game, team, noop_assign,
            layer_idx=self._own_layer, flip=flip, steps=0,
        )
        spatial_form = build_formation_proxy_spatial(
            spatial, game, team, assignment,
            layer_idx=self._own_layer, flip=flip, steps=steps,
        )
        if move_ball or down_at is not None:
            apply_ball_proxy(
                spatial_form,
                game,
                assignment,
                layers=self._layers,
                flip=flip,
                steps=steps,
                move_ball=move_ball,
                down_at=down_at,
            )

        sp = torch.from_numpy(spatial_goal).unsqueeze(0).to(self.device)
        nsp = torch.from_numpy(non_spatial).unsqueeze(0).to(self.device)
        z_goal = self.model.encode_target(sp, nsp)
        align_noop = self._alignment(z_goal, spatial_noop, non_spatial)
        align_form = self._alignment(z_goal, spatial_form, non_spatial)
        return align_form - align_noop

    @torch.no_grad()
    def score(self, game: Game, team: Team, assignment: dict[Player, Square]) -> float:
        """Kompatybilność wsteczna — bezwzględne dopasowanie predykcji do proxy formacji."""
        if not assignment:
            return float("-inf")

        pred = self._predict_future(game)
        if pred is None:
            return float("-inf")

        obs = observation_from_game(self.env, game)
        if obs is None:
            return float("-inf")

        spatial, non_spatial = obs
        flip = self.env.away_team_active()
        spatial_form = build_formation_proxy_spatial(
            spatial, game, team, assignment,
            layer_idx=self._own_layer, flip=flip,
        )
        return self._alignment(pred, spatial_form, non_spatial)


@lru_cache(maxsize=8)
def get_jepa_scorer(checkpoint: str) -> JEPAFormationScorer:
    return JEPAFormationScorer.from_checkpoint(Path(checkpoint))


def clear_jepa_scorer_cache() -> None:
    get_jepa_scorer.cache_clear()
