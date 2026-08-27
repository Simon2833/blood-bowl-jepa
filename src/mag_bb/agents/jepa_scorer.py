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
    def __init__(self, model: JEPAModel, env: BotBowlEnv, *, device: torch.device):
        self.model = model
        self.env = env
        self.device = device
        self._own_layer = _own_player_layer_index(env)
        self._ctx_cache_key: tuple | None = None
        self._pred: torch.Tensor | None = None

    @classmethod
    def from_checkpoint(cls, path: Path | str) -> JEPAFormationScorer:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = load_jepa_checkpoint(path, device=device)
        env = BotBowlEnv(env_conf=competition_conf())
        return cls(model, env, device=device)

    def _cache_key(self, game: Game) -> tuple:
        return (
            id(game),
            game.state.home_team.state.turn,
            game.state.away_team.state.turn,
            game.state.round,
        )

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
    ) -> float:
        """Ile formacja zbliża proxy stan do predykcji modelu vs pozostanie na miejscu."""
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

        align_noop = self._alignment(pred, spatial_noop, non_spatial)
        align_form = self._alignment(pred, spatial_form, non_spatial)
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


@lru_cache(maxsize=2)
def get_jepa_scorer(checkpoint: str) -> JEPAFormationScorer:
    return JEPAFormationScorer.from_checkpoint(Path(checkpoint))


def clear_jepa_scorer_cache() -> None:
    get_jepa_scorer.cache_clear()
