"""Głowa figur wybiera makro albo zostawia plan scripted.

Nie jest pinem. Wchodzi tylko, gdy wynik na figurze bije stanie.
"""
from __future__ import annotations

from pathlib import Path

import botbowl.core.pathfinding as pf
import torch
from botbowl import Action, ActionType

from mag_bb.agents.figure_table import KeepHead, move_player, rows_from_game
from mag_bb.agents.formation_baseline import _path_to_move_actions, _scripted_bot_cls
from mag_bb.agents.formations import is_offense_drive, pick_best_formation

ROOT = Path(__file__).resolve().parents[3]
CKPT = ROOT / "runs" / "jepa" / "figure_keep" / "keep.pt"


class FigureDecideBot(_scripted_bot_cls()):
    BOT_ID = "figure-decide"

    def __init__(self, name: str | None = None, checkpoint: Path | str | None = None, mode: str = "capped"):
        super().__init__(name or self.BOT_ID)
        if mode not in ("capped", "open", "escape"):
            raise ValueError(mode)
        self.mode = mode
        path = Path(checkpoint) if checkpoint is not None else CKPT
        if not path.is_file():
            raise FileNotFoundError(path)
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self._head = KeepHead()
        self._head.load_state_dict(blob["net"])
        self._head.eval()
        self._trace_plan = None
        self.fig_stats = {
            "plans": 0,
            "scripted": 0,
            "formation": 0,
            "escape": 0,
            "end": 0,
            "formation_path": [],
            "formation_gfi": [],
            "formation_carrier": 0,
        }

    def _score_rows(self, rows, width: int, height: int) -> float:
        from mag_bb.agents.figure_table import _pack

        fig, edge, fig_mask, edge_mask = _pack(rows, width, height)
        with torch.no_grad():
            score = self._head(
                torch.from_numpy(fig).unsqueeze(0),
                torch.from_numpy(edge).unsqueeze(0),
                torch.from_numpy(fig_mask).unsqueeze(0),
                torch.from_numpy(edge_mask).unsqueeze(0),
            )
        return float(score.item())

    def _escape(self, game, carrier):
        if (
            carrier is None
            or carrier.team != self.my_team
            or carrier.position is None
            or not carrier.state.up
            or carrier.state.used
            or game.num_tackle_zones_in(carrier) <= 0
        ):
            return None
        start = Action(ActionType.START_MOVE, player=carrier)
        if not game._is_action_allowed(start):
            return None
        here = int(game.num_tackle_zones_in(carrier))
        best = None
        best_key = None
        for path in pf.get_all_paths(game, carrier):
            if path is None or len(path.steps) < 2 or float(path.prob) < 0.5:
                continue
            squares = max(0, len(path.steps) - 1)
            if squares > carrier.num_moves_left():
                continue
            dest = path.get_last_step()
            zones = int(game.num_tackle_zones_at(carrier, dest))
            if zones >= here:
                continue
            key = (zones, -float(path.prob), squares)
            if best_key is None or key < best_key:
                best_key = key
                best = path
        if best is None:
            return None
        return carrier, best

    def _short_formation(self, game, carrier):
        if self.mode == "escape":
            return None
        _formation, assignment, _score = pick_best_formation(
            game, self.my_team, offense=is_offense_drive(game, self.my_team)
        )
        best = None
        best_gain = None
        open_form = self.mode == "open"
        for player, target in assignment.items():
            if player.position is None:
                continue
            if not open_form and player is carrier:
                continue
            if player.state.used or not player.state.up or game.num_tackle_zones_in(player) > 0:
                continue
            if player.position == target:
                continue
            path = pf.get_safest_path(game, player, target)
            floor = 0.33 if open_form else 0.5
            if path is None or float(path.prob) < floor:
                continue
            squares = max(0, len(path.steps) - 1)
            if squares <= 0:
                continue
            if not open_form and (squares > 3 or squares > player.num_moves_left()):
                continue
            gain = player.position.distance(target, manhattan=True) - path.get_last_step().distance(
                target, manhattan=True
            )
            if best_gain is None or gain > best_gain:
                best_gain = gain
                best = (player, path)
        return best

    def _remember(self, source: str, player, path, carrier) -> None:
        squares = 0 if path is None or path.steps is None else max(0, len(path.steps) - 1)
        gfi = 0 if player is None else max(0, squares - int(player.num_moves_left()))
        self._trace_plan = {
            "source": "formation" if source == "formation" else source,
            "segments": [
                {
                    "player_id": None if player is None else str(player.player_id),
                    "role": None if player is None else str(getattr(player.role, "name", "?")),
                    "action": "START_MOVE",
                    "path_len": squares,
                    "path_prob": None if path is None else round(float(path.prob), 4),
                    "gfi": gfi,
                    "is_carrier": player is not None and player is carrier,
                    "slot_left": None,
                    "formation": source == "formation",
                }
            ],
        }

    def _make_plan(self, game, ball_carrier):
        self.fig_stats["plans"] += 1
        super()._make_plan(game, ball_carrier)
        scripted = list(self.actions)
        if not scripted:
            self.actions = [Action(ActionType.END_TURN)]
            self.fig_stats["end"] += 1
            self._remember("end", None, None, ball_carrier)
            return
        rows, width, height = rows_from_game(game, self.my_team)
        stay = self._score_rows(rows, width, height)
        choice = "scripted"
        payload = None
        best = stay
        escape = self._escape(game, ball_carrier)
        if escape is not None:
            player, path = escape
            dest = path.get_last_step()
            moved = move_player(
                rows,
                own=1.0,
                x=int(player.position.x),
                y=int(player.position.y),
                nx=int(dest.x),
                ny=int(dest.y),
            )
            score = self._score_rows(moved, width, height)
            if score > best:
                choice, payload, best = "escape", (player, path), score
        formed = self._short_formation(game, ball_carrier)
        if formed is not None:
            player, path = formed
            dest = path.get_last_step()
            moved = move_player(
                rows,
                own=1.0,
                x=int(player.position.x),
                y=int(player.position.y),
                nx=int(dest.x),
                ny=int(dest.y),
            )
            score = self._score_rows(moved, width, height)
            if score > best:
                choice, payload, best = "formation", (player, path), score
        if choice == "scripted" or best <= stay:
            self.actions = scripted
            kind = "end" if scripted[-1].action_type == ActionType.END_TURN and len(scripted) == 1 else "scripted"
            self.fig_stats[kind] += 1
            self._remember("scripted", None, None, ball_carrier)
            return
        player, path = payload
        self.actions = [Action(ActionType.START_MOVE, player=player), *_path_to_move_actions()(game, player, path)]
        self.fig_stats[choice] += 1
        if choice == "formation":
            squares = max(0, len(path.steps) - 1)
            self.fig_stats["formation_path"].append(squares)
            self.fig_stats["formation_gfi"].append(max(0, squares - int(player.num_moves_left())))
            if player is ball_carrier:
                self.fig_stats["formation_carrier"] += 1
        self._remember(choice, player, path, ball_carrier)


def load_figure_bot(name: str = "figure-decide") -> FigureDecideBot:
    return FigureDecideBot(name)
