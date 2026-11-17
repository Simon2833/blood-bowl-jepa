"""Rysunek boiska: porównanie assignment generated vs szablon MimicBot."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from botbowl.core.model import Player, Square, Tile, TwoPlayerArena
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle

if TYPE_CHECKING:
    from botbowl.core.game import Game
    from botbowl.core.model import Team

_FIELD = "#77cc77"
_CROWD = "#113311"
_HOME_TD = "#2277cc"
_AWAY_TD = "#cc7722"
_TEAM = "#1a55cc"
_OPP = "#cc5511"
_BALL = "#ff00cc"
_TARGET = "#ffcc00"
_ARROW = "#222222"
_OPP_MARKER = "#888888"
_GRID = "#559955"

_DEFAULT_DPI = 300
_FIGSIZE = (16.0, 7.5)


def _player_label(p: Player) -> str:
    role = getattr(p, "position_type", None) or getattr(p, "role", None)
    if role is not None:
        return str(role)
    name = getattr(p, "name", None)
    if name:
        return str(name)[:3]
    return "?"


def snapshot_players(game: Game, team: Team) -> list[dict[str, Any]]:
    """Wszyscy zawodnicy drużyny stojący na boisku (bez filtra used)."""
    out: list[dict[str, Any]] = []
    for p in game.get_players_on_pitch(team, up=True):
        if p.position is None:
            continue
        out.append(
            {
                "player_id": id(p),
                "role": _player_label(p),
                "x": p.position.x,
                "y": p.position.y,
            }
        )
    return out


def snapshot_opponents(game: Game, team: Team) -> list[dict[str, Any]]:
    opp = game.get_opp_team(team)
    return snapshot_players(game, opp)


def _tile_color(game: Game, x: int, y: int) -> str:
    board = game.arena.board
    if y < 0 or y >= len(board) or x < 0 or x >= len(board[y]):
        return _FIELD
    tile = board[y][x]
    if tile == Tile.CROWD:
        return _CROWD
    if tile in TwoPlayerArena.home_td_tiles:
        return _HOME_TD
    if tile in TwoPlayerArena.away_td_tiles:
        return _AWAY_TD
    return _FIELD


def _draw_field(ax, game: Game) -> None:
    w, h = game.arena.width, game.arena.height
    for y in range(h):
        for x in range(w):
            ax.add_patch(
                Rectangle(
                    (x, h - 1 - y),
                    1,
                    1,
                    facecolor=_tile_color(game, x, y),
                    edgecolor=_GRID,
                    linewidth=0.35,
                )
            )
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def _player_by_id(team: Team, player_id: int) -> Player | None:
    for p in team.players:
        if id(p) == player_id:
            return p
    return None


def _plot_xy(h: int, x: int, y: int) -> tuple[float, float]:
    return x + 0.5, h - y - 0.5


def draw_assignment_panel(
    ax,
    game: Game,
    team: Team,
    assignment: dict[Player, Square],
    *,
    own_snapshot: list[dict[str, Any]],
    opp_snapshot: list[dict[str, Any]],
    title: str,
    is_home: bool,
    executable_player_ids: set[int] | None = None,
) -> None:
    h = game.arena.height
    _draw_field(ax, game)
    ball = game.get_ball_position()
    if ball is not None:
        bx, by = _plot_xy(h, ball.x, ball.y)
        ax.scatter(
            [bx],
            [by],
            c=_BALL,
            s=280,
            marker="o",
            zorder=6,
            edgecolors="white",
            linewidths=1.2,
        )

    for s in opp_snapshot:
        ox, oy = _plot_xy(h, s["x"], s["y"])
        ax.scatter(
            [ox],
            [oy],
            c=_OPP_MARKER,
            s=160,
            marker="o",
            zorder=3,
            edgecolors="#444444",
            linewidths=0.8,
            alpha=0.85,
        )

    own_color = _TEAM if is_home else _OPP
    for s in own_snapshot:
        player = _player_by_id(team, s["player_id"])
        if player is None:
            continue
        x0, y0 = _plot_xy(h, s["x"], s["y"])
        ax.scatter(
            [x0],
            [y0],
            c=own_color,
            s=220,
            marker="o",
            zorder=5,
            edgecolors="white",
            linewidths=1.0,
        )
        ax.text(
            x0,
            y0,
            s["role"][:2],
            ha="center",
            va="center",
            fontsize=7,
            color="white",
            fontweight="bold",
            zorder=6,
        )

        target = assignment.get(player) if assignment else None
        if target is None:
            continue
        if target.x == s["x"] and target.y == s["y"]:
            continue
        x1, y1 = _plot_xy(h, target.x, target.y)
        pid = s["player_id"]
        will_exec = executable_player_ids is not None and pid in executable_player_ids
        is_plan_only = executable_player_ids is not None and not will_exec
        edge = "#00aa44" if will_exec else _TARGET
        lw = 2.8 if will_exec else 1.4
        ax.scatter(
            [x1],
            [y1],
            facecolors="none",
            edgecolors=edge,
            s=320 if will_exec else 220,
            marker="s",
            linewidths=lw,
            zorder=5,
            alpha=0.35 if is_plan_only else 1.0,
        )
        arrow = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=16 if will_exec else 12,
            color="#006622" if will_exec else "#888888",
            linewidth=2.4 if will_exec else 1.0,
            linestyle="-" if will_exec else "--",
            zorder=4,
            alpha=0.95 if will_exec else 0.55,
        )
        ax.add_patch(arrow)

    ax.set_title(title, fontsize=12, fontweight="bold")


def render_comparison_figure(
    game: Game,
    team: Team,
    *,
    chosen_gen: dict[Player, Square],
    best_tpl: dict[Player, Square],
    meta: dict[str, Any],
    own_snapshot: list[dict[str, Any]] | None = None,
    opp_snapshot: list[dict[str, Any]] | None = None,
    exec_gen_ids: set[int] | None = None,
    exec_tpl_ids: set[int] | None = None,
) -> Figure:
    is_home = team == game.state.home_team
    own = own_snapshot if own_snapshot is not None else snapshot_players(game, team)
    opp = opp_snapshot if opp_snapshot is not None else snapshot_opponents(game, team)
    j_gen = meta.get("j_gen", 0.0)
    j_tpl = meta.get("j_tpl", 0.0)
    delta = j_gen - j_tpl
    opp_bot = meta.get("opponent") or "?"
    header = (
        f"Mecz {meta.get('game_idx', '?')} vs {opp_bot} | wynik {meta.get('score', '?')} | "
        f"J generated={j_gen:.4f}  szablon MB={j_tpl:.4f}  dJ={delta:+.4f} | "
        f"wykonano={'tak' if meta.get('executed') else 'nie'} | "
        f"stoi na boisku: {len(own)} vs {len(opp)} (szary={opp_bot})"
    )

    fig = plt.figure(figsize=_FIGSIZE)
    fig.suptitle(header, fontsize=11, y=0.98)
    gs = fig.add_gridspec(nrows=1, ncols=2, top=0.86, bottom=0.11, left=0.04, right=0.96, wspace=0.10)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    draw_assignment_panel(
        ax0,
        game,
        team,
        chosen_gen,
        own_snapshot=own,
        opp_snapshot=opp,
        title=f"Hybrid: wybor generated (JEPA) | mecz vs {opp_bot}",
        is_home=is_home,
        executable_player_ids=exec_gen_ids,
    )
    draw_assignment_panel(
        ax1,
        game,
        team,
        best_tpl,
        own_snapshot=own,
        opp_snapshot=opp,
        title="Ten sam moment: alternatywny plan szablonu MB",
        is_home=is_home,
        executable_player_ids=exec_tpl_ids,
    )
    fig.text(
        0.5,
        0.03,
        f"Niebieski=hybrid, szary=przeciwnik ({opp_bot}), rozowy=pilka | "
        "gruba strzalka=ruch w tej turze (max 1), przerywana=reszta planu formacji",
        ha="center",
        fontsize=9,
        color="#333333",
    )
    return fig


def save_comparison_png(path, figure: Figure, *, dpi: int = _DEFAULT_DPI) -> None:
    figure.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(figure)
