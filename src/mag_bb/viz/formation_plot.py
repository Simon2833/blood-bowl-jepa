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


def _draw_executed_panel(ax, game: Game, turn: dict[str, Any], *, title: str) -> None:
    """Jedna tura: kółko na starcie, strzałka tam, gdzie zawodnik naprawdę doszedł."""
    h = game.arena.height
    _draw_field(ax, game)
    by_id = {row["id"]: row for row in turn["end"]}
    for row in turn["start"]:
        end = by_id.get(row["id"])
        if end is None:
            continue
        x0, y0 = _plot_xy(h, row["x"], row["y"])
        color = _TEAM if row["side"] == "us" else _OPP_MARKER
        ax.scatter(
            [x0],
            [y0],
            c=color,
            s=220,
            marker="o",
            zorder=5,
            edgecolors="white",
            linewidths=1.0,
        )
        ax.text(
            x0,
            y0,
            str(row["role"])[:2],
            ha="center",
            va="center",
            fontsize=7,
            color="white",
            fontweight="bold",
            zorder=6,
        )
        if end["x"] == row["x"] and end["y"] == row["y"]:
            continue
        x1, y1 = _plot_xy(h, end["x"], end["y"])
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=14,
                color="#111111" if row["side"] == turn["actor"] else "#888888",
                linewidth=2.2 if row["side"] == turn["actor"] else 1.0,
                zorder=4,
            )
        )
    ball = turn["ball_start"]
    if ball is not None:
        bx, by = _plot_xy(h, ball[0], ball[1])
        ax.scatter(
            [bx],
            [by],
            c=_BALL,
            s=260,
            marker="o",
            zorder=7,
            edgecolors="white",
            linewidths=1.1,
        )
    ax.set_title(title, fontsize=12, fontweight="bold")


def draw_executed_move_pair(game: Game, ours: dict[str, Any], theirs: dict[str, Any]) -> Figure:
    """Lewy panel: nasz wykonany ruch. Prawy: wykonany ruch drefsante."""
    fig = plt.figure(figsize=_FIGSIZE, dpi=_DEFAULT_DPI, facecolor="white")
    grid = fig.add_gridspec(1, 2, wspace=0.08, left=0.03, right=0.97, top=0.86, bottom=0.12)
    _draw_executed_panel(
        fig.add_subplot(grid[0, 0]),
        game,
        ours,
        title=f"Nasz ruch, tura {ours['turn']}",
    )
    _draw_executed_panel(
        fig.add_subplot(grid[0, 1]),
        game,
        theirs,
        title=f"Ruch drefsante, tura {theirs['turn']}",
    )
    fig.text(
        0.5,
        0.04,
        "Niebieski = my, szary = drefsante, rozowy = pilka. "
        "Gruba strzalka = dokad zawodnik tej strony naprawde doszedl w tej turze.",
        ha="center",
        fontsize=9,
        color="#333333",
    )
    return fig


def draw_step_frame(game: Game, before: dict[str, Any], after: dict[str, Any], *, title: str) -> Figure:
    """Jedna plansza po jednym widocznym kroku. Strzałka tylko za ten krok."""
    fig = plt.figure(figsize=(10.0, 5.4), dpi=90, facecolor="white")
    ax = fig.add_subplot(111)
    h = game.arena.height
    _draw_field(ax, game)
    prev = {row["id"]: row for row in before["players"]}
    for row in after["players"]:
        x1, y1 = _plot_xy(h, row["x"], row["y"])
        color = _TEAM if row["side"] == "us" else _OPP_MARKER
        ax.scatter(
            [x1],
            [y1],
            c=color,
            s=180,
            marker="o" if row["up"] else "s",
            zorder=5,
            edgecolors="white",
            linewidths=0.8,
        )
        ax.text(
            x1,
            y1,
            str(row["role"])[:2],
            ha="center",
            va="center",
            fontsize=6,
            color="white",
            fontweight="bold",
            zorder=6,
        )
        if row.get("has_ball"):
            ax.scatter(
                [x1],
                [y1],
                s=420,
                facecolors="none",
                edgecolors="#ffd000",
                linewidths=2.2,
                zorder=8,
            )
        old = prev.get(row["id"])
        if old is None or (old["x"] == row["x"] and old["y"] == row["y"]):
            continue
        x0, y0 = _plot_xy(h, old["x"], old["y"])
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=12,
                color="#111111",
                linewidth=1.8,
                zorder=4,
            )
        )
    ball = after["ball"]
    if ball is not None:
        bx, by = _plot_xy(h, ball[0], ball[1])
        ax.scatter(
            [bx],
            [by],
            c=_BALL,
            s=220,
            marker="o",
            zorder=7,
            edgecolors="white",
            linewidths=1.0,
        )
    ax.set_title(title, fontsize=11, fontweight="bold")
    fig.text(
        0.5,
        0.02,
        "Niebieski = my, szary = drefsante, rozowy = pilka. Zloty pierscien = nosiciel. Strzalka = tylko ten krok. Kwadrat = lezy.",
        ha="center",
        fontsize=8,
        color="#333333",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


_PATH_COLORS = (
    "#111111",
    "#9a3412",
    "#1d4ed8",
    "#15803d",
    "#7e22ce",
    "#b45309",
    "#0f766e",
    "#be123c",
    "#4338ca",
    "#3f6212",
    "#9f1239",
)


def _shifted_ends(h: int, start: tuple[int, int], end: tuple[int, int], k: float) -> tuple[tuple[float, float], tuple[float, float]]:
    ordered = (start, end) if (start[1], start[0]) <= (end[1], end[0]) else (end, start)
    ax0, ay0 = _plot_xy(h, ordered[0][0], ordered[0][1])
    ax1, ay1 = _plot_xy(h, ordered[1][0], ordered[1][1])
    dx, dy = ax1 - ax0, ay1 - ay0
    norm = (dx * dx + dy * dy) ** 0.5 or 1.0
    shift = 0.4 * k
    px, py = -dy / norm * shift, dx / norm * shift
    x0, y0 = _plot_xy(h, start[0], start[1])
    x1, y1 = _plot_xy(h, end[0], end[1])
    return (x0 + px, y0 + py), (x1 + px, y1 + py)


def _draw_stripes(ax, h: int, start: tuple[int, int], end: tuple[int, int], colors: list[str]) -> None:
    x0, y0 = _plot_xy(h, start[0], start[1])
    x1, y1 = _plot_xy(h, end[0], end[1])
    pieces = max(4, len(colors) * 2)
    for i in range(pieces):
        t0 = i / pieces
        t1 = (i + 1) / pieces
        ax.plot(
            [x0 + (x1 - x0) * t0, x0 + (x1 - x0) * t1],
            [y0 + (y1 - y0) * t0, y0 + (y1 - y0) * t1],
            color=colors[i % len(colors)],
            linewidth=4.0,
            solid_capstyle="butt",
            zorder=4,
        )


def _draw_shift(ax, h: int, start: tuple[int, int], end: tuple[int, int], *, color: str, width: float, head: bool, k: float) -> None:
    (x0, y0), (x1, y1) = _shifted_ends(h, start, end, k)
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>" if head else "-",
            mutation_scale=28 if head else 1,
            color=color,
            linewidth=width,
            zorder=4,
        )
    )


def draw_side_turn(
    game: Game,
    end: dict[str, Any],
    arrows: list[dict[str, Any]],
    ball_arrows: list[tuple[tuple[int, int], tuple[int, int]]],
    *,
    actor: str,
    title: str,
) -> Figure:
    """Jedna tura jednej strony: wszystkie jej przesunięcia na jednej planszy."""
    fig = plt.figure(figsize=(20.0, 10.8), dpi=120, facecolor="white")
    ax = fig.add_subplot(111)
    h = game.arena.height
    _draw_field(ax, game)
    own_arrows = [arrow for arrow in arrows if arrow["side"] == actor]
    other_arrows = [arrow for arrow in arrows if arrow["side"] != actor]
    uses: dict[tuple, int] = {}
    for arrow in other_arrows:
        ends = tuple(sorted(((arrow["x0"], arrow["y0"]), (arrow["x1"], arrow["y1"]))))
        k = uses.get(ends, 0)
        uses[ends] = k + 1
        _draw_shift(
            ax,
            h,
            (arrow["x0"], arrow["y0"]),
            (arrow["x1"], arrow["y1"]),
            color="#888888",
            width=2.0,
            head=True,
            k=k,
        )
    paths: dict = {}
    order: list = []
    step_no = 0
    for arrow in own_arrows:
        step_no += 1
        pid = arrow["id"]
        if pid not in paths:
            paths[pid] = {"start": (arrow["x0"], arrow["y0"]), "pts": [(arrow["x0"], arrow["y0"])], "n": step_no}
            order.append(pid)
        paths[pid]["pts"].append((arrow["x1"], arrow["y1"]))
    edge_users: dict[tuple, list[int]] = {}
    for index, pid in enumerate(order):
        points = paths[pid]["pts"]
        for i in range(len(points) - 1):
            ends = tuple(sorted((points[i], points[i + 1])))
            users = edge_users.setdefault(ends, [])
            if index not in users:
                users.append(index)
    for index, pid in enumerate(order):
        path = paths[pid]
        color = _PATH_COLORS[index % len(_PATH_COLORS)]
        points = path["pts"]
        sx, sy = _plot_xy(h, points[0][0], points[0][1])
        ax.scatter([sx], [sy], s=320, facecolors="none", edgecolors=color, linewidths=2.6, zorder=9)
        ax.text(
            sx,
            sy + 0.38,
            str(index + 1),
            ha="center",
            va="bottom",
            fontsize=12,
            color=color,
            fontweight="bold",
            zorder=9,
        )
        for i in range(len(points) - 1):
            ends = tuple(sorted((points[i], points[i + 1])))
            users = edge_users[ends]
            if len(users) == 1:
                _draw_shift(ax, h, points[i], points[i + 1], color=color, width=3.6, head=False, k=0)
            elif index == users[0]:
                stripe = [_PATH_COLORS[user % len(_PATH_COLORS)] for user in users]
                _draw_stripes(ax, h, points[i], points[i + 1], stripe)
    for x0y0, x1y1 in ball_arrows:
        ax.add_patch(
            FancyArrowPatch(
                _plot_xy(h, x0y0[0], x0y0[1]),
                _plot_xy(h, x1y1[0], x1y1[1]),
                arrowstyle="-|>",
                mutation_scale=24,
                color=_BALL,
                linewidth=3.2,
                zorder=6,
            )
        )
    for row in end["players"]:
        x1, y1 = _plot_xy(h, row["x"], row["y"])
        color = _TEAM if row["side"] == "us" else _OPP_MARKER
        ax.scatter(
            [x1],
            [y1],
            c=color,
            s=720,
            marker="o" if row["up"] else "s",
            zorder=5,
            edgecolors="white",
            linewidths=1.6,
        )
        ax.text(
            x1,
            y1,
            str(row["role"])[:2],
            ha="center",
            va="center",
            fontsize=12,
            color="white",
            fontweight="bold",
            zorder=6,
        )
    ball = end["ball"]
    if ball is not None:
        bx, by = _plot_xy(h, ball[0], ball[1])
        ax.scatter(
            [bx + 0.28],
            [by + 0.22],
            c=_BALL,
            s=280,
            marker="o",
            zorder=7,
            edgecolors="white",
            linewidths=0.8,
        )
    legend = (
        "Kółko stoi, kwadrat leży. Niebieski: my. Szary: drefsante. Różowa kropka: piłka.\n"
        "Puste kółko i numer 1, 2, 3: kolejność startów. Gruba linia to droga, bez grota. "
        "Wspólny odcinek zmienia kolor.\n"
        "Cienka szara strzałka: pchnięcie. Różowa strzałka: piłka. Ciemna zieleń: kibice. "
        "Niebieski pas: strefa gospodarzy, pomarańczowy: gości."
    )
    ax.set_title(title, fontsize=22, fontweight="bold")
    fig.text(0.5, 0.045, legend, ha="center", va="center", fontsize=13, color="#333333", linespacing=1.45)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig
