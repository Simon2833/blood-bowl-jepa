"""Uruchamianie meczów Bot Bowl (competition config)."""
from __future__ import annotations

import contextlib
import os
import sys
from copy import deepcopy
from dataclasses import dataclass

import botbowl
from botbowl.ai.competition import Competition
from botbowl.core import load_arena, load_rule_set, load_team_by_filename
from botbowl.core.model import Agent, Configuration

from mag_bb.competition import competition_conf


@dataclass
class GameOutcome:
    """Wynik pojedynczego meczu z perspektywy `agent_a` (pierwszy argument run_games)."""

    game_index: int
    agent_a: str
    agent_b: str
    score_a: int
    score_b: int
    cas_a_inflicted: int
    cas_b_inflicted: int
    cas_a_suffered: int = 0
    cas_b_suffered: int = 0

    @property
    def result(self) -> str:
        if self.score_a > self.score_b:
            return "W"
        if self.score_a < self.score_b:
            return "L"
        return "D"


@dataclass
class MatchSummary:
    home_bot: str
    away_bot: str
    games: int
    home_wins: int
    away_wins: int
    draws: int
    home_tds: float
    away_tds: float
    home_cas: float = 0.0
    away_cas: float = 0.0
    home_cas_inflicted: float = 0.0
    away_cas_inflicted: float = 0.0

    @property
    def home_win_rate(self) -> float:
        return self.home_wins / self.games if self.games else 0.0


def _team_casualties(game: botbowl.Game, team) -> int:
    return len(game.get_casualties(team))


def _casualties_for_matchup(
    game: botbowl.Game, matchup_home: Agent, matchup_away: Agent
) -> tuple[int, int, int, int]:
    """(home_suffered, away_suffered, home_inflicted, away_inflicted) względem botów meczu."""
    home_team = game.state.home_team
    away_team = game.state.away_team
    if game.home_agent.name == matchup_home.name:
        home_suffered = _team_casualties(game, home_team)
        away_suffered = _team_casualties(game, away_team)
    else:
        home_suffered = _team_casualties(game, away_team)
        away_suffered = _team_casualties(game, home_team)
    return home_suffered, away_suffered, away_suffered, home_suffered


def _load_teams(config: Configuration):
    ruleset = load_rule_set(config.ruleset, all_rules=False)
    home = load_team_by_filename("human", ruleset, board_size=config.pitch_max)
    away = load_team_by_filename("human", ruleset, board_size=config.pitch_max)
    return ruleset, home, away


def _agent_is_drefsante(agent: Agent) -> bool:
    return "drefsante" in getattr(agent, "name", "").lower()


def _is_java_exception(exc: BaseException) -> bool:
    name = type(exc).__name__
    module = type(exc).__module__ or ""
    return "Java" in name or "jnius" in module or "jnius" in name


def _fresh_drefsante(agent: Agent) -> Agent:
    """Nowa instancja bota Java (ten sam JVM). Inne boty bez zmian."""
    if not _agent_is_drefsante(agent):
        return agent
    from mag_bb.bots.registry import make_bot

    return make_bot("drefsante")


@contextlib.contextmanager
def _suppress_stdio():
    """Wycisz spam Javy (drefsante) — JNI omija sys.stdout."""
    devnull = os.open(os.devnull, os.O_RDWR)
    old_out = os.dup(1)
    old_err = os.dup(2)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(old_out, 1)
        os.dup2(old_err, 2)
        os.close(devnull)
        os.close(old_out)
        os.close(old_err)


def _play_one_game(
    *,
    game_index: int,
    home_agent: Agent,
    away_agent: Agent,
    team_home,
    team_away,
    config: Configuration,
    arena,
    ruleset,
    record: bool,
    quiet: bool = False,
) -> tuple[int, int, int, int, int, int]:
    # Przy drefsante nie wyciszamy FD 1/2 — JNI gorzej znosi dup2 na stdout/err.
    use_quiet = quiet and not (
        _agent_is_drefsante(home_agent) or _agent_is_drefsante(away_agent)
    )
    ctx = _suppress_stdio() if use_quiet else contextlib.nullcontext()
    with ctx:
        game = botbowl.Game(
            str(game_index),
            deepcopy(team_home),
            deepcopy(team_away),
            home_agent,
            away_agent,
            config,
            arena=arena,
            ruleset=ruleset,
            record=record,
        )
        game.init()
        while not game.state.game_over:
            time_left = game.get_seconds_left()
            if time_left is None or time_left > 0:
                action = game.actor.act(game)
                game.step(action)
            else:
                game.step(game._forced_action())

        hs = game.state.home_team.state.score
        aws = game.state.away_team.state.score
        hc_suf, ac_suf, hc_inf, ac_inf = _casualties_for_matchup(
            game, home_agent, away_agent
        )
    return hs, aws, hc_suf, ac_suf, hc_inf, ac_inf


def run_games(
    agent_a: Agent,
    agent_b: Agent,
    *,
    games: int,
    record: bool = False,
    verbose: bool = True,
    quiet: bool = False,
    progress_prefix: str = "",
    fresh_drefsante_every: int = 0,
) -> list[GameOutcome]:
    """Seria meczy; wynik każdego meczu z perspektywy `agent_a` (bot A w meczu 0).

    `fresh_drefsante_every`: co tyle meczy nowa instancja drefsante.
    0 = ta sama instancja przez całą serię.
    Remis #61 nie wynikał z tej flagi. To był błąd tożsamości, kronika #85.
    Nowa instancja i tak powstaje po JavaException / AssertionError.
    """
    env_conf = competition_conf()
    config = env_conf.config
    config.competition_mode = True
    ruleset, team_home, team_away = _load_teams(config)
    arena = load_arena(config.arena)

    outcomes: list[GameOutcome] = []
    for i in range(games):
        if fresh_drefsante_every > 0 and i % fresh_drefsante_every == 0:
            agent_a = _fresh_drefsante(agent_a)
            agent_b = _fresh_drefsante(agent_b)
        last_err: BaseException | None = None
        for attempt in range(3):
            home_agent = agent_a if i % 2 == 0 else agent_b
            away_agent = agent_b if i % 2 == 0 else agent_a
            try:
                hs, aws, hc_suf, ac_suf, hc_inf, ac_inf = _play_one_game(
                    game_index=i,
                    home_agent=home_agent,
                    away_agent=away_agent,
                    team_home=team_home,
                    team_away=team_away,
                    config=config,
                    arena=arena,
                    ruleset=ruleset,
                    record=record,
                    quiet=quiet,
                )
                break
            except Exception as exc:
                last_err = exc
                retryable = _is_java_exception(exc) or isinstance(exc, AssertionError)
                if not retryable or attempt == 2:
                    raise
                agent_a = _fresh_drefsante(agent_a)
                agent_b = _fresh_drefsante(agent_b)
        else:
            assert last_err is not None
            raise last_err
        if i % 2 == 0:
            score_a, score_b = hs, aws
            cas_a_inf, cas_b_inf = hc_inf, ac_inf
            cas_a_suf, cas_b_suf = hc_suf, ac_suf
        else:
            score_a, score_b = aws, hs
            cas_a_inf, cas_b_inf = ac_inf, hc_inf
            cas_a_suf, cas_b_suf = ac_suf, hc_suf

        if quiet and (i + 1) % 5 == 0:
            tag = f"{progress_prefix} " if progress_prefix else ""
            print(f"  {tag}mecz {i + 1}/{games}", flush=True)

        if verbose:
            print(
                f"  [{i + 1}/{games}] {home_agent.name} {hs}-{aws} {away_agent.name}  "
                f"cas {hc_inf}:{ac_inf}  ({agent_a.name} -> {('W' if score_a > score_b else 'D' if score_a == score_b else 'L')})"
            )

        outcomes.append(
            GameOutcome(
                game_index=i,
                agent_a=agent_a.name,
                agent_b=agent_b.name,
                score_a=score_a,
                score_b=score_b,
                cas_a_inflicted=cas_a_inf,
                cas_b_inflicted=cas_b_inf,
                cas_a_suffered=cas_a_suf,
                cas_b_suffered=cas_b_suf,
            )
        )
    return outcomes


def max_win_streak(outcomes: list[GameOutcome]) -> int:
    best = cur = 0
    for o in outcomes:
        if o.result == "W":
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def run_matchup(
    home: Agent,
    away: Agent,
    *,
    games: int = 2,
    record: bool = False,
    quiet: bool = False,
    fresh_drefsante_every: int = 0,
) -> MatchSummary:
    if games % 2 != 0:
        raise ValueError("Liczba meczów musi być parzysta (alternacja home/away).")

    outcomes = run_games(
        home,
        away,
        games=games,
        record=record,
        verbose=not quiet,
        quiet=quiet,
        fresh_drefsante_every=fresh_drefsante_every,
    )

    home_wins = away_wins = draws = 0
    home_tds = away_tds = 0.0
    home_cas = away_cas = 0.0
    home_cas_inflicted = away_cas_inflicted = 0.0

    # run_games: wynik zawsze z perspektywy agent_a (= home w run_matchup)
    for o in outcomes:
        home_tds += o.score_a
        away_tds += o.score_b
        home_cas += o.cas_a_suffered
        away_cas += o.cas_b_suffered
        home_cas_inflicted += o.cas_a_inflicted
        away_cas_inflicted += o.cas_b_inflicted
        if o.result == "W":
            home_wins += 1
        elif o.result == "L":
            away_wins += 1
        else:
            draws += 1

    n = len(outcomes)
    return MatchSummary(
        home_bot=home.name,
        away_bot=away.name,
        games=n,
        home_wins=home_wins,
        away_wins=away_wins,
        draws=draws,
        home_tds=home_tds / n,
        away_tds=away_tds / n,
        home_cas=home_cas / n,
        away_cas=away_cas / n,
        home_cas_inflicted=home_cas_inflicted / n,
        away_cas_inflicted=away_cas_inflicted / n,
    )


def run_competition(
    bot_a: Agent,
    bot_b: Agent,
    *,
    games: int = 2,
    record: bool = False,
):
    """Wrapper na botbowl.Competition (drukuje wyniki każdego meczu)."""
    env_conf = competition_conf()
    config = env_conf.config
    ruleset, team_a, team_b = _load_teams(config)
    arena = load_arena(config.arena)
    comp = Competition(
        bot_a,
        bot_b,
        team_a,
        team_b,
        config,
        ruleset,
        arena,
        n=games,
        record=record,
    )
    return comp.run()
