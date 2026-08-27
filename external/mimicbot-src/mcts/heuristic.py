"""
This module contains the heuristic for MCTS. 
Heuristics that depends on the MCTS object itself are not included.
"""
import botbowl


def simple_heuristic(game: botbowl.Game, agent: botbowl.Agent) -> float:
    """
    Args:
        game: botbowl game
        agent: agent that is evaluating the game
    Returns:
        value of the game
    """
    own_team = game.get_agent_team(agent)
    opp_team = game.get_opp_team(own_team)
    own_score = own_team.state.score
    opp_score = opp_team.state.score
    own_kos = len(game.get_knocked_out(own_team))
    opp_kos = len(game.get_knocked_out(opp_team))
    own_cas = len(game.get_casualties(own_team))
    opp_cas = len(game.get_casualties(opp_team))
    own_stunned = len(
        [p for p in game.get_players_on_pitch(own_team, up=False) if p.state.stunned]
    )
    opp_stunned = len(
        [p for p in game.get_players_on_pitch(opp_team, up=False) if p.state.stunned]
    )
    own_down = len(
        [
            p
            for p in game.get_players_on_pitch(own_team, up=False)
            if not p.state.stunned
        ]
    )
    opp_down = len(
        [
            p
            for p in game.get_players_on_pitch(opp_team, up=False)
            if not p.state.stunned
        ]
    )
    own_ejected = len(game.get_dungeon(own_team))
    opp_ejected = len(game.get_dungeon(opp_team))
    own_has_ball = False
    opp_has_ball = False
    ball_carrier = game.get_ball_carrier()
    if ball_carrier is not None:
        own_has_ball = 1 if ball_carrier.team == own_team else 0
        opp_has_ball = 1 if ball_carrier.team == opp_team else 0
    own = (
        own_score / 10
        + own_has_ball / 20
        - (own_cas + own_ejected) / 30
        - own_kos / 50
        - own_stunned / 100
        - own_down / 200
    )
    opp = (
        opp_score / 10
        + opp_has_ball / 20
        - (opp_cas + opp_ejected) / 30
        - opp_kos / 50
        - opp_stunned / 100
        - opp_down / 200
    )
    if game.state.game_over:
        if game.get_winner() == agent:
            own += 0.1
        elif game.get_winner() is None:
            opp += 0.1
    return 0.5 + own - opp


def ball_heuristic(game: botbowl.Game, agent: botbowl.Agent) -> float:
    h = simple_heuristic(game, agent)

    ball = game.get_ball_position()
    if ball is not None:
        own_team = game.get_agent_team(agent)
        opp_team = game.get_opp_team(own_team)

        endzone = game.get_opp_endzone_x(own_team)  # 1 for home, 26 for away

        # distance from end zone
        # low = good
        dist = abs(ball.x - endzone)

        # shift the distance, so that the centre of the field is 0
        # negative is bad, positive is good
        dist = game.arena.width / 2 - dist

        h += dist / 10

        # TODO improvement: count players at n squares from the ball
        around_ball = len(game.get_adjacent_players(ball, own_team)) - len(
            game.get_adjacent_players(ball, opp_team)
        )

        h += around_ball / 10

    return h
