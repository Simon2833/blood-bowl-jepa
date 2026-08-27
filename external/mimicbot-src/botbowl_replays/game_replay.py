import numpy as np
import convert_botbowl_replay
from botbowl import Action, ActionType, OutcomeType, BBDieResult

coin_flip_outcomes = [
    OutcomeType.TAILS_LOSS,
    OutcomeType.TAILS_WON,
    OutcomeType.HEADS_LOSS,
    OutcomeType.HEADS_WON,
]
illegal_formations = [
    OutcomeType.ILLEGAL_SETUP_NUM,
    OutcomeType.ILLEGAL_SETUP_SCRIMMAGE,
    OutcomeType.ILLEGAL_SETUP_WINGS,
]
formation_outcomes = illegal_formations + [
    OutcomeType.PLAYER_PLACED,
    OutcomeType.SETUP_DONE,
]

start_action_outcomes = [
    OutcomeType.BLOCK_ACTION_STARTED,
    OutcomeType.MOVE_ACTION_STARTED,
    OutcomeType.BLITZ_ACTION_STARTED,
    OutcomeType.FOUL_ACTION_STARTED,
    OutcomeType.HANDOFF_ACTION_STARTED,
    OutcomeType.PASS_ACTION_STARTED,
]


def play_coin_flip(game, reports):
    index = len(game.state.reports)
    print(f"At coin flip: {len(game.state.reports)} reports")
    if reports[index].outcome_type not in coin_flip_outcomes:
        print(f"Report mismatch at {index}")
        print(f"Expected any of {coin_flip_outcomes}")
        print(f"Found {reports[index].outcome_type}")
        print(
            f"Neighbours: {[reports[i].outcome_type for i in range(max(0, index-3), min(len(reports), index+4))]}"
        )
        raise Exception("Coinflip")

    # TODO rng
    if (
        reports[index].outcome_type == OutcomeType.TAILS_LOSS
        or reports[index].outcome_type == OutcomeType.HEADS_WON
    ):
        # Do HEADS
        game.step(Action(ActionType.HEADS))
    elif (
        reports[index].outcome_type == OutcomeType.TAILS_WON
        or reports[index].outcome_type == OutcomeType.HEADS_LOSS
    ):
        # Do TAILS
        game.step(Action(ActionType.TAILS))
    else:
        print("Fail at coin flip")

    # KICK / RECEIVE
    team = game.get_available_actions()[0].team
    is_away = game.state.away_team == team
    action_type = None

    if (reports[index + 1].outcome_type == OutcomeType.HOME_RECEIVE) == is_away:
        action_type = ActionType.KICK
    else:
        action_type = ActionType.RECEIVE

    game.step(Action(action_type))


def set_formation(game, reports):
    index = len(game.state.reports)
    print(f"At formation: {len(game.state.reports)} reports")
    if reports[index].outcome_type not in formation_outcomes:
        print(f"Formation mismatch at {index}")
        print(f"Expected any of {formation_outcomes}")
        print(f"Found {reports[index].outcome_type}")
        print(
            f"Neighbours: {[reports[i].outcome_type for i in range(max(0, index-3), min(len(reports), index+4))]}"
        )
        raise Exception("Formation")
    for i in range(2):
        while reports[index].outcome_type != OutcomeType.SETUP_DONE:
            if reports[index].outcome_type in illegal_formations:
                game.step(Action(ActionType.END_SETUP))
            else:
                game.step(
                    Action(
                        ActionType.PLACE_PLAYER,
                        player=reports[index].player,
                        position=reports[index].position,
                    )
                )
            index = len(game.state.reports)
        game.step(Action(ActionType.END_SETUP))
        index = len(game.state.reports)
        if game.state.reports[-1].outcome_type != OutcomeType.SETUP_DONE:
            print("Setup didn't end correctly")
            print(f"Last outcome: {game.state.reports[-1].outcome_type}")
            print(
                f"Previous: {[reports[i].outcome_type for i in range(max(0, index-6),index)]}"
            )
            raise Exception("Formation")


def place_ball(game, reports):
    index = len(game.state.reports)
    print(f"At place ball: {len(game.state.reports)} reports")

    if reports[index].outcome_type != OutcomeType.BALL_PLACED:
        print(f"Ball placing mismatch at {index}")
        print(f"Expected any of {OutcomeType.BALL_PLACED}")
        print(f"Found {reports[index].outcome_type}")
        print(
            f"Neighbours: {[reports[i].outcome_type for i in range(max(0, index-3), min(len(reports), index+4))]}"
        )
        raise Exception("Place Ball")
    # HACK this fix the replay i'm testing, might not generalize
    convert_botbowl_replay.D6(None)
    convert_botbowl_replay.D8(None)
    #######

    game.step(Action(ActionType.PLACE_BALL, position=reports[index].position))


def do_block(game, index, reports):
    game.step(Action(ActionType.START_BLOCK, player=reports[index].player))
    index = len(game.state.reports)

    # TODO end_player_turn reroll
    if reports[index].outcome_type != OutcomeType.BLOCK_ROLL:
        print("Error in block action")
    opp_position = game.state.player_by_id[reports[index].opp_player.player_id].position
    game.step(Action(ActionType.BLOCK, position=opp_position))

    # Block result
    die_result = reports[index].rolls[0].dice[0].value
    if die_result == BBDieResult.DEFENDER_DOWN:
        game.step(Action(ActionType.SELECT_DEFENDER_DOWN))
    elif die_result == BBDieResult.ATTACKER_DOWN:
        game.step(Action(ActionType.SELECT_ATTACKER_DOWN))
    elif die_result == BBDieResult.BOTH_DOWN:
        game.step(Action(ActionType.SELECT_BOTH_DOWN))
    elif die_result == BBDieResult.PUSH:
        game.step(Action(ActionType.SELECT_PUSH))
    elif die_result == BBDieResult.DEFENDER_STUMBLES:
        game.step(Action(ActionType.SELECT_DEFENDER_STUMBLES))
    index = len(game.state.reports)

    if reports[index].outcome_type == OutcomeType.PUSHED:
        game.step(Action(ActionType.PUSH), position=reports[index].position)


def play_turn(game, reports):
    index = len(game.state.reports)
    print(f"At turn: {len(game.state.reports)} reports")

    if reports[index].outcome_type not in start_action_outcomes:
        print(f"Turn mismatch at {index}")
        print(f"Expected any of {start_action_outcomes}")
        print(f"Found {reports[index].outcome_type}")
        print(
            f"Neighbours: {[reports[i].outcome_type for i in range(max(0, index-3), min(len(reports), index+4))]}"
        )
        raise Exception("Turn: start action")

    if reports[index].outcome_type == OutcomeType.BLOCK_ACTION_STARTED:
        do_block(game, index, reports)


def get_random_action(availables, rng):
    selection = availables[rng.randint(len(availables))]
    position = selection.positions[rng.randint(len(selection.positions))]
    player = selection.positions[rng.randint(len(selection.players))]
    return Action(selection.action_type, position, player)


def play_again(replay_id, seed=42):
    rng = np.random.RandomState(seed)
    game, reports, ref = convert_botbowl_replay.reconstruct_game(replay_id)

    # TODO plug the env in this function
    game.init()
    game.step(Action(ActionType.START_GAME))

    # Turn start
    turn_starts = []
    for n, i in enumerate(reports):
        if i.outcome_type == OutcomeType.TURN_START:
            turn_starts.append(i)

    # WEATHER
    # SPECTATORS
    # FAME
    ...

    # COIN FLIP
    play_coin_flip(game, reports)

    # STUFF IN BETWEEN -> SKIP FOR NOW
    while game.get_available_actions()[0].action_type != ActionType.PLACE_PLAYER:
        print("SKIP ONE ACTION - WAIT FOR PLACE PLAYER")
        game.step(get_random_action(game.get_available_actions(), rng))

    # Formation -> from the reports
    set_formation(game, reports)

    # Place ball -> from reports
    place_ball(game, reports)

    # TURNS
    play_turn(game, reports)
    return game, reports, ref


if __name__ == "__main__":
    game, reports, ref = play_again("2")
