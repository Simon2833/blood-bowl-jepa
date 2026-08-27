from tqdm import tqdm
from joblib import Parallel, delayed, cpu_count

from mimicbot_mcts_agent import MnMsAgent
import botbowl
import numpy as np
from mimicbot import DEFAULT_MODEL_PATH, MimicBotAgent
from tqdm import tqdm
import argparse
from examples.scripted_bot_example import MyScriptedBot
import ucb
from typing import Tuple


def register_bot(args: argparse.Namespace) -> None:
    """
    Takes the arguments and registers the bots

    Args:
        args: command line arguments
    """
    # Bot P1
    bot = "p1"
    if args.bot_p1 == "mimicbot":
        botbowl.register_bot(
            bot, lambda name: MimicBotAgent(name=name, model_path=args.model_p1)
        )
    elif args.bot_p1 == "scripted":
        botbowl.register_bot(bot, MyScriptedBot)
    elif args.bot_p1 == "mnms":
        botbowl.register_bot(
            bot,
            lambda name: MnMsAgent(
                name,
                tree_policy=ucb.pucb if args.mnms_use_puct_p1 else ucb.ucb1,
                seconds=args.time_move,
                max_time_round=args.time_turn,
                model_path=args.model_p1,
                random_policy_chance=args.random_p1,
                use_simple_heuristic=args.mnms_heuristic_p1 == "simple",
                use_ball_heuristic=args.mnms_heuristic_p1 == "ball",
                use_predefined_formations=args.mnms_predefined_formations_p1,
                use_scripted=args.mnms_use_scripted_p1,
                use_random_exploration=args.mnms_use_random_exploration_p1,
            ),
        )

    # Bot P2
    bot = "p2"
    if args.bot_p2 == "mimicbot":
        botbowl.register_bot(
            bot, lambda name: MimicBotAgent(name=name, model_path=args.model_p1)
        )
    elif args.bot_p2 == "scripted":
        botbowl.register_bot(bot, MyScriptedBot)
    elif args.bot_p2 == "mnms":
        botbowl.register_bot(
            bot,
            lambda name: MnMsAgent(
                name,
                tree_policy=ucb.pucb if args.mnms_use_puct_p2 else ucb.ucb1,
                seconds=args.time_move,
                max_time_round=args.time_turn,
                model_path=args.model_p2,
                random_policy_chance=args.random_p2,
                use_simple_heuristic=args.mnms_heuristic_p2 == "simple",
                use_ball_heuristic=args.mnms_heuristic_p2 == "ball",
                use_predefined_formations=args.mnms_predefined_formations_p2,
                use_scripted=args.mnms_use_scripted_p2,
                use_random_exploration=args.mnms_use_random_exploration_p2,
            ),
        )


def evaluate_bot(p1: str, p2: str, args, name: str = "scores_eval") -> None:
    """
    This runs the parallel evaluation and collects the results

    Args:
        p1: id of the bot playing home
        p2: id of the bot playing away
        args: command line arguments
        name: where t save the results (no extension)
    """
    n_games = args.n_games
    n_threads = min(cpu_count(), args.threads)

    if args.debug:
        results = np.array(do_evaluation_playouts(p1, p2, args, n_games))
    else:
        results = np.array(
            Parallel(n_jobs=n_threads)(
                delayed(do_evaluation_playouts)(p1, p2, args, n_games // n_threads)
                for _ in range(n_threads)
            )
        )

    wins_p1 = np.sum(results[:, 0])
    wins_p2 = np.sum(results[:, 1])
    draws = np.sum(results[:, 2])
    tds_p1_mean = np.mean(results[:, 3])
    tds_p2_mean = np.mean(results[:, 4])
    tds_p1 = results[:, 5]
    tds_p2 = results[:, 6]
    scores = np.zeros((5, 5))

    # TODO: understand what this does
    for i in range(len(tds_p1[0])):
        for j in range(len(tds_p1)):
            scores[int(tds_p1[j][i]), int(tds_p2[j][i])] += 1

    print(f"Wins/Draws/Losses: {wins_p1}/{draws}/{wins_p2}")
    print(f"TDS_P1={tds_p1_mean} TDS_P2 = {tds_p2_mean}")
    np.save(name, scores)


def do_evaluation_playouts(
    p1: str, p2: str, args, n_games: int = 10
) -> Tuple[int, int, int, float, float, np.array, np.array]:
    """
    This runs the evaluation for few games

    Args:
        p1: id of the bot playing home
        p2: id of the bot playing away
        n_games: number of games to test

    Returns:
        wins_p1: wins of the first bot
        wins_p2: wins of the second bot
        draws: ...
        tds_p1_mean: mean number of touch-dows of the first bot
        tds_p2_mean: mean number of touch-dows of the second bot
        tds_p1: number of touch-downs of each game of the first bot
        tds_p2: number of touch-downs of each game of the second bot
    """
    # We need to registed the bots in each process
    try:
        register_bot(args)
    except:
        pass # already registered

    config = botbowl.load_config("gym-11")
    ruleset = botbowl.load_rule_set(config.ruleset)
    arena = botbowl.load_arena(config.arena)

    config.competition_mode = False
    config.debug_mode = False
    config.fast_mode = True
    config.pathfinding_enabled = True

    wins_p1 = 0
    wins_p2 = 0
    draws = 0
    tds_p1 = []
    tds_p2 = []

    for i in tqdm(range(n_games), desc="Playing"):
        home = botbowl.load_team_by_filename("human", ruleset, board_size=11)
        away = botbowl.load_team_by_filename("human", ruleset, board_size=11)

        bot_p1 = botbowl.make_bot(p1)
        bot_p2 = botbowl.make_bot(p2)
        
        game = botbowl.Game(
            1, home, away, bot_p1, bot_p2, config, arena=arena, ruleset=ruleset,
        )
        
        game.init()  # This run the entire game
        print(f"{game.home_agent.name} score: {game.state.home_team.state.score}")
        print(f"{game.away_agent.name} score: {game.state.away_team.state.score}")

        winner = game.get_winner()
        if winner is None:
            draws += 1
        elif winner == bot_p1:
            wins_p1 += 1
        elif winner == bot_p2:
            wins_p2 += 1

        tds_p1.append(game.get_agent_team(bot_p1).state.score)
        tds_p2.append(game.get_agent_team(bot_p2).state.score)

    tds_p1_mean = np.mean(tds_p1)
    tds_p2_mean = np.mean(tds_p2)

    return wins_p1, wins_p2, draws, tds_p1_mean, tds_p2_mean, tds_p1, tds_p2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="MCTS evaluation", add_help=True)
    parser.add_argument(
        "--n-games", "-n", type=int, default=10, help="Number of games played",
    )

    parser.add_argument(
        "--time-move", type=float, default=10, help="Seconds to make a move",
    )

    parser.add_argument(
        "--time-turn", type=float, default=120, help="Seconds for the turn",
    )

    parser.add_argument(
        "--model-p1",
        type=str,
        default="../mimicbot/" + DEFAULT_MODEL_PATH,
        help="MimicBot path",
    )

    parser.add_argument(
        "--model-p2",
        type=str,
        default="../mimicbot/" + DEFAULT_MODEL_PATH,
        help="MimicBot path",
    )

    parser.add_argument(
        "--random-p1",
        type=float,
        default=0.1,
        help="Chance of exploring a random action ",
    )
    parser.add_argument(
        "--random-p2",
        type=float,
        default=0.1,
        help="Chance of exploring a random action ",
    )

    heur_types = ["mimicbot", "ball", "simple"]
    parser.add_argument(
        "--mnms-heuristic-p1",
        type=str,
        choices=heur_types,
        default="mimicbot",
        help="Type of the heuristic",
    )

    parser.add_argument(
        "--mnms-heuristic-p2",
        type=str,
        choices=heur_types,
        default="mimicbot",
        help="Type of the heuristic",
    )

    parser.add_argument(
        "--mnms-use-scripted-p1",
        action="store_true",
        help="Use the scripted bot for the MCTS part of MnMs",
    )

    parser.add_argument(
        "--mnms-use-scripted-p2",
        action="store_true",
        help="Use the scripted bot for the MCTS part of MnMs",
    )

    parser.add_argument(
        "--mnms-use-random-exploration-p1",
        action="store_true",
        help="Use random exploration for the MCTS part of MnMs",
    )

    parser.add_argument(
        "--mnms-use-random-exploration-p2",
        action="store_true",
        help="Use random exploration for the MCTS part of MnMs",
    )

    parser.add_argument(
        "--mnms-predefined-formations-p1",
        action="store_true",
        help="Use the predefined formations (from botbowl) for MnMs",
    )

    parser.add_argument(
        "--mnms-predefined-formations-p2",
        action="store_true",
        help="Use the predefined formations for MnMs",
    )

    parser.add_argument(
        "--mnms-use-puct-p1",
        action="store_true",
        help="Use the PUCT unstead of UCT1 for MnMs",
    )

    parser.add_argument(
        "--mnms-use-puct-p2",
        action="store_true",
        help="Use the PUCT unstead of UCT1 for MnMs",
    )

    bot_types = ["mimicbot", "mnms", "scripted"]

    parser.add_argument(
        "--bot-p1", type=str, choices=bot_types, help="Agent type",
    )
    parser.add_argument(
        "--bot-p2", type=str, choices=bot_types, help="Agent type",
    )

    parser.add_argument(
        "--log", type=str, default="scores_eval", help="Save the scores in this file",
    )

    parser.add_argument(
        "--threads", type=int, default=1, help="Number of threads",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in serial for debugging",
    )

    args = parser.parse_args()
    print("Starting...")
    evaluate_bot("p1", "p2", args, name=args.log)
    print("Switching sides...")
    evaluate_bot("p2", "p1", args, name=f"{args.log}-flip")
    print("Done!")
