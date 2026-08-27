from mimicbot_mcts_agent import MnMsAgent
import botbowl
import numpy as np
from mimicbot import DEFAULT_MODEL_PATH, MimicBotAgent
from tqdm import tqdm
import datetime
import argparse
from examples.scripted_bot_example import MyScriptedBot

def create_bot(type_):
    if type_ == "scripted":
        return botbowl.make_bot("scripted")
    elif type_ == "random":
        return botbowl.make_bot("random")
    elif type_ == "mimicbot":
        return botbowl.make_bot(MimicBotAgent.BOT_ID)
    elif type_ == "mcts":
        return botbowl.make_bot("mcts")
    elif type_ == "mnms":
        return botbowl.make_bot("MnMs")

def evaluate_bot(path, n_games=10, random=0.1, simple=False):
    botbowl.register_bot(
        "MnMs",
        lambda name: MnMsAgent(
            name=name,
            model_path=path,
            random_policy_chance=random,
            use_simple_heuristic=simple,
            use_scripted=True, use_random_exploration=True
        ),
    )

    MimicBotAgent.register_bot(path)

    config = botbowl.load_config("gym-11")
    ruleset = botbowl.load_rule_set(config.ruleset)
    arena = botbowl.load_arena(config.arena)

    bot_a_wins_env = 0
    bot_b_wins_env = 0
    bot_a_tds_env = 0
    bot_b_tds_env = 0

    start_time = datetime.datetime.now()
    print("Start at:", start_time)
    for as_home in [True, False]:

        bot_a_wins = 0
        bot_a_tds = 0
        bot_b_wins = 0
        bot_b_tds = 0

        if as_home:
            print("Playing as Home")
        else:
            print("Playing as Away")

        for i in tqdm(range(n_games), desc="MCTS"):
            home = botbowl.load_team_by_filename("human", ruleset, board_size=11)
            away = botbowl.load_team_by_filename("human", ruleset, board_size=11)
            config.competition_mode = False
            config.debug_mode = False
            config.fast_mode = True
            config.pathfinding_enabled = True

            # Play a game
            # bot_a = botbowl.make_bot("MnMs")
            # bot_b = botbowl.make_bot(MimicBotAgent.BOT_ID)
            bot_a = create_bot(args.bot_a)
            bot_b = create_bot(args.bot_b)
            home_bot = bot_a if as_home else bot_b
            away_bot = bot_b if as_home else bot_a
            game = botbowl.Game(
                1, home, away, home_bot, away_bot, config, arena=arena, ruleset=ruleset,
            )
            print("Starting game")
            game.init()  # This run the entire game
            print(f"{game.home_agent.name} score: {game.state.home_team.state.score}")
            print(f"{game.away_agent.name} score: {game.state.away_team.state.score}")
            if isinstance(bot_a, MnMsAgent):
                visits, min_depths, max_depths, avg_depths = np.mean(bot_a.stats, axis=0)
                print(
                    f"MCTS Iterations: {visits}, Min Depth: {min_depths}, Max. Depth: {max_depths}, Avg. Depth: {avg_depths}"
                )
            if isinstance(bot_b, MnMsAgent):
                visits, min_depths, max_depths, avg_depths = np.mean(bot_b.stats, axis=0)
                print(
                    f"MCTS Iterations: {visits}, Min Depth: {min_depths}, Max. Depth: {max_depths}, Avg. Depth: {avg_depths}"
                )
            if game.get_winner() == home_bot and as_home:
                bot_a_wins += 1
            elif game.get_winner() == away_bot and not as_home:
                bot_a_wins += 1
            elif game.get_winner() is not None:
                bot_b_wins += 1
            if as_home:
                bot_a_tds += game.state.home_team.state.score
                bot_b_tds += game.state.away_team.state.score
            else:
                bot_b_tds += game.state.home_team.state.score
                bot_a_tds += game.state.away_team.state.score
        print("--------------------------")
        print(f"Bot A wins: {bot_a_wins}")
        print(f"Bot B wins: {bot_b_wins}")
        print(f"Bot A TDs: {bot_a_tds}")
        print(f"Bot B TDs: {bot_b_tds}")
        bot_a_wins_env += bot_a_wins
        bot_b_wins_env += bot_b_wins
        bot_a_tds_env += bot_a_tds
        bot_b_tds_env += bot_b_tds

    end_time = datetime.datetime.now()
    print("End at:", start_time)
    print("Time:", end_time - start_time)
    print("############ 11 ############")
    print(f"Bot A wins: {bot_a_wins_env}")
    print(f"Bot B wins: {bot_b_wins_env}")
    print(f"Bot A TDs: {bot_a_tds_env}")
    print(f"Bot B TDs: {bot_b_tds_env}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="MCTS evaluation", add_help=True)
    parser.add_argument(
        "--n-games", "-n", type=int, default=10, help="Number of games played",
    )

    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="../mimicbot/" + DEFAULT_MODEL_PATH,
        help="MimicBot path",
    )

    parser.add_argument(
        "--random",
        type=float,
        default=0.1,
        help="Chance of exploring a random action ",
    )

    parser.add_argument(
        "--simple-heuristic",
        action="store_true",
        help="Use the simple heuristic instead of the MimicBot critic",
    )

    bot_types = ["random", "mimicbot", "mnms", "mcts", "scripted"]

    parser.add_argument(
        "--bot-a",
        type=str,
        choices=bot_types,
        help="Agent type",
    )
    parser.add_argument(
        "--bot-b",
        type=str,
        choices=bot_types,
        help="Agent type",
    )

    args = parser.parse_args()

    evaluate_bot(args.model, args.n_games, args.random, args.simple_heuristic)
