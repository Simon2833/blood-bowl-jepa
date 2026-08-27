#!/usr/bin/env python3
import sys

sys.path.append("../")
import botbowl.web.server as server
import botbowl
from botbowl.ai.registry import make_bot
from botbowl.web import api

from mcts import MnMsAgent
from mimicbot import MimicBotAgent
import argparse
from examples.scripted_bot_example import MyScriptedBot

if __name__ == "__main__":
    bot_types = ["random", "mimicbot", "mnms", "human", "mcts", "scripted"]

    parser = argparse.ArgumentParser(prog="BotBowl Demo", add_help=True)
    parser.add_argument(
        "--home",
        type=str,
        choices=bot_types,
        help="Home agent type",
    )

    parser.add_argument(
        "--away",
        type=str,
        choices=bot_types,
        help="Away agent type",
    )

    parser.add_argument(
        "--model-home", type=str, default="", help="MimicBot path for the home agent",
    )

    parser.add_argument(
        "--model-away", type=str, default="", help="MimicBot path for the away agent",
    )

    parser.add_argument(
        "--time",
        "-t",
        type=float,
        default=5.0,
        help="Time allowed to an action (MCTS only)",
    )

    parser.add_argument(
        "--random-home",
        type=float,
        default=0.1,
        help="Chance of exploring a random action (MCTS only)",
    )
    parser.add_argument(
        "--random-away",
        type=float,
        default=0.1,
        help="Chance of exploring a random action (MCTS only)",
    )
    parser.add_argument(
        "--simple-heuristic-home",
        action="store_true",
        help="Use the simple heuristic instead of the MimicBot critic",
    )
    parser.add_argument(
        "--simple-heuristic-away",
        action="store_true",
        help="Use the simple heuristic instead of the MimicBot critic",
    )
    parser.add_argument(
        "--address",
        default="127.0.0.1",
        help="Server address",
    )

    args = parser.parse_args()

    away_team = botbowl.load_team_by_filename("human", botbowl.ruleset, board_size=11)
    home_team = botbowl.load_team_by_filename("human", botbowl.ruleset, board_size=11)

    path = None
    if args.model_home is not None:
        path = args.model_home
    elif args.model_away is not None:
        path = args.model_away
    if path is not None:
        botbowl.register_bot(
                "MimicBot",
                lambda name: MimicBotAgent(name=name, model_path=path),
        )

    # Away
    away_agent = None
    if args.away == "random":
        away_agent = make_bot("random")
    elif args.away == "mimicbot":
        botbowl.register_bot(
            "MimicBot-Away",
            lambda name: MimicBotAgent(name=name, model_path=args.model_away),
        )
        away_agent = make_bot("MimicBot-Away")
    elif args.away == "mnms":
        botbowl.register_bot(
            "MnMs-Away",
            lambda name: MnMsAgent(
                name=name,
                model_path=args.model_away,
                random_policy_chance=args.random_away,
                use_simple_heuristic=args.simple_heuristic_away,
            ),
        )
        away_agent = make_bot("MnMs-Away")
    elif args.away == "human":
        away_agent = botbowl.Agent("Finn-the-human", True)
    elif args.away == "mcts":
        # botbowl.register_bot("mcts", MCTSBot)
        away_agent = make_bot("mcts")
    elif args.away == "scripted":
        away_agent = make_bot("scripted")


    # Home
    home_agent = None
    if args.home == "random":
        home_agent = make_bot("random")
    elif args.home == "mimicbot":
        botbowl.register_bot(
            "MimicBot-Home",
            lambda name: MimicBotAgent(name=name, model_path=args.model_home),
        )
        home_agent = make_bot("MimicBot-Home")
    elif args.home == "mnms":
        botbowl.register_bot(
            "MnMs-Home",
            lambda name: MnMsAgent(
                name=name,
                model_path=args.model_home,
                random_policy_chance=args.random_home,
                use_simple_heuristic=args.simple_heuristic_home,
            ),
        )
        home_agent = make_bot("MnMs-Home")
    elif args.home == "human":
        home_agent = botbowl.Agent("Definetly-a-human", True)
    elif args.home == "mcts":
        # botbowl.register_bot("mcts", MCTSBot)
        home_agent = make_bot("mcts")
    elif args.home == "scripted":
        home_agent = make_bot("scripted")


    api.new_game(
        home_team_name=home_team.name,
        away_team_name=away_team.name,
        home_agent=home_agent,
        away_agent=away_agent,
        game_mode="standard",
    )
    
    server.start_server(host=args.address)
