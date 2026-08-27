import json
import pickle
import time
import os
from typing import Dict, Any, Union, List
from botbowl import (
    # Replays
    Replay,
    ReplayStep,
    get_data_path,
    Outcome,
    # Game model
    Agent,
    Player,
    PlayerState,
    Team,
    TeamState,
    Game,
    GameState,
    EndGame,
    Pregame,
    Square,
    Clock,
    Dugout,
    Ball,
    Bomb,
    Pitch,
    TwoPlayerArena,
    # Actions
    Action,
    ActionChoice,
    # Enumerators
    CasualtyEffect,
    Skill,
    WeatherType,
    OutcomeType,
    RollType,
    ActionType,
    # Dice
    D3,
    D6,
    D8,
    BBDie,
    BBDieResult,
    DiceRoll,
    # Others
    load_config,
    load_rule_set,
    register_bot,
    load_team_by_filename,
    load_arena,
    make_bot
)
import numpy as np


class FromFumbblBot(Agent):

    def __init__(self, name, seed=None):
        super().__init__(name)
        self.my_team = None
        self.rnd = np.random.RandomState(seed)

    def new_game(self, game, team):
        self.my_team = team

    def act(self, game):
        # print(game.state.available_actions[0].action_type)
        # Select a random action type
        while True:
            action_choice = self.rnd.choice(game.state.available_actions)
            # Ignore PLACE_PLAYER actions
            if action_choice.action_type != ActionType.PLACE_PLAYER:
                break

        # Select a random position and/or player
        position = self.rnd.choice(action_choice.positions) if len(action_choice.positions) > 0 else None
        player = self.rnd.choice(action_choice.players) if len(action_choice.players) > 0 else None

        # Make action object
        action = Action(action_choice.action_type, position=position, player=player)

        # Return action to the framework
        return action

    def end_game(self, game):
        pass


# Register the bot to the framework
register_bot('from-fumbbl-bot', FromFumbblBot)


if __name__ == "__main__":
    # print("Testing replay")
    # game, reports, ref = reconstruct_game("2", True)
    # game.init()
    # print("Testing replay")
    # game, reports, ref = reconstruct_game("2", True)
    # game.init()
    # print("Testing replay")
    # game, reports, ref = reconstruct_game("2", True)
    # game.init()

    # Load configurations, rules, arena and teams
    config = load_config("bot-bowl-iii")
    ruleset = load_rule_set(config.ruleset)
    arena = load_arena(config.arena)
    home = load_team_by_filename("human", ruleset)
    away = load_team_by_filename("human", ruleset)
    config.competition_mode = False
    config.debug_mode = False

    # read games from json files
    game_times = []
    
    path = "ai-for-bloodbowl/replays_json"

    i = 0

    for file in os.listdir(path):

        if not file.endswith('.json'):
            continue
        
        with open("ai-for-bloodbowl/replays_json/"+file, "rb") as f:
            i += 1

            replay = json.load(f)
            print('Loaded ', (f))

            away_agent = make_bot("from-fumbbl-bot")
            home_agent = make_bot("from-fumbbl-bot")

            game = Game(i, home, away, home_agent, away_agent, config, arena=arena, ruleset=ruleset, record=True)
            game.config.fast_mode = True

            print("Starting game", (i))

            # init game - modifying game.init()
            EndGame(game)
            Pregame(game)
            game.away_agent.new_game(game, game.state.away_team)
            game.home_agent.new_game(game, game.state.home_team)
            game.set_available_actions()
            # Record state
            if game.replay is not None:
                game.replay.record_step(game)
            # Start game
            start_action = Action(ActionType.START_GAME)
            # Record state
            if game.replay is not None:
                game.replay.record_action(start_action)
            game.step(start_action)

            print("Game is over")
            print(game.replay)
