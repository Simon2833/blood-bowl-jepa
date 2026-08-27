import botbowl
from scripted_bot import ScriptedBot, OUT_PATH
import time
import os
from joblib import Parallel, delayed
from tqdm import tqdm


class ScriptedDataGenerator:

    def __init__(self, num_games_scripted, num_games_random):
        """
        num_games_random = Number of games played against a random bot
        num_games_scripted = Number of games played against a scripted bot
        """
        self.num_games_scripted = num_games_scripted
        self.num_games_random = num_games_random

        # Game variables
        self.arena = None
        self.home = None
        self.away = None
        self.game_config = None

        # obtained data
        self.game_data = []

    def _create_game_env(self):
        """
        Load configurations, rules, arena and teams
        """
        ScriptedBot.register_bot()
        self.game_config = botbowl.load_config("bot-bowl")
        self.game_config.competition_mode = False
        self.game_config.pathfinding_enabled = True
        self.ruleset = botbowl.load_rule_set(self.game_config.ruleset, all_rules=False)  # We don't need all the rules
        self.arena = botbowl.load_arena(self.game_config.arena)
        self.home = botbowl.load_team_by_filename("human", self.ruleset)
        self.away = botbowl.load_team_by_filename("human", self.ruleset)

    def _play_game(self, logging, agent_1_id, agent_2_id, i):
        self._create_game_env()
        home_agent = botbowl.make_bot(agent_1_id)
        home_agent.name = f'Agent 1 ({agent_1_id})'
        away_agent = botbowl.make_bot(agent_2_id)
        away_agent.name = f'Agent 2 ({agent_2_id})'
        self.game_config.debug_mode = False
        game = botbowl.Game(i, self.home, self.away, home_agent, away_agent, self.game_config, arena=self.arena,
                            ruleset=self.ruleset)
        game.config.fast_mode = True

        if logging:
            print("Starting game", (i + 1))
            start = time.time()

        game.init()

        if logging:
            end = time.time()
            print(f'time elapsed: {end - start}')

    def _do_playouts(self, logging, agent_1_id, agent_2_id, num_games):

        Parallel(n_jobs=-1)(delayed(self._play_game)(logging, agent_1_id, agent_2_id, i) for i in tqdm(range(num_games), desc='Playing games'))

    def generate_training_data(self):

        if not os.path.exists(OUT_PATH):
            os.mkdir(OUT_PATH)
        # setup game environment
        # self._create_game_env()

        # play games
        # against scripted
        print('Playing games vs scripted bot')
        self._do_playouts(False, ScriptedBot.BOT_ID, ScriptedBot.BOT_ID, self.num_games_scripted)
        # against random
        print('Playing games vs random bot')
        self._do_playouts(False, ScriptedBot.BOT_ID, 'random', self.num_games_random)
        print('Finished playing games')


if __name__ == '__main__':
    num_games_scripted = int(input('Number of scripted games (default: 0): ') or 0)
    num_games_random = int(input('Number of random games (default: 200): ') or 200)
    generator = ScriptedDataGenerator(num_games_scripted=num_games_scripted, num_games_random=num_games_random)
    generator.generate_training_data()
