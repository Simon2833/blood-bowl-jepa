import os

import botbowl
import numpy as np

from tqdm import tqdm
from joblib import Parallel, delayed

from mimicbot import MimicBotAgent
from scripted_bot import ScriptedBot

import matplotlib.pyplot as plt

def evaluate_bot(path, n_games=1, n_threads=1, play_scripted=False):
    results = np.array(Parallel(n_jobs=n_threads)(delayed(do_evaluation_playouts)(path, n_games//n_threads, play_scripted) for _ in range(n_threads)))

    wins = np.sum(results[:, 0])
    draws = np.sum(results[:, 1])
    tds_p1 = results[:, 4]
    tds_p2 = results[:, 5]
    tds_p1_mean = np.mean(results[:, 2])
    tds_p2_mean = np.mean(results[:, 3])
    scores = np.zeros((5, 5))

    print(tds_p1)

    for i in range(len(tds_p1[0])):
        for j in range(len(tds_p1)):
            scores[int(tds_p1[j][i]), int(tds_p2[j][i])] += 1

    print(f"Wins/Draws/Losses: {wins}/{draws}/{n_games-wins-draws}")
    print(f"TDS_P1={tds_p1_mean} TDS_P2 = {tds_p2_mean}")
    np.save('scores_eval', scores)

    fig, ax = plt.subplots()
    ax.matshow(scores)
    ax.set_xlabel('TD ScriptedBot')
    ax.set_ylabel('TD MimicBotClone-BC')

    for (i, j), z in np.ndenumerate(scores):
        ax.text(j, i, int(z), ha='center', va='center')

    plt.show()

def do_evaluation_playouts(path, n_games=10, play_scripted=False):
    MimicBotAgent.register_bot(path)

    #botbowl.register_bot('mimicBC', lambda name: MimicBotAgent(name='MimicBot-BC', model_path=os.path.join('models', 'mimicbot.pt')))
    #botbowl.register_bot('mimicRL', lambda name: MimicBotAgent(name='MimicBot-RL', model_path=os.path.join('models', 'mimicbot_12mio.pt')))


    if play_scripted:
        ScriptedBot.register_bot()
        enemy_bot = ScriptedBot.BOT_ID
    else:
        enemy_bot = 'random'

    enemy_bot = 'scriptedDKE'

    game_config = botbowl.load_config("bot-bowl")
    game_config.competition_mode = False
    game_config.pathfinding_enabled = True
    ruleset = botbowl.load_rule_set(game_config.ruleset, all_rules=False)
    arena = botbowl.load_arena(game_config.arena)
    home = botbowl.load_team_by_filename("human", ruleset)
    away = botbowl.load_team_by_filename("human", ruleset)

    wins = 0
    draws = 0
    tds_p1 = []
    tds_p2 = []

    for i in tqdm(range(n_games), desc=f'Playing games vs {enemy_bot}'):
        is_home = i % 2 == 0

        if is_home:
            home_agent = botbowl.make_bot('mimicbot')
            #home_agent = botbowl.make_bot('mimicBC')
            away_agent = botbowl.make_bot(enemy_bot)
        else:
            home_agent = botbowl.make_bot(enemy_bot)
            #away_agent = botbowl.make_bot('mimicBC')
            away_agent = botbowl.make_bot('mimicbot')
        game = botbowl.Game(i, home, away, home_agent, away_agent, game_config, arena=arena, ruleset=ruleset)
        game.config.fast_mode = True

        game.init()

        winner = game.get_winner()
        if winner is None:
            draws += 1
        elif winner == home_agent and is_home:
            wins += 1
        elif winner == away_agent and not is_home:
            wins += 1

        if is_home:
            tds_p1.append(game.get_agent_team(home_agent).state.score)
            tds_p2.append(game.get_agent_team(away_agent).state.score)
        else:
            tds_p1.append(game.get_agent_team(away_agent).state.score)
            tds_p2.append(game.get_agent_team(home_agent).state.score)

    tds_p1_mean = np.mean(tds_p1)
    tds_p2_mean = np.mean(tds_p2)

    return wins, draws, tds_p1_mean, tds_p2_mean, tds_p1, tds_p2


if __name__=='__main__':
    evaluate_bot(os.path.join('models', 'mimicbot.pt'), n_games=100, n_threads=10, play_scripted=True)
