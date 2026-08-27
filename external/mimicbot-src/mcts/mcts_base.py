"""
Copied and pasted from the botbowl repo
"""
import botbowl
from botbowl.core import Action
import numpy as np
from copy import deepcopy
import time
from typing import List

try:
    from bbhash import gamestate_hash
    from nodes import ActionNode, ChangeNode
    from ucb import ucb1
    from heuristic import simple_heuristic
except ImportError:
    from .bbhash import gamestate_hash
    from .nodes import ActionNode, ChangeNode
    from .ucb import ucb1
    from .heuristic import simple_heuristic

NODES = 0


def random_policy(game, team):
    while True:
        action_choice = np.random.choice(game.state.available_actions)
        if (
            action_choice.action_type == botbowl.ActionType.END_SETUP
            and game.get_players_on_pitch(team) == 0
        ):
            continue
        if action_choice.action_type == botbowl.ActionType.PLACE_PLAYER:
            continue
        if action_choice.action_type == botbowl.ActionType.UNDO:
            continue
        break
    position = (
        np.random.choice(action_choice.positions)
        if len(action_choice.positions) > 0
        else None
    )
    player = (
        np.random.choice(action_choice.players)
        if len(action_choice.players) > 0
        else None
    )
    action = botbowl.Action(action_choice.action_type, position=position, player=player)
    return action


def most_visited(node):
    return max(node.children, key=lambda x: x.num_visits() + x.score())


class MCTS:
    def __init__(self, game, agent, tree_policy, action_policy, heuristic):
        self.game = game
        self.agent = agent
        self.tree_policy = tree_policy
        self.action_policy = action_policy
        self.heuristic = heuristic

    def run(self, seconds):
        t = time.time()
        hash_key = gamestate_hash(self.game)
        root = ActionNode(self.game, hash_key)
        step = self.game.get_step()
        while time.time() < t + seconds:
            tree_trajectory = self._select_and_expand(root)
            self._rollout()
            score = self.heuristic(self.game, self.agent)
            self._backpropagate(tree_trajectory, score)
            self.game.revert(step)
            # root.print()
        return root

    def _backpropagate(self, trajectory, score):
        for node in reversed(trajectory):
            node.visit(score)

    def _rollout(self):
        max_turns = (
            self.game.state.home_team.state.turn + self.game.state.away_team.state.turn
        )
        while (
            not self.game.state.game_over
            and max_turns
            >= self.game.state.home_team.state.turn
            + self.game.state.away_team.state.turn
        ):
            action = self.action_policy(self.game, self.game.get_agent_team(self.agent))
            old_round = self.game.state.round
            self.game.step(action)
            new_round = self.game.state.round
            if new_round != old_round:
                break
            if "SETUP_" in action.action_type.name:
                self.game.step(Action(botbowl.ActionType.END_SETUP))

    def _select_and_expand(self, root):
        node = root
        trajectory = [root]
        while node.is_fully_expanded():
            if node.terminal:
                return trajectory
            best_child = self.tree_policy(node)
            self.game.step(best_child.action)
            if "SETUP_" in best_child.action.action_type.name:
                self.game.step(Action(botbowl.ActionType.END_SETUP))
            trajectory.append(best_child)
            hash_key = gamestate_hash(self.game)
            if hash_key not in best_child.outcomes:
                node = ActionNode(self.game, hash_key, self.game.actor != self.agent,)
                best_child.outcomes[hash_key] = node
                trajectory.append(node)
                return trajectory
            else:
                node = best_child.outcomes[hash_key]
            trajectory.append(node)
        new_chance_node, new_node = self._expand(node)
        trajectory.append(new_chance_node)
        trajectory.append(new_node)
        return trajectory

    def _expand(self, node: ActionNode):
        next_action_idx = len(node.children)
        action = node.available_actions[next_action_idx]
        chance_node = ChangeNode(node, action)
        node.children.append(chance_node)
        self.game.step(action)
        if "SETUP_" in action.action_type.name:
            self.game.step(Action(botbowl.ActionType.END_SETUP))
        hash_key = gamestate_hash(self.game)
        node = ActionNode(self.game, hash_key, self.game.actor != self.agent)
        chance_node.outcomes[node.hash_key] = node
        return chance_node, node


class MCTSBot(botbowl.Agent):
    def __init__(
        self,
        name,
        tree_policy=ucb1,
        action_policy=random_policy,
        final_policy=most_visited,
        heuristic=simple_heuristic,
        seconds=5,
        seed=None,
    ):
        super().__init__(name)
        self.my_team = None
        self.rng = np.random.RandomState(seed)
        self.tree_policy = tree_policy
        self.action_policy = action_policy
        self.final_policy = final_policy
        self.heuristic = heuristic
        self.seconds = seconds
        self.next_action = None
        self.stats = []

    def new_game(self, game, team):
        self.my_team = team

    def act(self, game):
        # global NODES
        # NODES = 0
        if self.next_action is not None:
            action = self.next_action
            self.next_action = None
            return action
        game_copy = deepcopy(game)  # One copy every time we play
        game_copy.enable_forward_model()
        game_copy.config.competition_mode = False
        game_copy.config.fast_mode = True
        game_copy.home_agent.human = True
        game_copy.away_agent.human = True
        mcts = MCTS(
            game_copy,
            self,
            tree_policy=self.tree_policy,
            action_policy=self.action_policy,
            heuristic=self.heuristic,
        )
        root = mcts.run(self.seconds)
        best_node = self.final_policy(root)
        min_depth, max_depth, avg_depth = root.depth_stats()
        self.stats.append((root.num_visits(), min_depth, max_depth, avg_depth))
        action = best_node.action
        if "SETUP_" in action.action_type.name:
            self.next_action = Action(botbowl.ActionType.END_SETUP)
        else:
            self.next_action = None
        # print("Action nodes:", NODES)

        if not game._is_action_allowed(action):
            action = self.action_policy(self.game, self.game.get_agent_team(self.agent))

        return action

    def end_game(self, game):
        pass


# Register the bot to the framework
botbowl.register_bot("mcts", MCTSBot)


def main():
    for i in [11]:
        print(f"-- Testing env {i} --")
        # Load configurations, rules, arena and teams
        config = botbowl.load_config(f"gym-{i}")
        ruleset = botbowl.load_rule_set(config.ruleset)
        arena = botbowl.load_arena(config.arena)
        mcts_wins_env = 0
        random_wins_env = 0
        mcts_tds_env = 0
        random_tds_env = 0
        for as_home in [True, False]:
            print("Playing as Home")
            mcts_wins = 0
            mcts_tds = 0
            random_wins = 0
            random_tds = 0
            for _ in range(10):
                home = botbowl.load_team_by_filename("human", ruleset, board_size=i)
                away = botbowl.load_team_by_filename("human", ruleset, board_size=i)
                config.competition_mode = False
                config.debug_mode = False
                config.fast_mode = True
                config.pathfinding_enabled = True

                # Play a game
                bot_a = botbowl.make_bot("mcts")
                bot_b = botbowl.make_bot("random")
                home_bot = bot_a if as_home else bot_b
                away_bot = bot_b if as_home else bot_a
                game = botbowl.Game(
                    1,
                    home,
                    away,
                    home_bot,
                    away_bot,
                    config,
                    arena=arena,
                    ruleset=ruleset,
                )
                print("Starting game")
                game.init()  # This run the entire game
                print(
                    f"{game.home_agent.name} score: {game.state.home_team.state.score}"
                )
                print(
                    f"{game.away_agent.name} score: {game.state.away_team.state.score}"
                )
                visits, min_depths, max_depths, avg_depths = np.mean(
                    bot_a.stats, axis=0
                )
                print(
                    f"MCTS Iterations: {visits}, Min Depth: {min_depths}, Max. Depth: {max_depths}, Avg. Depth: {avg_depths}"
                )
                if game.get_winner() == home_bot and as_home:
                    mcts_wins += 1
                elif game.get_winner() == away_bot and not as_home:
                    mcts_wins += 1
                elif game.get_winner() is not None:
                    random_wins += 1
                if as_home:
                    mcts_tds += game.state.home_team.state.score
                    random_tds += game.state.away_team.state.score
                else:
                    random_tds += game.state.home_team.state.score
                    mcts_tds += game.state.away_team.state.score
            print("--------------------------")
            print(f"MCTS wins: {mcts_wins}")
            print(f"Random wins: {random_wins}")
            print(f"MCTS TDs: {mcts_tds}")
            print(f"Random TDs: {random_tds}")
            mcts_wins_env += mcts_wins
            random_wins_env += random_wins
            mcts_tds_env += mcts_tds
            random_tds_env += random_tds
        print(f"############ {i} ############")
        print(f"MCTS wins: {mcts_wins_env}")
        print(f"Random wins: {random_wins_env}")
        print(f"MCTS TDs: {mcts_tds_env}")
        print(f"Random TDs: {random_tds_env}")


if __name__ == "__main__":
    main()
