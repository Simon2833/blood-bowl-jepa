"""
Functions to integrate Mimicbot into mcts.


Take the original mcts as example.

TODO: try use as few mimicbot calls as possible
"""
from typing import List, Callable, Tuple
import time
import sys
import numpy as np
import torch
import botbowl
from scripted_bot_example import MyScriptedBot
import random

sys.path.append("../")
from mimicbot import MimicBot

try:
    from heuristic import ball_heuristic, simple_heuristic
    from nodes import ActionNode, ChangeNode, Node, MimicBotActionNode
    from mcts_base import (
        MCTS,
        random_policy,
    )
    from bbhash import gamestate_hash
except ImportError:
    from .heuristic import ball_heuristic, simple_heuristic
    from .nodes import ActionNode, ChangeNode, Node, MimicBotActionNode
    from .mcts_base import (
        MCTS,
        random_policy,
    )
    from .bbhash import gamestate_hash


NODES = 0


def same_action(action1, action2):
    if action1.action_type != action2.action_type:
        return False
    no_player1 = action1.player is None
    no_player2 = action2.player is None
    if no_player1 != no_player2:
        return False
    if not no_player1:  # not none
        if action1.player.player_id != action2.player.player_id:
            return False

    if action1.position != action2.position:
        return False
    return True


class MimicBotMCTS(MCTS):
    def __init__(
        self,
        game: botbowl.Game,
        agent: botbowl.Agent,
        tree_policy: Callable[[ActionNode, float], ActionNode],
        mimicbot: MimicBot,
        env: botbowl.BotBowlEnv,
        random_policy_chance: float = 0.1,
        rng=np.random.RandomState(42),
        use_simple_heuristic: bool = False,
        use_ball_heuristic: bool = False,
        use_scripted: bool = False,
        use_random_exploration: bool = False,
    ):
        """
        Run MCTS with MimicBot

        Args:
            game: game being played
            agent: the agent we control.
            tree_policy: tree policy function
            mimicbot: MimicBot model
            env: botbowl gym environment
            random_policy_chance probability of exploring a random action
            rng: random number generator
            use_simple_heuristic: use the simple heuristic instead of the MimicBot's critic
        """
        # global NODES
        super().__init__(
            game,
            agent,
            tree_policy,
            action_policy=self.action_policy,
            heuristic=self.heuristic,
        )
        # NODES = 0
        self.mimicbot = mimicbot
        self.env = env
        self.rng = rng
        self.random_policy_chance = random_policy_chance
        if use_ball_heuristic:
            self.heuristic = ball_heuristic
        elif use_simple_heuristic:
            self.heuristic = simple_heuristic

        self.scriptedbot = MyScriptedBot("script")     
        self.scriptedbot.my_team = game.get_agent_team(self.agent)
        self.scriptedbot.opp_team = game.get_opp_team(self.scriptedbot.my_team)
        self.use_scripted = use_scripted
        self.use_random_exploration = use_random_exploration

    def action_policy(
        self, game: botbowl.Game, team: botbowl.Team, node
    ) -> botbowl.Action:
        """
        Select an action during the playout

        Args:
            game: game during the MCTS run.
            team: team that is playing.

        Returns:
            Selected action.
        """
        if self.rng.rand() < self.random_policy_chance:
            return random_policy(game, team)
        # Called in _rollout
        while True:
            action_choice = self.rng.choice(game.state.available_actions)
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
        return node.best_action
        # spatial_obs, non_spatial_obs, action_mask = self.get_obs(game)
        # _, actions = self.mimicbot.act(spatial_obs, non_spatial_obs, action_mask)
        # action_id = actions.item()
        # return self.env._compute_action(action_id)[0]

    def get_obs(
        self, game: botbowl.Game
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return the observation for this game state

        Args:
            game: game to observe

        Returns:
            spatial_obs: tensor with the spatial observations
            non_spatial_obs: tensor with the non-spatial observations
            action_mask: available actions

        """
        self.env.game = game

        spatial_obs, non_spatial_obs, action_mask = self.env.get_state()
        spatial_obs = torch.from_numpy(np.stack(spatial_obs)).float().unsqueeze(0)
        non_spatial_obs = (
            torch.from_numpy(np.stack(non_spatial_obs)).float().unsqueeze(0)
        )
        action_mask = torch.from_numpy(action_mask).bool().unsqueeze(0)
        return spatial_obs, non_spatial_obs, action_mask

    def heuristic(self, game: botbowl.Game, agent: botbowl.Agent) -> float:
        """
        Heuristic

        Args:
            game: current game
            agent: our agent (not used)

        Returns:
            Value of the game state. From the MimicBot's critit

        """
        if game.active_team is None:
            return 0
        spatial_obs, non_spatial_obs, _ = self.get_obs(game)

        value, _ = self.mimicbot(spatial_obs, non_spatial_obs)

        return value.item()

    def run(self, seconds: float) -> MimicBotActionNode:
        """
        Run MCTS

        Args:
            seconds: time available in seconds

        Returns:
            Root of the tree
        """
        t = time.time()
        hash_key = gamestate_hash(self.game)
        root = MimicBotActionNode(
            self.game,
            hash_key,
            self.mimicbot,
            self.env,
            scriptedbot=self.scriptedbot,
            use_scripted=self.use_scripted,
            use_random_exploration=self.use_random_exploration,
        )
        step = self.game.get_step()
        max_time = t + seconds
        while time.time() < max_time:
            tree_trajectory = self._select_and_expand(root)
            rollout_trajectory = self._rollout(tree_trajectory[-1], max_time)
            tree_trajectory.extend(rollout_trajectory)
            score = self.heuristic(self.game, self.agent)
            self._backpropagate(tree_trajectory, score)
            self.game.revert(step)
        # print("Action nodes:", NODES)
        return root

    def _rollout(self, root, max_time):
        max_turns = (
            self.game.state.home_team.state.turn + self.game.state.away_team.state.turn
        )
        node = root
        trajectory = [node]
        while (
            not self.game.state.game_over
            and max_turns
            >= self.game.state.home_team.state.turn
            + self.game.state.away_team.state.turn
            and time.time() < max_time
        ):
            action = self.action_policy(
                self.game, self.game.get_agent_team(self.agent), node
            )
            if action is None:
                break
            chance_node = None
            new = True
            for change_child in node.children:
                if same_action(change_child.action, action):
                    new = False
                    chance_node = change_child
            if new:
                chance_node = ChangeNode(node, action)
                node.children.append(chance_node)

            self.game.step(action)

            if "SETUP_" in action.action_type.name:
                self.game.step(botbowl.Action(botbowl.ActionType.END_SETUP))
            hash_key = gamestate_hash(self.game)
            if hash_key not in chance_node.outcomes:
                node = MimicBotActionNode(
                    self.game,
                    hash_key,
                    self.mimicbot,
                    self.env,
                    opp=(self.game.actor != self.agent),
                    scriptedbot=self.scriptedbot,
                    use_scripted=self.use_scripted,
                    use_random_exploration=self.use_random_exploration,
                )
                chance_node.outcomes[node.hash_key] = node
            else:
                node = chance_node.outcomes[hash_key]
            trajectory.append(chance_node)
            trajectory.append(node)
        return trajectory

    def _select_and_expand(self, root: MimicBotActionNode) -> List["Node"]:
        """
        Select an action and add a node to the simulation

        """
        node = root
        trajectory = [root]
        # While it is not fully expanded
        while node.is_fully_expanded():
            if node.terminal:
                return trajectory
            best_child = self.tree_policy(node)
            self.game.step(best_child.action)
            if "SETUP_" in best_child.action.action_type.name:
                self.game.step(botbowl.Action(botbowl.ActionType.END_SETUP))
            trajectory.append(best_child)
            hash_key = gamestate_hash(self.game)
            if hash_key not in best_child.outcomes:
                node = MimicBotActionNode(
                    self.game,
                    hash_key,
                    self.mimicbot,
                    self.env,
                    opp=self.game.actor != self.agent,
                    scriptedbot=self.scriptedbot,
                    use_scripted=self.use_scripted,
                    use_random_exploration=self.use_random_exploration,
                )
                best_child.outcomes[hash_key] = node
                trajectory.append(node)
                return trajectory
            else:
                node = best_child.outcomes[hash_key]
            trajectory.append(node)
        new_chance_node, new_node = self._expand(node)
        if new_chance_node is not None and new_node is not None:
            trajectory.append(new_chance_node)
            trajectory.append(new_node)
        return trajectory

    def _expand(
        self, node: MimicBotActionNode
    ) -> Tuple["ChangeNode", MimicBotActionNode]:
        """
        Add a new node to the tree
        """
        next_action_idx = len(node.children)
        if next_action_idx >= len(node.available_actions):
            return None, None
        
        action = node.available_actions[next_action_idx]

        chance_node = ChangeNode(node, action)
        node.children.append(chance_node)        
        self.game.step(action)        
        if "SETUP_" in action.action_type.name:
            self.game.step(botbowl.Action(botbowl.ActionType.END_SETUP))
        hash_key = gamestate_hash(self.game)
        node = MimicBotActionNode(
            self.game,
            hash_key,
            self.mimicbot,
            self.env,
            opp=self.game.actor != self.agent,
            scriptedbot=self.scriptedbot,
            use_scripted=self.use_scripted,
            use_random_exploration=self.use_random_exploration,
        )
        chance_node.outcomes[node.hash_key] = node
        return chance_node, node
