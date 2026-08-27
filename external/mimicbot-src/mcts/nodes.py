from typing import List
import numpy as np
import botbowl
from botbowl import Action
import random
import torch

EXCLUDE_TYPES = [
    botbowl.ActionType.PLACE_BALL,
    botbowl.ActionType.STAND_UP,    
    botbowl.ActionType.MOVE,
    botbowl.ActionType.START_MOVE,
    botbowl.ActionType.START_HANDOFF,
    botbowl.ActionType.HANDOFF,
    botbowl.ActionType.START_PASS,
    botbowl.ActionType.START_FOUL,
    botbowl.ActionType.PASS,
    botbowl.ActionType.FOUL,
]


class Node:
    def __init__(self):
        self.evaluations = []

    def num_visits(self):
        return len(self.evaluations)

    def visit(self, score):
        self.evaluations.append(score)

    def score(self):
        return np.average(self.evaluations)

    def print(self):
        raise NotImplementedError

    def opp(self):
        raise NotImplementedError

    def depth_stats(self):
        pass


class ActionNode(Node):
    def __init__(self, game, hash_key, opp=False):
        super().__init__()
        self.hash_key = hash_key
        self.available_actions = []
        self.available_actions = self._extract_actions(game)        
        self.children: List[ChangeNode] = []
        self._opp = opp
        self.terminal = game.state.game_over

    def opp(self):
        return self._opp

    def _extract_actions(self, game):
        actions = []
        for action_choice in game.get_available_actions():
            if action_choice.action_type == botbowl.ActionType.PLACE_PLAYER:
                continue
            if action_choice.action_type == botbowl.ActionType.END_SETUP:
                continue
            # TODO use better ordering / take into account home/away
            if len(action_choice.players) > 0:
                for player in action_choice.players:
                    actions.append(
                        Action(action_choice.action_type, position=None, player=player)
                    )
            elif len(action_choice.positions) > 0:
                for position in action_choice.positions:
                    actions.append(Action(action_choice.action_type, position=position))
            else:
                actions.append(Action(action_choice.action_type))
        return actions

    def is_fully_expanded(self):       
        return len(self.children) == len(self.available_actions)

    def print(self, tabs=0):
        t = "".join(["\t" for _ in range(tabs)])
        min_max = "min" if self.opp() else "max"
        if len(self.children) == 0:
            print(
                f"{t}<ActionNode p='{min_max}' visits={self.num_visits()} score={self.score()} actions={len(self.available_actions)}/>"
            )
        else:
            print(
                f"{t}<ActionNode p='{min_max}' visits={self.num_visits()} score={self.score()} actions={len(self.available_actions)}>"
            )
            for child in self.children:
                child.print(tabs + 1)
        if len(self.children) > 0:
            print(f"{t}</ActionNode>")

    def depth_stats(self):
        if len(self.children) == 0:
            return 0, 0, 0
        min_depths = []
        max_depths = []
        avg_depths = []
        for child in self.children:
            min_d, max_d, avg_d = child.depth_stats()
            min_depths.append(min_d)
            max_depths.append(max_d)
            avg_depths.append(avg_d)
        return 1 + np.min(min_depths), 1 + np.max(max_depths), 1 + np.mean(avg_depths)


class ChangeNode(Node):
    def __init__(self, parent, action):
        super().__init__()
        self.parent = parent
        self.action = action
        self.outcomes = {}  # hash: Node
        self.evaluations = []
        self.terminal = False

    def print(self, tabs=0):
        t = "".join(["\t" for _ in range(tabs)])
        min_max = "min" if self.parent.opp() else "max"
        if len(self.outcomes) == 0:
            print(
                f"{t}<ChanceNode p='{min_max}' visits={self.num_visits()} score={self.score()} action='{self.action}'/>"
            )
        else:
            print(
                f"{t}<ChanceNode p='{min_max}' visits={self.num_visits()} score={self.score()} action='{self.action}'>"
            )
            for _, child in self.outcomes.items():
                child.print(tabs + 1)
        if len(self.outcomes) > 0:
            print(f"{t}</ChanceNode>")

    def opp(self):
        return self.parent.opp()

    def depth_stats(self):
        min_depths = []
        max_depths = []
        avg_depths = []
        for key, child in self.outcomes.items():
            min_d, max_d, avg_d = child.depth_stats()
            min_depths.append(min_d)
            max_depths.append(max_d)
            avg_depths.append(avg_d)
        return np.min(min_depths), np.max(max_depths), np.mean(avg_depths)


class MimicBotActionNode(ActionNode):
    def __init__(
        self,
        game: botbowl.Game,
        hash_key: str,
        mimicbot,
        env: botbowl.BotBowlEnv,
        scriptedbot=None,
        use_scripted: bool = False,
        use_random_exploration: bool = False,
        opp: bool = False,
    ) -> None:
        """
        MCTS node that represents an action

        Args:
            game: game object from the exploration (i.e. not the actual game being played).
            hash_key: hash key of the game.
            mimicbot: mimicbot model.
            env: BotBowl environment.
            opp: if it is an opponent's action. Defaults to False.
        """
        self.evaluations = []
        self.hash_key = hash_key
        self.value = 0  # This is set in _extract_actions
        self.log_probs = None

        self.use_scripted = use_scripted
        self.use_random_exploration = use_random_exploration

        self.children = []
        self._opp = opp
        self.terminal = game.state.game_over
        self.available_actions = []
        self.available_actions = self._extract_actions(game, mimicbot, env)
        # print(game.get_available_actions())
        # print(self.available_actions)
        if self.use_scripted: 
            try:                     
                if self._opp:
                    scriptedbot.my_team, scriptedbot.opp_team = scriptedbot.opp_team, scriptedbot.my_team
                self.best_action = scriptedbot.act(game)
                if self._opp:  
                    scriptedbot.my_team, scriptedbot.opp_team = scriptedbot.opp_team, scriptedbot.my_team
            except:                
                self.best_action = self.available_actions[0] if len(self.available_actions) != 0 else None
        else:
            self.best_action = (
                self.available_actions[0] if len(self.available_actions) != 0 else None
            )

    def _extract_actions(
        self, game: botbowl.Game, mimicbot, env: botbowl.BotBowlEnv
    ) -> List[botbowl.Action]:
        """
        Generate the list of available action

        Args:
            game: game object from the exploration (i.e. not the actual game being played).
            mimicbot: mimicbot model.
            env: BotBowl environment.

        Returns:
            List of actions. Empty list if it is a terminal state or if there
            are no action available

        """
        if self.terminal:
            return []

        # FIXME use random exploration
        if self.use_random_exploration and self.use_scripted:
            actions = super()._extract_actions(game)
            random.shuffle(actions)
            return actions

        env.game = game
        spatial_obs, non_spatial_obs, action_mask = env.get_state()

        spatial_obs = torch.from_numpy(np.stack(spatial_obs)).float().unsqueeze(0)
        non_spatial_obs = (
            torch.from_numpy(np.stack(non_spatial_obs)).float().unsqueeze(0)
        )
        action_mask = torch.from_numpy(action_mask).bool().unsqueeze(0)

        value, action_probs = mimicbot.get_action_log_probs(
            spatial_obs, non_spatial_obs, action_mask
        )
        action_probs = action_probs.squeeze()
        action_mask = action_mask.squeeze()
        # Select only the available actions
        action_ids = action_probs.argsort(descending=True)
        action_ids = action_ids[action_mask[action_ids]]
        actions = [env._compute_action(i)[0] for i in action_ids]
        actions = [i for i in actions if i.action_type not in EXCLUDE_TYPES]
        if len(actions) == 0:
            self.terminal = True

        self.value = value.detach().cpu()
        self.log_probs = action_probs.detach().cpu().numpy()
        return actions
