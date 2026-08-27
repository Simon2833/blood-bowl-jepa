"""
Agent that uses MCTS and MimicBot
"""
import math
import sys
import time
import gc
from typing import Optional, Callable
from copy import deepcopy
import numpy as np
import torch
import botbowl
from botbowl import EnvConf

sys.path.append("../")
from mimicbot import MimicBot, DEFAULT_MODEL_PATH

try:
    from nodes import ChangeNode, Node, ActionNode
    from mcts_base import most_visited
    from ucb import ucb1, pucb
    from mimicbot_mcts import MimicBotMCTS
except ImportError:
    from .nodes import ChangeNode, Node, ActionNode
    from .mcts_base import most_visited
    from .ucb import ucb1, pucb
    from .mimicbot_mcts import MimicBotMCTS

NODES = 0
DUMMY_AGENT = botbowl.Agent("dummy", True)


class MnMsAgent(botbowl.Agent):
    BOT_ID: str = "MnMsAgent"
    KICKING_SETUP = botbowl.ActionType.SETUP_FORMATION_SPREAD
    RECEIVING_SETUP = botbowl.ActionType.SETUP_FORMATION_WEDGE

    MIMICBOT_ACTIONS = [
        botbowl.ActionType.START_MOVE,
        botbowl.ActionType.START_BLITZ,
        # botbowl.ActionType.START_PASS,
        botbowl.ActionType.START_FOUL,
        botbowl.ActionType.START_HANDOFF,
        botbowl.ActionType.MOVE,
        # botbowl.ActionType.PASS,
        botbowl.ActionType.FOUL,
        botbowl.ActionType.HANDOFF,
        botbowl.ActionType.STAND_UP,
        botbowl.ActionType.END_PLAYER_TURN,
        # botbowl.ActionType.FOLLOW_UP,
        botbowl.ActionType.LEAP,
        botbowl.ActionType.STAB,
        botbowl.ActionType.USE_BRIBE,
        botbowl.ActionType.DONT_USE_BRIBE,
        botbowl.ActionType.HYPNOTIC_GAZE,
        botbowl.ActionType.START_THROW_BOMB,
        botbowl.ActionType.THROW_BOMB,
        botbowl.ActionType.CATCH_BOMB,
        botbowl.ActionType.DONT_CATCH_BOMB,
        botbowl.ActionType.PICKUP_TEAM_MATE,
        botbowl.ActionType.THROW_TEAM_MATE,
        botbowl.ActionType.UNDO,
    ]

    receive_formation = [  # heavy flank
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # L1
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # L2
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # L3
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "x", "-", "-"],  # L4
        ["-", "-", "-", "-", "-", "s", "-", "-", "-", "-", "-", "-", "-"],  # 1
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # 2
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "x"],  # 3
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # 4
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "x"],  # 5
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "S"],  # 6
        ["-", "-", "-", "-", "-", "-", "-", "x", "-", "-", "x", "x", "m"],  # 7
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # R1
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "S"],  # R2
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "x"],  # R3
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # R4
    ]

    kick_formation = [  # chevron
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # L1
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "x", "-", "-", "-"],  # L2
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "x", "-", "-"],  # L3
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # L4
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "S", "-", "-", "-"],  # 1
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "m", "-", "x"],  # 2
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # 3
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "x"],  # 4
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # 5
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "m", "-", "x"],  # 6
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "S", "-", "-", "-"],  # 7
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # R1
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "x", "-", "-"],  # R2
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "x", "-", "-", "-"],  # R3
        ["-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"],  # R4
    ]

    def __init__(
        self,
        name: str = "MnMsAgent",
        tree_policy: Callable[["Node", float], "ActionNode"] = ucb1,
        final_policy: Callable[["Node"], "ActionNode"] = most_visited,
        seconds: float = 5,
        max_time_round: float = 120,
        seed: Optional[int] = None,
        env_conf: EnvConf = EnvConf(size=11, pathfinding=True),
        model_path: str = DEFAULT_MODEL_PATH,
        random_policy_chance: float = 0.1,
        use_simple_heuristic: bool = False,  # TODO pass the method as input instead of using bools
        use_ball_heuristic: bool = False,
        use_predefined_formations: bool = False,
        use_scripted: bool = False,
        use_random_exploration: bool = False,
    ) -> None:
        """
        Agent that uses MCTS with MimicBot

        Args:
            name: Name of the bot. Defaults to "MnMsAgent".
            tree_policy: tree policy. Defaults to ucb1.
            final_policy: policy to choose the best action. Defaults to most_visited.
            seconds: time availalbe to make one action. Defaults to 5.
            max_time_round: time available for each round. Defaults to 120.
            seed: rng seed
            env_conf: BotBowl gym environment Defaults to EnvConf(size=11, pathfinding=True).
            model_path: path to the MimicBot model. Defaults to DEFAULT_MODEL_PATH.
            random_policy_chance: Chance of exploring a random action. Defaults to 0.1.
            use_simple_heuristic: Use the simple heuristic instead of the MimicBot's critic. Defaults to False.
            use_predefined_formations: whether to use the predefined formations or the custom ones
        """
        super().__init__(name)

        # MimicBot part
        self.env = botbowl.BotBowlEnv(env_conf)
        self.env.reset()

        spatial_obs, non_spatial_obs, action_mask = self.env.get_state()
        spatial_shape = spatial_obs.shape
        num_non_spatial = non_spatial_obs.shape[0]

        self.model = MimicBot(spatial_shape, num_non_spatial)
        self.model.load_state_dict(
            torch.load(model_path, map_location=torch.device("cpu"))
        )
        self.model.eval()  # activate evaluation mode

        self.device = "cpu"
        self.model.to(self.device)

        # MCTS part
        self.rng = np.random.RandomState(seed)
        self.tree_policy = tree_policy

        self.final_policy = final_policy

        self.seconds = seconds
        self.next_action = []
        self.stats = []
        self.random_policy_chance = random_policy_chance
        self.use_simple_heuristic = use_simple_heuristic  # TODO don't use bool
        self.use_ball_heuristic = use_ball_heuristic

        # Time management
        self.round_start = 0
        self.round = -1
        self.max_time = max_time_round

        # Others
        self.own_team = None
        self.opp_team = None
        self.is_home = None

        # Custom formations
        self.use_predefined_formations = use_predefined_formations
        self.receive_formation = botbowl.Formation(
            "Wedge offense", self.receive_formation
        )
        self.kick_formation = botbowl.Formation("Zone defense", self.kick_formation)

        self.use_scripted = use_scripted
        self.use_random_exploration = use_random_exploration

    def new_game(self, game: botbowl.Game, team: botbowl.Team) -> None:
        """
        Initialise the agent for a new game

        Args:
            game: new game
            team: the team that the bot has to use
        """
        self.own_team = team
        self.opp_team = game.get_opp_team(team)
        self.is_home = team == game.state.home_team

    def act(self, game: botbowl.Game) -> botbowl.Action:
        """
        Perform an action

        Args:
            game: current game

        Returns:
            Action to perform
        """
        # print("Acting:", game.state.round)
        if len(self.next_action) != 0:
            action = self.next_action.pop()
            # self.next_action = None
            # print("Action:", action)            
            return self._check_illegal(game, action)
        action = self._scripted_actions(game)
        if action is not None:
            # print("Action:", action)
            return self._check_illegal(game, action)

        action = self._try_to_setup(game)
        if action is not None:
            # print("Action:", action)            
            return self._check_illegal(game, action)

        mimicbot_action = self._do_mimicbot_move(game)
        if mimicbot_action.action_type in self.MIMICBOT_ACTIONS:
            # print("Action:", mimicbot_action)            
            return self._check_illegal(game, mimicbot_action)
        else:
            action = None
        t = self.remaining_time(game)
        if action is None and t > 0:
            try:
                action = self._do_mcts_move(game, t)
            except botbowl.InvalidActionError:                
                action = mimicbot_action

        if t <= 0:
            action = self._end_turn_or_random(game)

        if action is not None and "SETUP_" in action.action_type.name:
            self.next_action = [botbowl.Action(botbowl.ActionType.END_SETUP)]

        gc.collect()
        if not game._is_action_allowed(action):            
            return self._check_illegal(game, mimicbot_action)
        # print("Action:", action)
        return self._check_illegal(game, action)

    def end_game(self, game: botbowl.Game) -> None:
        """
        Called when the game ends.

        Args:
            game: current game
        """
        winner = game.get_winning_team()
        if winner is None:
            print("It's a draw")
        elif winner == self.own_team:
            print(f"I ({self.name}) won.")
            print(self.own_team.state.score, "-", self.opp_team.state.score)
        else:
            print(f"I ({self.name}) lost.")
            print(self.own_team.state.score, "-", self.opp_team.state.score)

    @staticmethod
    def _clone_game(game: botbowl.Game) -> botbowl.Game:
        """
        Copy the game and remove the agents

        Args:
            game: game to copy.

        Returns:
            Deepcopy of the game. The agents have been replaced with human agents.
        """
        game_copy = deepcopy(game)  # One copy every time we play
        game_copy.enable_forward_model()
        game_copy.config.competition_mode = False
        game_copy.config.fast_mode = True
        game_copy.home_agent = DUMMY_AGENT  # This solves everything
        game_copy.away_agent = DUMMY_AGENT
        return game_copy

    @staticmethod
    def register_bot(path):
        """
        Adds the bot to the registered bots if not already done.
        """
        if MnMsAgent.BOT_ID.lower() not in botbowl.list_bots():
            botbowl.register_bot(
                MnMsAgent.BOT_ID, lambda name: MnMsAgent(name=name, model_path=path),
            )

    def remaining_time(self, game: botbowl.Game) -> float:
        """
        Args:
            game: current game

        Returns:
            Remaining time for this round (between 0 and the time give to MCTS
                                           to take a decision).
        """
        # Check new round
        if game.state.round != self.round:
            self.round_start = time.time()
            self.round = game.state.round

        # Time available for the next move
        # Between 0 and self.seconds
        return min(max(self.round_start + self.max_time - time.time(), 0), self.seconds)

    def _try_to_setup(self, game: botbowl.Game) -> Optional[botbowl.Action]:
        """
        Try to setup the initial formation

        Args:
            game: current game

        Returns:
            setup action if available
        """
        action = None
        # TODO check place player instead
        setup_actions = [
            i.action_type
            for i in game.get_available_actions()
            if i.action_type.value in range(51, 55)
        ]
        if len(setup_actions) != 0 and len(self.next_action) == 0:
            if self.use_predefined_formations:
                if self.own_team == game.state.kicking_this_drive:
                    self.next_action = [
                        botbowl.Action(botbowl.ActionType.END_SETUP),
                        botbowl.Action(self.KICKING_SETUP)]
                else:
                    self.next_action = [
                        botbowl.Action(botbowl.ActionType.END_SETUP),
                        botbowl.Action(self.RECEIVING_SETUP)]                    
            else:
                if self.own_team == game.state.kicking_this_drive:
                    formation = self.kick_formation
                else:
                    formation = self.receive_formation
                self.next_action = [
                    botbowl.Action(botbowl.ActionType.END_SETUP)
                ] + formation.actions(game, self.own_team)
            action = self.next_action.pop()
        return action

    def _do_mcts_move(self, game: botbowl.Game, seconds: float) -> botbowl.Action:
        """
        Run MCTS and select the best move

        Args:
            game: current game
            seconds: max seconds to make an action
        Returns:
            Next action
        """
        # print("IN MCTS")
        game_copy = self._clone_game(game)
        mcts = MimicBotMCTS(
            game_copy,
            self,
            tree_policy=self.tree_policy,
            mimicbot=self.model,
            env=self.env,
            random_policy_chance=self.random_policy_chance,
            use_simple_heuristic=self.use_simple_heuristic,
            use_ball_heuristic=self.use_ball_heuristic,
            use_scripted=self.use_scripted,
            use_random_exploration=self.use_random_exploration,
        )

        root = mcts.run(seconds)
        best_node = self.final_policy(root)
        min_depth, max_depth, avg_depth = root.depth_stats()
        self.stats.append((root.num_visits(), min_depth, max_depth, avg_depth))
        action = best_node.action

        del game_copy
        del mcts
        del root
        return action

    def _end_turn_or_random(self, game: botbowl.Game) -> botbowl.Action:
        """
        End the turn. If it is not possible do a random action and try to look smart

        Args:
            game: current game

        Returns:
            Action to perform

        """
        available_actions = game.get_available_actions()
        for i in available_actions:
            if i.action_type == botbowl.ActionType.END_TURN:
                return botbowl.Action(botbowl.ActionType.END_TURN)
        return self._random_action(game)

    def _check_illegal(self, game: botbowl.Game, action: botbowl.Action) -> botbowl.Action:
        if game._is_action_allowed(action):
            return action
        else:            
            return self._random_action(game)

    def _random_action(self, game: botbowl.Game) -> botbowl.Action:
        """
        Do a random action

        Args:
            game: current game

        Returns:
            Action to perform

        """

        action_choice = np.random.choice(game.get_available_actions())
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
        action = botbowl.Action(
            action_choice.action_type, position=position, player=player
        )
        return action

    def _scripted_actions(self, game):
        actions = game.get_available_actions()
        coin = False
        kick_receive = False
        place = False
        for choice in actions:
            if (
                choice.action_type == botbowl.ActionType.HEADS
                or choice.action_type == botbowl.ActionType.TAILS
            ):
                coin = True
                break
            if (
                choice.action_type == botbowl.ActionType.KICK
                or choice.action_type == botbowl.ActionType.RECEIVE
            ):
                kick_receive = True
                break
            if choice.action_type == botbowl.ActionType.PLACE_BALL:
                place = True
                break

        if coin:
            return botbowl.Action(botbowl.ActionType.HEADS)

        if kick_receive:
            return botbowl.Action(botbowl.ActionType.RECEIVE)

        if place:
            return self._place_ball(game)
        return None

    def _place_ball(self, game):
        """
        Place the ball when kicking.
        """
        side_width = game.arena.width / 2
        side_height = game.arena.height
        squares_from_left = math.ceil(side_width / 2)
        squares_from_right = math.ceil(side_width / 2)
        squares_from_top = math.floor(side_height / 2)
        left_center = botbowl.Square(squares_from_left, squares_from_top)
        right_center = botbowl.Square(
            game.arena.width - 1 - squares_from_right, squares_from_top
        )
        if game.is_team_side(left_center, self.opp_team):
            return botbowl.Action(botbowl.ActionType.PLACE_BALL, position=left_center)
        return botbowl.Action(botbowl.ActionType.PLACE_BALL, position=right_center)

    def _do_mimicbot_move(self, game):
        # print("IN MIMICBOT")
        self.env.game = game
        spatial_obs, non_spatial_obs, action_mask = self.env.get_state()
        spatial_obs = torch.from_numpy(np.stack(spatial_obs)).float().unsqueeze(0)
        non_spatial_obs = (
            torch.from_numpy(np.stack(non_spatial_obs)).float().unsqueeze(0)
        )
        action_mask = torch.from_numpy(action_mask).bool().unsqueeze(0)

        _, action_probs = self.model.get_action_log_probs(
            spatial_obs, non_spatial_obs, action_mask
        )
        _, actions = self.model.act(spatial_obs, non_spatial_obs, action_mask)

        action_idx = actions[0]

        action_objects = self.env._compute_action(
            action_idx.numpy()[0], flip=not self.is_home
        )

        return action_objects[0]

