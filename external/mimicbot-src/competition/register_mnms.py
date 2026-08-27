import botbowl
import ucb
from mimicbot_mcts_agent import MnMsAgent

botbowl.register_bot(
    "mnms",
    lambda name: MnMsAgent(
        name,
        tree_policy=ucb.ucb1,
        seconds=5,
        max_time_round=120,
        model_path="mimicbot_12mio.pt",
        random_policy_chance=0.5,
        use_simple_heuristic=False,
        use_ball_heuristic=True,
        use_predefined_formations=False,
        use_scripted=True,
        use_random_exploration=True,
    ),
)
