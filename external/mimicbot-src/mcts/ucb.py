"""
UCB functions.

The first argument is always a node. The other arguments can be whatever.
The functions ignores all the arguments that are not needed.
"""
import numpy as np

try:
    from nodes import ActionNode, Node
except ImportError:
    from .nodes import ActionNode, Node


def ucb1(node: "Node", c: float = 0.707, *args, **kargs) -> "Node":
    """
    UCT1 function
    """
    best_node = None
    best_score = None
    maximize = True
    if isinstance(node, ActionNode) and node.opp():
        maximize = False
    for child in node.children:
        mean_score = child.score() if maximize else 1 - child.score()
        ucb_score = mean_score + 2 * c * np.sqrt(
            (2 * np.log(node.num_visits())) / child.num_visits()
        )
        if best_score is None or ucb_score > best_score:
            best_node = child
            best_score = ucb_score
    return best_node


def pucb(node, c: float = 0.707, *args, **kargs):
    """
    PUCT function

    Adapted from `ucb1`.
    Formula from https://pubs.rsc.org/en/content/articlelanding/2020/sc/d0sc04184j

    PUCB(s, a) = Q(s, a) + c * P(s, a) * sqrt(sum(N(s, b))) / (1 + N(s, a))

    In the formula, N(s, a) is the number of visits of the current child.
    N(s, b) is the number of visits of the other childrens. Their sum is the number of visits of the parent.
    """
    best_node = None
    best_score = None
    maximize = True
    if isinstance(node, ActionNode) and node.opp():
        maximize = False
    for n, child in enumerate(node.children):
        mean_score = child.score() if maximize else 1 - child.score()
        if n < len(node.log_probs):
            p = node.log_probs[n]
        else:
            p = 0
        ucb_score = mean_score + c * p * np.sqrt(node.num_visits()) / (
            1 + child.num_visits()
        )

        if best_score is None or ucb_score > best_score:
            best_node = child
            best_score = ucb_score
    return best_node
