"""Ewaluacja agentów."""

from mag_bb.eval.ablation import EvalReport, run_ablation
from mag_bb.eval.bots import ALL_BOTS, EVAL_BOTS, EVAL_BOTS_QUICK

__all__ = [
    "ALL_BOTS",
    "EVAL_BOTS",
    "EVAL_BOTS_QUICK",
    "EvalReport",
    "run_ablation",
]
