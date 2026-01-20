"""
DeepAgent Mutator agent wrapper.
Delegates to the shared DeepAgent generator mutation implementation.
Placed in true_deepagent namespace so selector can import directly.
"""
from typing import Dict

from true_deepagent.generator import deep_mutate_problem


def mutate_problem(
    prob: Dict,
    mode: str = "hard",
    difficulty_label: str = "hard",
    target_diff: float = 9.0,
) -> Dict:
    """Create a mutated child using the DeepAgent generator."""
    return deep_mutate_problem(
        prob,
        mode=mode,
        difficulty_label=difficulty_label,
        target_diff=target_diff,
    )
