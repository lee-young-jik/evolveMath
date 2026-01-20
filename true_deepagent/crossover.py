"""
DeepAgent Crossover agent wrapper.
Delegates to the shared DeepAgent generator crossover implementation.
Placed in true_deepagent namespace so selector can import directly.
"""
from typing import Dict

from true_deepagent.generator import deep_crossover_problems


def crossover_problems(
    prob1: Dict,
    prob2: Dict,
    mode: str = "hard",
    difficulty_label: str = "hard",
    target_diff: float = 9.0,
    use_research: bool = False,
) -> Dict:
    """Create a crossover child using the DeepAgent generator."""
    return deep_crossover_problems(
        prob1,
        prob2,
        mode=mode,
        difficulty_label=difficulty_label,
        target_diff=target_diff,
    )
