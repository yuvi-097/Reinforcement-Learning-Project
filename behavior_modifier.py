"""
behavior_modifier.py -- Emotion-Driven Policy Modulation

Dynamically adjusts the RL agent's hyperparameters (epsilon, alpha)
based on the current predicted emotion, creating biologically-inspired
behavioral adaptation.
"""

import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from dataclasses import dataclass


@dataclass
class BehaviorModification:
    """Record of what was modified and why."""
    emotion: str
    epsilon_before: float
    epsilon_after: float
    alpha_before: float
    alpha_after: float
    description: str


# ─── Emotion → Behavior Mapping ──────────────────────────────────────────────

EMOTION_EFFECTS = {
    # emotion: (epsilon_multiplier, alpha_multiplier, description)
    "fear": (
        0.50, 1.0,
        "Fear: Reduce exploration (play safe, exploit known paths)"
    ),
    "anger": (
        1.30, 1.0,
        "Anger: Increase exploration (aggressive, risk-taking behavior)"
    ),
    "rage": (
        1.40, 1.0,
        "Rage: Strongly increase exploration (reckless risk-taking)"
    ),
    "boredom": (
        1.80, 1.0,
        "Boredom: Strongly increase exploration (seek novelty)"
    ),
    "joy": (
        0.80, 1.0,
        "Joy: Slight reduction in exploration (stabilize good policy)"
    ),
    "happiness": (
        0.85, 1.0,
        "Happiness: Slight stabilization of current policy"
    ),
    "pride": (
        0.75, 1.0,
        "Pride: Confident, exploit current strong policy"
    ),
    "despair": (
        1.0, 0.60,
        "Despair: Reduce learning rate (low motivation to learn)"
    ),
    "sadness": (
        1.0, 0.80,
        "Sadness: Mildly reduce learning rate"
    ),
    "anxiety": (
        0.70, 0.90,
        "Anxiety: Reduce exploration + slight learning rate reduction"
    ),
    "shame": (
        0.85, 0.85,
        "Shame: Withdraw — reduce both exploration and learning"
    ),
    "irritation": (
        1.15, 1.0,
        "Irritation: Slight increase in exploration (restlessness)"
    ),
}


class BehaviorModifier:
    """
    Modifies agent hyperparameters based on the predicted emotion.

    The modifier works on a per-step basis:
      1. Reset agent to base parameters
      2. Apply emotion effect (multiplicative adjustment)
      3. Clamp to valid ranges

    Parameters
    ----------
    epsilon_min : float
        Minimum allowed epsilon after modification.
    epsilon_max : float
        Maximum allowed epsilon after modification.
    alpha_min : float
        Minimum allowed alpha after modification.
    """

    def __init__(self, epsilon_min: float = 0.01, epsilon_max: float = 1.0,
                 alpha_min: float = 0.005):
        self.epsilon_min = epsilon_min
        self.epsilon_max = epsilon_max
        self.alpha_min = alpha_min

        # Statistics
        self.modification_history = []

    def modify(self, agent, emotion: str) -> BehaviorModification:
        """
        Apply emotion-driven modification to agent's hyperparameters.

        Parameters
        ----------
        agent : QLearningAgent
            Agent whose parameters will be modified in-place.
        emotion : str
            Current predicted emotion.

        Returns
        -------
        BehaviorModification
            Record of the modification applied.
        """
        eps_before = agent.epsilon
        alpha_before = agent.alpha

        if emotion in EMOTION_EFFECTS:
            eps_mult, alpha_mult, description = EMOTION_EFFECTS[emotion]
        else:
            eps_mult, alpha_mult, description = 1.0, 1.0, f"Neutral ({emotion})"

        # Apply multiplicative modification
        new_epsilon = agent.base_epsilon * eps_mult
        new_alpha = agent.base_alpha * alpha_mult

        # Clamp to valid ranges
        agent.epsilon = float(np.clip(new_epsilon, self.epsilon_min, self.epsilon_max))
        agent.alpha = float(np.clip(new_alpha, self.alpha_min, 1.0))

        mod = BehaviorModification(
            emotion=emotion,
            epsilon_before=eps_before,
            epsilon_after=agent.epsilon,
            alpha_before=alpha_before,
            alpha_after=agent.alpha,
            description=description,
        )

        self.modification_history.append(mod)
        return mod

    def get_summary_stats(self) -> dict:
        """Return summary statistics of all modifications."""
        if not self.modification_history:
            return {}

        from collections import Counter
        emotion_counts = Counter(m.emotion for m in self.modification_history)
        avg_eps_change = np.mean([
            abs(m.epsilon_after - m.epsilon_before)
            for m in self.modification_history
        ])
        avg_alpha_change = np.mean([
            abs(m.alpha_after - m.alpha_before)
            for m in self.modification_history
        ])

        return {
            "total_modifications": len(self.modification_history),
            "emotion_counts": dict(emotion_counts),
            "avg_epsilon_change": avg_eps_change,
            "avg_alpha_change": avg_alpha_change,
        }


if __name__ == "__main__":
    from rl_agent import QLearningAgent

    agent = QLearningAgent(25, 4, epsilon=0.5, alpha=0.1)
    modifier = BehaviorModifier()

    for emotion in ["fear", "boredom", "joy", "rage", "despair"]:
        agent.epsilon = agent.base_epsilon
        agent.alpha = agent.base_alpha
        mod = modifier.modify(agent, emotion)
        print(f"  {emotion:12s} → ε: {mod.epsilon_before:.3f}→{mod.epsilon_after:.3f}, "
              f"α: {mod.alpha_before:.3f}→{mod.alpha_after:.3f} | {mod.description}")
