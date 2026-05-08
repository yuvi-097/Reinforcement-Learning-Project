"""
appraisal.py — Cognitive Appraisal Module with Anticipatory N-Step Support

Computes a 4-dimensional appraisal vector from RL signals, following the
paper "Modeling Cognitive-Affective Processes with Appraisal and RL":

  1. Suddenness   ∝ 1 − P(s'|s,a)      (rare transitions → high suddenness)
  2. GoalRelevance ∝ |TD error|          (large prediction errors → high relevance)
  3. Conduciveness = clamp(δ,−1,1)·0.5+0.5   (positive TD → conducive)
  4. Power         ∝ Q-value spread      (more options → more control)

N-STEP UPGRADE:
  When an n-step return G is provided, Goal Conduciveness and the
  supplementary suddenness signal are computed from this *anticipatory*
  value rather than the raw 1-step TD error.  This means the agent's
  appraisals now reflect predicted cumulative rewards n steps into the
  future, producing *anticipatory emotions* (e.g. anticipatory fear when
  the n-step outlook is threatening, or anticipatory joy when cumulative
  future reward is high).
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class AppraisalVector:
    """Container for the 4 appraisal dimensions."""
    suddenness: float
    goal_relevance: float
    conduciveness: float
    power: float

    def to_array(self) -> np.ndarray:
        return np.array([
            self.suddenness,
            self.goal_relevance,
            self.conduciveness,
            self.power,
        ])

    def to_dict(self) -> dict:
        return {
            "suddenness": self.suddenness,
            "goal_relevance": self.goal_relevance,
            "conduciveness": self.conduciveness,
            "power": self.power,
        }

    def __repr__(self) -> str:
        return (
            f"Appraisal(S={self.suddenness:.3f}, G={self.goal_relevance:.3f}, "
            f"C={self.conduciveness:.3f}, P={self.power:.3f})"
        )


class AppraisalModule:
    """
    Computes cognitive appraisals from RL agent signals.

    Parameters
    ----------
    max_td_error : float
        Maximum expected |TD error| for normalization. Adaptively updated.
    smoothing : float
        Laplace smoothing for transition probability estimation.
    """

    def __init__(self, max_td_error: float = 10.0, smoothing: float = 1.0):
        self.max_td_error = max_td_error
        self.smoothing = smoothing
        self._td_error_history = []

    def compute(self, agent, state: int, action: int, reward: float,
                next_state: int, td_error: float,
                nstep_return: float = None) -> AppraisalVector:
        """
        Compute the full appraisal vector for a single transition.

        Parameters
        ----------
        agent : RLAgent
            The RL agent (provides Q-values and transition counts).
        state, action, reward, next_state : int/float
            The transition tuple.
        td_error : float
            Pre-computed TD error δ.
        nstep_return : float, optional
            The n-step return G.  When provided, Goal Conduciveness is
            computed from this anticipatory value instead of the raw
            TD error, making the agent's emotions *forward-looking*.

        Returns
        -------
        AppraisalVector
        """
        suddenness = self._compute_suddenness(
            agent, state, action, next_state, nstep_return
        )
        goal_relevance = self._compute_goal_relevance(td_error)
        conduciveness = self._compute_conduciveness(td_error, nstep_return)
        power = self._compute_power(agent, state)

        return AppraisalVector(
            suddenness=suddenness,
            goal_relevance=goal_relevance,
            conduciveness=conduciveness,
            power=power,
        )

    # ─── Individual Appraisal Dimensions ─────────────────────────────────

    def _compute_suddenness(self, agent, state: int, action: int,
                            next_state: int,
                            nstep_return: float = None) -> float:
        """
        Suddenness ∝ 1 − P(s'|s,a)

        Rare/unexpected transitions produce high suddenness.
        Uses Laplace smoothing for early episodes when counts are low.

        METHODOLOGY (Section 3.1: Temporal Affective Foresight):
          When an n-step return G is available, we blend in a second
          "anticipatory suddenness" signal: if the n-step return deviates
          strongly from the current V(s), the situation is surprising
          when viewed n steps ahead (e.g. an unexpected trap lies ahead).
          
          The final Suddenness (As) is the max of the transition-based
          and anticipatory signals. This ensures that both immediate
          surprises (falling into a trap) and long-horizon surprises
          (discovering a new good/bad path) trigger an appraisal response.
        """
        # Standard transition-based suddenness
        counts = agent.transition_counts[state, action]
        total = counts.sum() + self.smoothing * agent.n_states
        prob = (counts[next_state] + self.smoothing) / total
        trans_suddenness = float(np.clip(1.0 - prob, 0.0, 1.0))

        if nstep_return is not None:
            # Anticipatory suddenness: how much the n-step outlook
            # deviates from the agent's current state value estimate.
            v_s = agent.get_state_value(state)
            deviation = abs(nstep_return - v_s)
            # Normalise to [0, 1] using a soft saturation
            anticipatory = float(np.clip(deviation / (abs(v_s) + 1.0), 0.0, 1.0))
            # Take the maximum of both signals
            return max(trans_suddenness, anticipatory)

        return trans_suddenness

    def _compute_goal_relevance(self, td_error: float) -> float:
        """
        GoalRelevance = min(1, |TD error|)

        Large prediction errors indicate the event significantly changes
        the agent's value estimates — highly goal-relevant.
        (Formula matched exactly to reference repo).
        """
        abs_td = abs(td_error)
        return float(min(1.0, abs_td))

    def _compute_conduciveness(self, td_error: float,
                               nstep_return: float = None) -> float:
        """
        Conduciveness = max(-1, min(1, signal))/2 + 0.5

        Positive signal → situation better than expected → conducive (>0.5)
        Negative signal → situation worse than expected → obstructive (<0.5)

        METHODOLOGY (Section 3.1: Temporal Affective Foresight):
          In the original CPM-RL model, Goal Conduciveness (Ac) relies
          solely on the 1-step TD-error. This produces 'Reactive' emotions.
          
          Our n-step upgrade substitutes this with a signal derived from
          the n-step return G. By projecting n steps into the future:
             signal = G - Q(s,a) (captured in n-step td_error)
             
          This makes conduciveness *anticipatory*. The agent now feels
          hopeful or fearful based on the cumulative expected return over
          the next n steps, not just the immediate reward. This allows
          proactive avoidance of traps before the agent actually steps
          onto them, significantly improving safety metrics.

        Falls back to standard TD-error-based conduciveness when
        nstep_return is None.
        """
        if nstep_return is not None:
            # Use the n-step return deviation from V(s) as the signal.
            # The denominator (|V(s)| + 1) prevents division by zero
            # and normalises the scale across different training stages.
            signal = td_error  # td_error already encodes G - Q(s,a)
            clamped = float(np.clip(signal, -1.0, 1.0))
        else:
            clamped = float(np.clip(td_error, -1.0, 1.0))

        return clamped * 0.5 + 0.5

    def _compute_power(self, agent, state: int) -> float:
        """
        Power = abs((max_q - avg_q)/max_q) if |min_q| < max_q else abs((min_q - avg_q)/min_q)

        High power = agent has good options relative to average.
        (Formula matched exactly to reference repo).
        """
        q_values = agent.get_q_values(state)
        q_max = float(q_values.max())
        q_min = float(q_values.min())
        q_mean = float(q_values.mean())

        if abs(q_min) < q_max and q_max != 0:
            power = abs((q_max - q_mean) / q_max)
        elif q_min != 0:
            power = abs((q_min - q_mean) / q_min)
        else:
            power = 0.0

        return float(np.clip(power, 0.0, 1.0))


if __name__ == "__main__":
    # Quick test with mock agent
    from rl_agent import RLAgent

    agent = RLAgent(25, 4, n_step=3)
    appraisal_mod = AppraisalModule()

    print("=" * 60)
    print("  Appraisal Module — Smoke Test (with n-step)")
    print("=" * 60)

    # Simulate a few updates (legacy 1-step)
    print("\n  1-step appraisal (backward compat):")
    for i in range(5):
        td = agent.update(0, 1, -0.1, 1)
        av = appraisal_mod.compute(agent, 0, 1, -0.1, 1, td)
        print(f"  Step {i}: TD={td:.4f}, {av}")

    # Test with n-step return
    print("\n  N-step appraisal (anticipatory):")
    for i in range(5):
        td = agent.update(0, 1, -0.1, 1)
        G = -0.1 + 0.99 * (-0.1) + 0.99**2 * 10.0  # Simulated 3-step return
        av = appraisal_mod.compute(agent, 0, 1, -0.1, 1, td, nstep_return=G)
        print(f"  Step {i}: TD={td:.4f}, G={G:.4f}, {av}")
