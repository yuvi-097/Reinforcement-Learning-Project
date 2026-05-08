"""
rl_agent.py — Multi-Algorithm RL Agent with N-Step Bootstrapping & Boredom Exploration

Supports three TD algorithms:
  - Q-Learning  (off-policy, uses max_a' Q(s',a'))
  - SARSA       (on-policy,  uses Q(s', a'_actual))
  - Expected SARSA (uses E_π[Q(s', ·)] under ε-greedy)

N-step bootstrapping generalises the 1-step TD update:
  G = R_{t} + γ·R_{t+1} + … + γ^{n-1}·R_{t+n-1} + γ^n · Q_bootstrap(s_{t+n})

The n-step return G is also exposed to the appraisal module so that
Goal Conduciveness and Suddenness become *anticipatory* — the agent's
emotions now reflect predicted rewards n steps into the future, not
just the immediate transition.

Boredom-driven exploration (Section 3.3 of paper):
  If the Suddenness appraisal (As) remains below 0.05 for more than
  15 consecutive steps (the agent is not learning anything new and
  the environment has become fully predictable), epsilon is temporarily
  increased by a factor of 1.5x.  This prevents the agent from getting
  stuck in safe-but-suboptimal loops.  Once a high-suddenness event
  (As > 0.5) occurs, epsilon resets to its base decay value.

Methodology Note (for paper):
  The three innovations — n-step foresight, multi-algorithm profiles,
  and boredom-driven exploration — work synergistically:
    1. N-step returns give the agent "temporal affective foresight"
    2. Algorithm choice determines the agent's risk personality
    3. Boredom prevents convergence to local optima
"""

import numpy as np
from collections import deque


class RLAgent:
    """
    Tabular RL agent supporting Q-Learning, SARSA, and Expected SARSA
    with configurable n-step bootstrapping and boredom-driven exploration.

    Parameters
    ----------
    n_states : int
        Number of discrete states.
    n_actions : int
        Number of discrete actions.
    alpha : float
        Learning rate.
    gamma : float
        Discount factor.
    epsilon : float
        Exploration rate for ε-greedy policy.
    algorithm : str
        One of 'q_learning', 'sarsa', 'expected_sarsa'.
    n_step : int
        Number of steps for n-step bootstrapping (1 = standard TD).
    boredom_threshold : int
        Number of consecutive low-suddenness steps before boredom kicks in.
    boredom_suddenness_low : float
        Suddenness values below this are considered "boring".
    boredom_suddenness_high : float
        Suddenness above this resets the boredom state.
    boredom_epsilon_multiplier : float
        Multiply epsilon by this when boredom is active.
    """

    VALID_ALGORITHMS = ("q_learning", "sarsa", "expected_sarsa")

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        algorithm: str = "q_learning",
        n_step: int = 1,
        boredom_threshold: int = 15,
        boredom_suddenness_low: float = 0.05,
        boredom_suddenness_high: float = 0.5,
        boredom_epsilon_multiplier: float = 1.5,
    ):
        assert algorithm in self.VALID_ALGORITHMS, (
            f"algorithm must be one of {self.VALID_ALGORITHMS}, got '{algorithm}'"
        )
        assert n_step >= 1, "n_step must be >= 1"

        self.n_states = n_states
        self.n_actions = n_actions

        # ── Algorithm selection ──────────────────────────────────────────
        self.algorithm = algorithm

        # ── Hyperparameters (can be modified by BehaviorModifier) ─────────
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        # Base values (saved for resetting after emotion modulation)
        self.base_alpha = alpha
        self.base_epsilon = epsilon

        # ── Q-table ──────────────────────────────────────────────────────
        self.q_table = np.zeros((n_states, n_actions), dtype=np.float64)

        # ── Transition frequency: N[s, a, s'] — how often (s,a) led to s'
        self.transition_counts = np.zeros(
            (n_states, n_actions, n_states), dtype=np.float64
        )

        # ── N-step bootstrapping ─────────────────────────────────────────
        # The n-step buffer stores tuples of (state, action, reward).
        # Once we have n transitions, we compute the n-step return and
        # update the Q-value for the oldest entry in the buffer.
        self.n_step = n_step
        self._nstep_buffer = deque(maxlen=n_step)
        self._last_nstep_return = 0.0   # Exposed for appraisal module

        # ── Boredom-driven exploration ───────────────────────────────────
        # METHODOLOGY: Boredom as an exploration signal.
        # In the CPM-RL framework, Suddenness (As) measures how
        # unexpected a transition is: As = 1 - P(s'|s,a).
        # When As stays below a threshold (0.05) for more than 15
        # consecutive steps, the agent has entered a fully predictable
        # region of the MDP and is no longer learning.  We model this
        # as "boredom" — a meta-cognitive state that temporarily
        # increases epsilon by 1.5x to drive the agent toward
        # unexplored state-action pairs.
        #
        # This is inspired by curiosity-driven exploration (Pathak et
        # al., 2017) but uses the existing appraisal signal rather
        # than a separate prediction error network.
        self.boredom_threshold = boredom_threshold
        self.boredom_suddenness_low = boredom_suddenness_low
        self.boredom_suddenness_high = boredom_suddenness_high
        self.boredom_epsilon_multiplier = boredom_epsilon_multiplier
        self.low_suddenness_counter = 0
        self.boredom_active = False

        # ── Statistics ───────────────────────────────────────────────────
        self.total_updates = 0
        self.cumulative_td_error = 0.0

    # ─── Action Selection ────────────────────────────────────────────────

    def choose_action(self, state: int) -> int:
        """ε-greedy action selection."""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.q_table[state]))

    # ─── Bootstrap Target ────────────────────────────────────────────────

    def _bootstrap_value(self, next_state: int, next_action: int = None) -> float:
        """
        Compute the bootstrap target for the given algorithm.

        - Q-Learning:      max_a' Q(s', a')
        - SARSA:            Q(s', a'_actual)   (next_action must be provided)
        - Expected SARSA:   Σ_a π(a|s') · Q(s', a)  under ε-greedy
        """
        if self.algorithm == "q_learning":
            return float(np.max(self.q_table[next_state]))

        elif self.algorithm == "sarsa":
            assert next_action is not None, (
                "SARSA requires next_action to be provided"
            )
            return float(self.q_table[next_state, next_action])

        elif self.algorithm == "expected_sarsa":
            # ε-greedy expected value:
            #   E[Q(s', ·)] = ε/|A| · Σ_a Q(s',a) + (1-ε) · max_a Q(s',a)
            q_vals = self.q_table[next_state]
            n_a = self.n_actions
            expected = (self.epsilon / n_a) * q_vals.sum() + \
                       (1 - self.epsilon) * q_vals.max()
            return float(expected)

        raise ValueError(f"Unknown algorithm: {self.algorithm}")

    # ─── N-Step Episode Management ───────────────────────────────────────

    def begin_episode(self):
        """Call at the start of each episode to reset the n-step buffer."""
        self._nstep_buffer.clear()
        self.low_suddenness_counter = 0
        self.boredom_active = False

    def store_transition(self, state: int, action: int, reward: float):
        """
        Push a (state, action, reward) tuple into the n-step buffer.
        This should be called BEFORE compute_nstep_update().
        """
        self._nstep_buffer.append((state, action, reward))

    def compute_nstep_update(
        self, next_state: int, next_action: int = None
    ) -> tuple:
        """
        If the buffer is full (n entries), compute the n-step return and
        apply the TD update to the *oldest* entry.

        Returns
        -------
        (td_error, nstep_return) if an update was performed,
        (None, None)            if the buffer is not yet full.
        """
        if len(self._nstep_buffer) < self.n_step:
            return None, None

        # ── Compute n-step return ────────────────────────────────────────
        # G = R_t + γ·R_{t+1} + … + γ^{n-1}·R_{t+n-1} + γ^n · Q_boot
        G = 0.0
        for k, (_, _, r) in enumerate(self._nstep_buffer):
            G += (self.gamma ** k) * r

        # Add the bootstrap value from the state *after* the last buffered
        # transition (i.e. the current next_state).
        G += (self.gamma ** self.n_step) * self._bootstrap_value(
            next_state, next_action
        )

        # The update targets the oldest entry in the buffer
        s0, a0, _ = self._nstep_buffer[0]
        current_q = self.q_table[s0, a0]
        td_error = G - current_q

        # ── Apply Q-table update ─────────────────────────────────────────
        self.q_table[s0, a0] += self.alpha * td_error

        # Track transition frequency for the oldest transition
        # (s0, a0) -> next state is the second entry's state (or next_state
        # if n_step == 1).
        if len(self._nstep_buffer) > 1:
            s1 = self._nstep_buffer[1][0]
        else:
            s1 = next_state
        self.transition_counts[s0, a0, s1] += 1

        # Statistics
        self.total_updates += 1
        self.cumulative_td_error += abs(td_error)

        # Store for appraisal module access
        self._last_nstep_return = G

        # Remove the oldest transition (slide the window forward)
        self._nstep_buffer.popleft()

        return td_error, G

    def flush_buffer(self, terminal_state: int, next_action: int = None):
        """
        At episode end, drain remaining buffer entries with progressively
        shorter n-step returns (no bootstrap for terminal states).

        For the last transition in a terminal episode, G is purely the
        sum of remaining discounted rewards (γ^n · Q_boot = 0).
        """
        # Process remaining entries with shrinking horizons
        while self._nstep_buffer:
            G = 0.0
            for k, (_, _, r) in enumerate(self._nstep_buffer):
                G += (self.gamma ** k) * r
            # No bootstrap for terminal — the episode ended

            s0, a0, _ = self._nstep_buffer[0]
            current_q = self.q_table[s0, a0]
            td_error = G - current_q
            self.q_table[s0, a0] += self.alpha * td_error

            # Track transition
            if len(self._nstep_buffer) > 1:
                s1 = self._nstep_buffer[1][0]
            else:
                s1 = terminal_state
            self.transition_counts[s0, a0, s1] += 1

            self.total_updates += 1
            self.cumulative_td_error += abs(td_error)
            self._last_nstep_return = G

            self._nstep_buffer.popleft()

    # ─── Legacy 1-step update (backward compatibility) ───────────────────

    def get_td_error(self, state: int, action: int, reward: float,
                     next_state: int) -> float:
        """
        Compute raw 1-step TD error (Q-Learning style):
            δ = reward + γ · max_a' Q(s', a') − Q(s, a)
        """
        current_q = self.q_table[state, action]
        max_next_q = np.max(self.q_table[next_state])
        td_error = reward + self.gamma * max_next_q - current_q
        return td_error

    def update(self, state: int, action: int, reward: float,
               next_state: int) -> float:
        """
        Legacy 1-step Q-learning update. Returns TD error.
        Provided for backward compatibility with code that doesn't
        use the n-step interface.
        """
        td_error = self.get_td_error(state, action, reward, next_state)
        self.q_table[state, action] += self.alpha * td_error
        self.transition_counts[state, action, next_state] += 1
        self.total_updates += 1
        self.cumulative_td_error += abs(td_error)
        return td_error

    # ─── Boredom-Driven Exploration ──────────────────────────────────────

    def update_boredom(self, suddenness: float):
        """
        Track consecutive low-suddenness steps and manage boredom state.

        If suddenness stays below `boredom_suddenness_low` for more than
        `boredom_threshold` consecutive steps, the agent enters a "bored"
        state and its epsilon is temporarily boosted to encourage
        exploration of unvisited states.

        When a high-suddenness event (As > boredom_suddenness_high) occurs,
        boredom is reset and epsilon returns to its base decay value.

        Parameters
        ----------
        suddenness : float
            The current Suddenness appraisal value As ∈ [0, 1].
        """
        if suddenness < self.boredom_suddenness_low:
            self.low_suddenness_counter += 1

            # ── Trigger boredom if counter exceeds threshold ─────────────
            if (self.low_suddenness_counter > self.boredom_threshold
                    and not self.boredom_active):
                self.boredom_active = True
                # Boost epsilon to encourage novel exploration
                self.epsilon = min(
                    1.0,
                    self.base_epsilon * self.boredom_epsilon_multiplier
                )

        elif suddenness > self.boredom_suddenness_high:
            # ── High suddenness event → reset boredom ────────────────────
            self.low_suddenness_counter = 0
            if self.boredom_active:
                self.boredom_active = False
                # Restore epsilon to its normal base decay value
                self.epsilon = self.base_epsilon

    # ─── Accessors for Appraisal Module ──────────────────────────────────

    def get_nstep_return(self) -> float:
        """Return the most recently computed n-step return G.
        Used by the appraisal module to compute anticipatory emotions."""
        return self._last_nstep_return

    def get_q_values(self, state: int) -> np.ndarray:
        """Return Q-values for all actions in given state."""
        return self.q_table[state].copy()

    def get_transition_prob(self, state: int, action: int,
                            next_state: int) -> float:
        """Estimated P(s'|s,a) from transition counts."""
        counts = self.transition_counts[state, action]
        total = counts.sum()
        if total == 0:
            return 0.0
        return counts[next_state] / total

    def get_state_value(self, state: int) -> float:
        """V(s) = max_a Q(s,a)."""
        return float(np.max(self.q_table[state]))

    # ─── Reset & Utilities ───────────────────────────────────────────────

    def reset_hyperparams(self):
        """Reset epsilon and alpha to base values (called before emotion
        modulation each step)."""
        self.epsilon = self.base_epsilon
        self.alpha = self.base_alpha

    def decay_epsilon(self, decay_rate: float = 0.995,
                      min_epsilon: float = 0.01):
        """Apply epsilon decay at end of episode."""
        self.base_epsilon = max(min_epsilon, self.base_epsilon * decay_rate)
        self.epsilon = self.base_epsilon

    def copy(self) -> "RLAgent":
        """Deep copy of the agent (for comparison experiments)."""
        new_agent = RLAgent(
            self.n_states, self.n_actions,
            self.base_alpha, self.gamma, self.base_epsilon,
            algorithm=self.algorithm,
            n_step=self.n_step,
        )
        new_agent.q_table = self.q_table.copy()
        new_agent.transition_counts = self.transition_counts.copy()
        new_agent.total_updates = self.total_updates
        new_agent.cumulative_td_error = self.cumulative_td_error
        return new_agent

    def __repr__(self) -> str:
        return (
            f"RLAgent(algo={self.algorithm}, n_step={self.n_step}, "
            f"states={self.n_states}, actions={self.n_actions}, "
            f"α={self.alpha:.4f}, γ={self.gamma}, ε={self.epsilon:.4f}, "
            f"boredom={'ON' if self.boredom_active else 'off'})"
        )


# ─── Backward Compatibility Alias ────────────────────────────────────────────
# Existing code that imports QLearningAgent will continue to work unchanged.
QLearningAgent = RLAgent


if __name__ == "__main__":
    print("=" * 60)
    print("  RLAgent — Smoke Test (all algorithms + n-step)")
    print("=" * 60)

    for algo in RLAgent.VALID_ALGORITHMS:
        for n in [1, 3]:
            agent = RLAgent(n_states=25, n_actions=4, algorithm=algo, n_step=n)
            print(f"\n{agent}")

            agent.begin_episode()
            # Simulate a short trajectory
            states = [0, 1, 2, 3, 4]
            actions = [1, 2, 0, 3]
            rewards = [-0.1, -0.1, -5.0, 10.0]

            for i in range(len(actions)):
                s, a, r = states[i], actions[i], rewards[i]
                ns = states[i + 1]
                na = actions[i + 1] if i + 1 < len(actions) else 0

                agent.store_transition(s, a, r)
                td, G = agent.compute_nstep_update(ns, na)
                if td is not None:
                    print(f"  Step {i}: δ={td:.4f}, G={G:.4f}")

            # Flush remaining buffer at episode end
            agent.flush_buffer(terminal_state=states[-1])
            print(f"  Q(0,1) = {agent.q_table[0, 1]:.4f}")
            print(f"  Last G = {agent.get_nstep_return():.4f}")

    # Boredom test
    print("\n" + "=" * 60)
    print("  Boredom-Driven Exploration Test")
    print("=" * 60)
    agent = RLAgent(n_states=25, n_actions=4, epsilon=0.3)
    print(f"  Initial ε = {agent.epsilon:.3f}")
    for i in range(15):
        agent.update_boredom(0.05)  # Low suddenness
    print(f"  After 15 boring steps: boredom={agent.boredom_active}, ε={agent.epsilon:.3f}")
    agent.update_boredom(0.8)  # High suddenness event
    print(f"  After surprising event: boredom={agent.boredom_active}, ε={agent.epsilon:.3f}")
