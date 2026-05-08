"""
environment.py — Three Grid-World MDP Environments for Emotion-Aware RL

Implements:
  1. GoalReachingEnv    — Simple goal-reaching with step penalties
  2. UnexpectedFailureEnv — Stochastic traps that teleport agent back
  3. ControllableObstacleEnv — Movable obstacles with risk/reward trade-offs

Each environment follows a common interface:
  reset() -> state
  step(action) -> (next_state, reward, done, info)
  get_transition_probs(s, a) -> dict[int, float]
"""

import numpy as np
from abc import ABC, abstractmethod


class BaseEnvironment(ABC):
    """Abstract base class for grid-world environments."""

    ACTIONS = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}
    ACTION_DELTAS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}

    def __init__(self, rows: int, cols: int, name: str = "BaseEnv"):
        self.rows = rows
        self.cols = cols
        self.n_states = rows * cols
        self.n_actions = 4
        self.name = name
        self.state = 0
        self.done = False
        self.step_count = 0
        self.max_steps = 200

        # Transition counts for estimating P(s'|s,a)
        self.transition_counts = np.zeros(
            (self.n_states, self.n_actions, self.n_states), dtype=np.float64
        )

    def _pos_to_state(self, row: int, col: int) -> int:
        return row * self.cols + col

    def _state_to_pos(self, state: int) -> tuple:
        return divmod(state, self.cols)

    def _is_valid(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def _move(self, state: int, action: int) -> int:
        """Return next state from a deterministic move (before stochasticity)."""
        row, col = self._state_to_pos(state)
        dr, dc = self.ACTION_DELTAS[action]
        nr, nc = row + dr, col + dc
        if self._is_valid(nr, nc):
            return self._pos_to_state(nr, nc)
        return state  # Wall bounce

    def record_transition(self, s: int, a: int, s_next: int):
        """Update transition frequency table."""
        self.transition_counts[s, a, s_next] += 1

    def get_transition_probs(self, s: int, a: int) -> dict:
        """Estimated transition probabilities from recorded counts."""
        counts = self.transition_counts[s, a]
        total = counts.sum()
        if total == 0:
            return {s: 1.0}  # No data: assume self-loop
        probs = {}
        for s_next in range(self.n_states):
            if counts[s_next] > 0:
                probs[s_next] = counts[s_next] / total
        return probs

    def get_transition_prob(self, s: int, a: int, s_next: int) -> float:
        """P(s'|s,a) estimated from transition counts."""
        counts = self.transition_counts[s, a]
        total = counts.sum()
        if total == 0:
            return 0.0
        return counts[s_next] / total

    @abstractmethod
    def reset(self) -> int:
        pass

    @abstractmethod
    def step(self, action: int) -> tuple:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Environment 1: Goal-Reaching
# ─────────────────────────────────────────────────────────────────────────────

class GoalReachingEnv(BaseEnvironment):
    """
    5x5 grid. Agent starts at (0,0), goal at (4,4).
    Reward: -0.1 per step, +10 at goal.
    Deterministic transitions.
    """

    def __init__(self):
        super().__init__(5, 5, name="GoalReaching")
        self.start_state = self._pos_to_state(0, 0)
        self.goal_state = self._pos_to_state(4, 4)

    def reset(self) -> int:
        self.state = self.start_state
        self.done = False
        self.step_count = 0
        return self.state

    def step(self, action: int) -> tuple:
        if self.done:
            return self.state, 0.0, True, {"info": "Episode already done"}

        self.step_count += 1
        next_state = self._move(self.state, action)
        reward = -0.1

        info = {"event": "step"}
        if next_state == self.goal_state:
            reward = 10.0
            self.done = True
            info["event"] = "goal_reached"

        if self.step_count >= self.max_steps:
            self.done = True
            info["event"] = "timeout"

        self.record_transition(self.state, action, next_state)
        self.state = next_state
        return next_state, reward, self.done, info


# ─────────────────────────────────────────────────────────────────────────────
# Environment 2: Unexpected Failure
# ─────────────────────────────────────────────────────────────────────────────

class UnexpectedFailureEnv(BaseEnvironment):
    """
    5x5 grid with random trap tiles. Stepping on a trap has a probability
    of teleporting the agent back to start with a large negative reward.
    This creates high-suddenness events for the appraisal module.
    """

    TRAP_PROBABILITY = 0.7  # Chance of trap activating when stepped on

    def __init__(self, n_traps: int = 4, seed: int = 42):
        super().__init__(5, 5, name="UnexpectedFailure")
        self.start_state = self._pos_to_state(0, 0)
        self.goal_state = self._pos_to_state(4, 4)
        self.rng = np.random.RandomState(seed)

        # Place traps randomly (avoid start and goal)
        all_states = list(range(self.n_states))
        all_states.remove(self.start_state)
        all_states.remove(self.goal_state)
        self.rng.shuffle(all_states)
        self.trap_states = set(all_states[:n_traps])

    def reset(self) -> int:
        self.state = self.start_state
        self.done = False
        self.step_count = 0
        return self.state

    def step(self, action: int) -> tuple:
        if self.done:
            return self.state, 0.0, True, {"info": "Episode already done"}

        self.step_count += 1
        next_state = self._move(self.state, action)
        reward = -0.1
        info = {"event": "step"}

        # Check trap activation
        if next_state in self.trap_states and self.rng.random() < self.TRAP_PROBABILITY:
            reward = -5.0
            info["event"] = "trap_activated"
            info["trap_state"] = next_state
            actual_next = self.start_state  # Teleport back
            self.record_transition(self.state, action, actual_next)
            self.state = actual_next
        else:
            if next_state == self.goal_state:
                reward = 10.0
                self.done = True
                info["event"] = "goal_reached"
            self.record_transition(self.state, action, next_state)
            self.state = next_state

        if self.step_count >= self.max_steps:
            self.done = True
            info["event"] = "timeout"

        return self.state, reward, self.done, info


# ─────────────────────────────────────────────────────────────────────────────
# Environment 3: Controllable Obstacle
# ─────────────────────────────────────────────────────────────────────────────

class ControllableObstacleEnv(BaseEnvironment):
    """
    6x6 grid with wall obstacles and two paths:
      - Safe path:  longer, lower risk, moderate reward
      - Risky path: shorter, wall gaps with penalty zones, higher potential reward

    Agent can choose its route, providing a sense of "control" (power appraisal).
    """

    def __init__(self):
        super().__init__(6, 6, name="ControllableObstacle")
        self.start_state = self._pos_to_state(0, 0)
        self.goal_state = self._pos_to_state(5, 5)

        # Walls — impassable cells
        self.walls = {
            self._pos_to_state(1, 2),
            self._pos_to_state(2, 2),
            self._pos_to_state(3, 2),
            self._pos_to_state(3, 3),
        }

        # Penalty zones — risky shortcut tiles
        self.penalty_zones = {
            self._pos_to_state(1, 4): -2.0,
            self._pos_to_state(2, 4): -2.0,
        }

        # Bonus zone — reward for taking risky path
        self.bonus_zones = {
            self._pos_to_state(1, 5): 3.0,
        }

        self.rng = np.random.RandomState(42)

    def _move(self, state: int, action: int) -> int:
        """Override to block movement into walls."""
        row, col = self._state_to_pos(state)
        dr, dc = self.ACTION_DELTAS[action]
        nr, nc = row + dr, col + dc
        next_s = self._pos_to_state(nr, nc) if self._is_valid(nr, nc) else state
        if next_s in self.walls:
            return state  # Blocked by wall
        return next_s

    def reset(self) -> int:
        self.state = self.start_state
        self.done = False
        self.step_count = 0
        return self.state

    def step(self, action: int) -> tuple:
        if self.done:
            return self.state, 0.0, True, {"info": "Episode already done"}

        self.step_count += 1
        next_state = self._move(self.state, action)
        reward = -0.1
        info = {"event": "step"}

        # Penalty zones
        if next_state in self.penalty_zones:
            reward += self.penalty_zones[next_state]
            info["event"] = "penalty_zone"

        # Bonus zones
        if next_state in self.bonus_zones:
            reward += self.bonus_zones[next_state]
            info["event"] = "bonus_zone"

        # Goal
        if next_state == self.goal_state:
            reward = 10.0
            self.done = True
            info["event"] = "goal_reached"

        if self.step_count >= self.max_steps:
            self.done = True
            info["event"] = "timeout"

        self.record_transition(self.state, action, next_state)
        self.state = next_state
        return next_state, reward, self.done, info


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def create_all_environments() -> list:
    """Return list of all environment instances."""
    return [GoalReachingEnv(), UnexpectedFailureEnv(), ControllableObstacleEnv()]


if __name__ == "__main__":
    # Quick smoke test
    for env in create_all_environments():
        s = env.reset()
        total_r = 0
        for _ in range(50):
            a = np.random.randint(env.n_actions)
            s, r, done, info = env.step(a)
            total_r += r
            if done:
                break
        print(f"{env.name}: total_reward={total_r:.2f}, steps={env.step_count}, done={done}")
