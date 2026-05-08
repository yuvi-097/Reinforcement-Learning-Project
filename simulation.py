"""
simulation.py -- Multi-Episode Simulation Engine (Upgraded)

Runs the full emotion-aware RL loop:
  Environment -> Agent -> Appraisal -> Emotion -> Behavior Modifier

Supports:
  - Multi-algorithm (Q-Learning, SARSA, Expected SARSA)
  - N-step bootstrapping with anticipatory appraisals
  - Boredom-driven dynamic exploration
  - Trap tracking for safety comparison

Logs every transition for analysis and visualization.
"""

import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from collections import Counter
from typing import Optional

from environment import BaseEnvironment
from rl_agent import RLAgent, QLearningAgent
from appraisal import AppraisalModule
from emotion_model import EmotionPredictor
from behavior_modifier import BehaviorModifier


@dataclass
class EpisodeLog:
    """Log for a single episode."""
    episode: int
    total_reward: float
    steps: int
    avg_td_error: float
    final_epsilon: float
    final_alpha: float
    emotion_counts: dict
    dominant_emotion: str
    reached_goal: bool
    traps_hit: int = 0


@dataclass
class SimulationResult:
    """Container for all simulation data."""
    env_name: str
    n_episodes: int
    use_emotions: bool
    step_data: pd.DataFrame       # Per-step data
    episode_data: pd.DataFrame    # Per-episode summary
    episode_logs: list = field(default_factory=list)
    algorithm: str = "q_learning"
    n_step: int = 1

    def summary(self) -> str:
        ed = self.episode_data
        algo_str = f"{self.algorithm} (n={self.n_step})"
        return (
            f"[{self.env_name}] {'Emotion-Aware' if self.use_emotions else 'Baseline'}"
            f" | {algo_str}\n"
            f"  Episodes: {self.n_episodes}\n"
            f"  Avg Reward: {ed['total_reward'].mean():.2f} ± {ed['total_reward'].std():.2f}\n"
            f"  Goal Rate:  {ed['reached_goal'].mean() * 100:.1f}%\n"
            f"  Avg Steps:  {ed['steps'].mean():.1f}\n"
        )


def run_simulation(
    env: BaseEnvironment,
    agent: RLAgent,
    n_episodes: int = 500,
    use_emotions: bool = True,
    use_behavior_mod: bool = True,
    emotion_mode: str = "svm",
    verbose: bool = True,
    print_every: int = 50,
) -> SimulationResult:
    """
    Run multi-episode simulation with optional emotion-aware behavior.

    The simulation loop is upgraded to support:
      - N-step bootstrapping: transitions are buffered and the n-step
        return G is computed before updating the Q-table.
      - SARSA compatibility: next_action is chosen *before* the update
        so that on-policy algorithms use the action the agent will
        actually take.
      - Boredom-driven exploration: the agent's exploration rate is
        dynamically boosted when the environment becomes predictable.

    Parameters
    ----------
    env : BaseEnvironment
        The environment to train in.
    agent : RLAgent
        The RL agent (supports algorithm, n_step, boredom).
    n_episodes : int
        Number of training episodes.
    use_emotions : bool
        If True, compute appraisal → emotion prediction each step.
    use_behavior_mod : bool
        If True AND use_emotions is True, the BehaviorModifier will
        adjust agent hyperparameters (epsilon, alpha) based on the
        predicted emotion.  Set to False for ABLATION studies where
        emotions are computed/logged but do NOT affect the policy.
    emotion_mode : str
        'rule', 'svm', or 'ensemble' for emotion prediction.
    verbose : bool
        Print progress updates.
    print_every : int
        Print frequency for episode summaries.

    Returns
    -------
    SimulationResult
    """
    # Initialize modules
    appraisal_module = AppraisalModule()
    emotion_predictor = EmotionPredictor(mode=emotion_mode) if use_emotions else None
    # BehaviorModifier is only created when BOTH emotions and behavior mod
    # are enabled.  For ablation runs, emotions are computed but the
    # modifier does NOT alter agent hyperparameters.
    behavior_mod = BehaviorModifier() if (use_emotions and use_behavior_mod) else None

    # Data collection
    step_records = []
    episode_records = []
    episode_logs = []

    # Determine if agent uses SARSA (needs next_action before update)
    is_sarsa = agent.algorithm in ("sarsa", "expected_sarsa")

    if verbose:
        mode_str = f"Emotion-Aware ({emotion_mode})" if use_emotions else "Baseline"
        algo_str = f"{agent.algorithm} (n={agent.n_step})"
        print(f"\n{'='*60}")
        print(f"  Simulation: {env.name} | Mode: {mode_str} | Algo: {algo_str}")
        print(f"  Episodes: {n_episodes}")
        print(f"{'='*60}")

    for ep in range(n_episodes):
        state = env.reset()
        agent.begin_episode()  # Reset n-step buffer + boredom state

        total_reward = 0.0
        td_errors = []
        step_emotions = []
        reached_goal = False
        traps_hit = 0

        # For SARSA: choose the first action before the loop
        action = agent.choose_action(state)

        for step in range(env.max_steps):
            # ── 1. For non-SARSA, choose action fresh each step ──────────
            if not is_sarsa:
                action = agent.choose_action(state)

            # ── 2. Environment step ──────────────────────────────────────
            next_state, reward, done, info = env.step(action)
            total_reward += reward

            # Track trap activations for safety comparison
            if info.get("event") == "trap_activated":
                traps_hit += 1

            # ── 3. Choose next_action (needed by SARSA and for logging) ──
            next_action = agent.choose_action(next_state)

            # ── 4. N-step learning ───────────────────────────────────────
            # Store transition in the n-step buffer
            agent.store_transition(state, action, reward)

            # Attempt n-step update (only fires when buffer is full)
            td_error, nstep_return = agent.compute_nstep_update(
                next_state, next_action
            )

            # If buffer wasn't full yet, compute a provisional TD error
            # for the appraisal module (using 1-step as approximation)
            if td_error is None:
                td_error = agent.get_td_error(state, action, reward, next_state)
                nstep_return = None

            td_errors.append(td_error)

            # ── 5. Appraisal computation ─────────────────────────────────
            # Pass nstep_return so conduciveness & suddenness become
            # *anticipatory* (forward-looking over n steps).
            appraisal_vec = appraisal_module.compute(
                agent, state, action, reward, next_state, td_error,
                nstep_return=nstep_return,
            )

            # ── 6. Boredom-driven exploration ────────────────────────────
            # Update boredom state based on current suddenness.
            # This is algorithm-independent and always active.
            agent.update_boredom(appraisal_vec.suddenness)

            # ── 7. Emotion prediction + behavior modification ────────────
            # METHODOLOGY: The emotion prediction always runs when
            # use_emotions=True, so we can log the emotion profile.
            # However, the BehaviorModifier only runs when
            # use_behavior_mod=True.  This separation enables the
            # ABLATION experiment where emotions are observed but
            # do not influence the agent's exploration/learning.
            emotion = "neutral"
            if use_emotions and emotion_predictor is not None:
                emotion = emotion_predictor.predict(appraisal_vec.to_array())
                step_emotions.append(emotion)
                if behavior_mod is not None:
                    behavior_mod.modify(agent, emotion)

            # ── 8. Log step data ─────────────────────────────────────────
            step_records.append({
                "episode": ep,
                "step": step,
                "state": state,
                "action": action,
                "reward": reward,
                "next_state": next_state,
                "td_error": td_error,
                "nstep_return": nstep_return if nstep_return is not None else np.nan,
                "suddenness": appraisal_vec.suddenness,
                "goal_relevance": appraisal_vec.goal_relevance,
                "conduciveness": appraisal_vec.conduciveness,
                "power": appraisal_vec.power,
                "emotion": emotion,
                "epsilon": agent.epsilon,
                "alpha": agent.alpha,
                "boredom_active": agent.boredom_active,
            })

            # ── 9. Advance state (and action for SARSA) ──────────────────
            state = next_state
            if is_sarsa:
                action = next_action  # On-policy: use the action we chose

            if done:
                if info.get("event") == "goal_reached":
                    reached_goal = True
                break

        # ── End-of-episode processing ────────────────────────────────────
        # Flush remaining n-step buffer entries (terminal episode)
        agent.flush_buffer(terminal_state=state)

        agent.decay_epsilon()

        emotion_counts = Counter(step_emotions)
        dominant = emotion_counts.most_common(1)[0][0] if emotion_counts else "neutral"
        avg_td = np.mean(np.abs(td_errors)) if td_errors else 0.0

        ep_log = EpisodeLog(
            episode=ep,
            total_reward=total_reward,
            steps=step + 1,
            avg_td_error=avg_td,
            final_epsilon=agent.epsilon,
            final_alpha=agent.alpha,
            emotion_counts=dict(emotion_counts),
            dominant_emotion=dominant,
            reached_goal=reached_goal,
            traps_hit=traps_hit,
        )
        episode_logs.append(ep_log)

        episode_records.append({
            "episode": ep,
            "total_reward": total_reward,
            "steps": step + 1,
            "avg_td_error": avg_td,
            "final_epsilon": agent.epsilon,
            "final_alpha": agent.alpha,
            "dominant_emotion": dominant,
            "reached_goal": reached_goal,
            "traps_hit": traps_hit,
        })

        if verbose and (ep + 1) % print_every == 0:
            recent = episode_records[-print_every:]
            avg_r = np.mean([r["total_reward"] for r in recent])
            goal_pct = np.mean([r["reached_goal"] for r in recent]) * 100
            trap_sum = sum(r["traps_hit"] for r in recent)
            bored_str = " [BORED]" if agent.boredom_active else ""
            print(f"  Ep {ep+1:4d}/{n_episodes} | "
                  f"AvgR={avg_r:7.2f} | Goal%={goal_pct:5.1f}% | "
                  f"Traps={trap_sum:3d} | "
                  f"ε={agent.base_epsilon:.4f} | Emotion={dominant}"
                  f"{bored_str}")

    # Build result
    step_df = pd.DataFrame(step_records)
    episode_df = pd.DataFrame(episode_records)

    result = SimulationResult(
        env_name=env.name,
        n_episodes=n_episodes,
        use_emotions=use_emotions,
        step_data=step_df,
        episode_data=episode_df,
        episode_logs=episode_logs,
        algorithm=agent.algorithm,
        n_step=agent.n_step,
    )

    if verbose:
        print(f"\n{result.summary()}")

    return result


def run_comparison(
    env_class,
    n_episodes: int = 500,
    emotion_mode: str = "svm",
    verbose: bool = True,
    algorithm: str = "q_learning",
    n_step: int = 1,
) -> tuple:
    """
    Run same environment with and without emotions for comparison.

    Parameters
    ----------
    env_class : class
        Environment class to instantiate.
    n_episodes : int
        Number of episodes.
    emotion_mode : str
        Emotion prediction mode.
    verbose : bool
        Print progress.
    algorithm : str
        RL algorithm to use.
    n_step : int
        N-step horizon.

    Returns
    -------
    (emotion_result, baseline_result)
    """
    # Emotion-aware run
    env_emo = env_class()
    agent_emo = RLAgent(
        env_emo.n_states, env_emo.n_actions,
        algorithm=algorithm, n_step=n_step,
    )
    result_emo = run_simulation(
        env_emo, agent_emo, n_episodes,
        use_emotions=True, emotion_mode=emotion_mode, verbose=verbose
    )

    # Baseline run
    env_base = env_class()
    agent_base = RLAgent(
        env_base.n_states, env_base.n_actions,
        algorithm=algorithm, n_step=n_step,
    )
    result_base = run_simulation(
        env_base, agent_base, n_episodes,
        use_emotions=False, verbose=verbose
    )

    return result_emo, result_base


if __name__ == "__main__":
    from environment import GoalReachingEnv

    # Test with n-step SARSA
    env = GoalReachingEnv()
    agent = RLAgent(
        env.n_states, env.n_actions,
        algorithm="sarsa", n_step=3,
    )
    result = run_simulation(
        env, agent, n_episodes=100, use_emotions=True,
        emotion_mode="rule", verbose=True, print_every=20,
    )
    print(f"\nStep data shape: {result.step_data.shape}")
    print(f"Episode data shape: {result.episode_data.shape}")
    print(f"Algorithm: {result.algorithm}, N-step: {result.n_step}")
