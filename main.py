"""
main.py -- Entry Point for Emotion-Aware RL Experiments (Upgraded)

Orchestrates 3 experiments:
  1. Same event -> different emotions (varying power)
  2. Emotion-aware vs baseline agent (3 environments)
  3. Learning curve analysis

Upgrades:
  - RLAgent with multi-algorithm support (Q-Learning, SARSA, Expected SARSA)
  - N-step bootstrapping for anticipatory appraisals
  - Boredom-driven dynamic exploration

Generates all plots and prints results.
"""

import os
import sys
import time
import numpy as np

# Force UTF-8 on Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment import (
    GoalReachingEnv,
    UnexpectedFailureEnv,
    ControllableObstacleEnv,
    create_all_environments,
)
from rl_agent import RLAgent, QLearningAgent
from appraisal import AppraisalModule, AppraisalVector
from emotion_model import EmotionPredictor
from behavior_modifier import BehaviorModifier
from simulation import run_simulation, run_comparison
from visualization import (
    plot_experiment1_power_vs_emotion,
    generate_all_plots,
    plot_reward_comparison,
    plot_learning_curves,
    PLOT_DIR,
)


def print_header(title: str):
    """Print a formatted section header."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


# -----------------------------------------------------------------------------
# Experiment 1: Same Event, Different Emotions via Power
# -----------------------------------------------------------------------------

def run_experiment1():
    """
    Demonstrates how the SAME event (high suddenness, high goal-relevance,
    low conduciveness) produces DIFFERENT emotions depending on the agent's
    perceived 'power' (control over the situation).

    Key insight from appraisal theory:
      - Low power  -> Fear (helplessness)
      - Medium power -> Anxiety / Sadness
      - High power -> Anger / Rage (controllable threat)
    """
    print_header("EXPERIMENT 1: Same Event -> Different Emotions via Power")

    predictor = EmotionPredictor(mode="svm")

    # Fixed event characteristics:
    #   High suddenness (0.85) -- unexpected event
    #   High goal-relevance (0.85) -- very important
    #   Low conduciveness (0.15) -- bad outcome
    base_suddenness = 0.85
    base_goal_rel = 0.85
    base_conduciveness = 0.15

    power_levels = [0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95]
    results = []

    print("  Appraisal: S=0.85, G=0.85, C=0.15, varying Power\n")
    print(f"  {'Power':>8s}  {'Emotion':>12s}  {'Confidence':>10s}")
    print(f"  {'-'*8}  {'-'*12}  {'-'*10}")

    for power in power_levels:
        appraisal_vec = np.array([base_suddenness, base_goal_rel,
                                  base_conduciveness, power])
        emotion, confidence = predictor.predict_with_confidence(appraisal_vec)

        results.append({
            "power": power,
            "appraisal": appraisal_vec,
            "emotion": emotion,
            "confidence": confidence,
        })
        print(f"  {power:8.2f}  {emotion:>12s}  {confidence:10.3f}")

    # Generate plot
    plot_experiment1_power_vs_emotion(results)

    print("\n  [OK] Experiment 1 complete. Key insight: same negative event produces")
    print("     fear at low power, sadness/anxiety at medium, rage at high power.")
    return results


# -----------------------------------------------------------------------------
# Experiment 2: Emotion-Aware vs Baseline Agent
# -----------------------------------------------------------------------------

def run_experiment2(n_episodes: int = 500):
    """
    Compare emotion-aware agent with baseline (no emotions) across
    all 3 environments. Shows how emotions influence learning behavior.

    Uses the upgraded RLAgent with boredom-driven exploration and
    n-step bootstrapping (default n=1 for fair comparison with original).
    """
    print_header("EXPERIMENT 2: Emotion-Aware vs Baseline Agent")

    env_classes = [GoalReachingEnv, UnexpectedFailureEnv, ControllableObstacleEnv]
    all_results = {}

    for env_class in env_classes:
        emo_result, base_result = run_comparison(
            env_class, n_episodes=n_episodes,
            emotion_mode="svm", verbose=True
        )

        env_name = emo_result.env_name
        all_results[env_name] = (emo_result, base_result)

        # Generate comparison plots
        generate_all_plots(emo_result, base_result)

        # Print comparison summary
        emo_avg = emo_result.episode_data["total_reward"].mean()
        base_avg = base_result.episode_data["total_reward"].mean()
        emo_goal = emo_result.episode_data["reached_goal"].mean() * 100
        base_goal = base_result.episode_data["reached_goal"].mean() * 100

        # Trap comparison (for UnexpectedFailure env)
        emo_traps = emo_result.episode_data["traps_hit"].sum()
        base_traps = base_result.episode_data["traps_hit"].sum()

        print(f"\n  [COMPARE] {env_name}:")
        print(f"     {'Metric':<20s}  {'Emotion-Aware':>15s}  {'Baseline':>15s}")
        print(f"     {'-'*20}  {'-'*15}  {'-'*15}")
        print(f"     {'Avg Reward':<20s}  {emo_avg:15.2f}  {base_avg:15.2f}")
        print(f"     {'Goal Rate %':<20s}  {emo_goal:14.1f}%  {base_goal:14.1f}%")
        print(f"     {'Total Traps Hit':<20s}  {emo_traps:15.0f}  {base_traps:15.0f}")

    return all_results


# -----------------------------------------------------------------------------
# Experiment 3: Emotion Effect on Learning Curves
# -----------------------------------------------------------------------------

def run_experiment3(all_results: dict):
    """
    Detailed learning curve analysis showing how emotions alter convergence.
    Uses results from Experiment 2.
    """
    print_header("EXPERIMENT 3: How Emotions Affect Learning")

    for env_name, (emo_result, base_result) in all_results.items():
        print(f"\n  [ANALYSIS] {env_name}:")

        # Analyze early vs late performance
        split = len(emo_result.episode_data) // 2

        emo_early = emo_result.episode_data.iloc[:split]["total_reward"].mean()
        emo_late = emo_result.episode_data.iloc[split:]["total_reward"].mean()
        base_early = base_result.episode_data.iloc[:split]["total_reward"].mean()
        base_late = base_result.episode_data.iloc[split:]["total_reward"].mean()

        print(f"     Early training (first {split} eps):")
        print(f"       Emotion-Aware: {emo_early:.2f}  |  Baseline: {base_early:.2f}")
        print(f"     Late training (last {split} eps):")
        print(f"       Emotion-Aware: {emo_late:.2f}  |  Baseline: {base_late:.2f}")

        improvement_emo = ((emo_late - emo_early) / abs(emo_early + 1e-8)) * 100
        improvement_base = ((base_late - base_early) / abs(base_early + 1e-8)) * 100
        print(f"     Improvement: Emotion={improvement_emo:.1f}%, Baseline={improvement_base:.1f}%")

        # Emotion distribution shift
        emo_step = emo_result.step_data
        early_emotions = emo_step[emo_step["episode"] < split]["emotion"].value_counts(normalize=True)
        late_emotions = emo_step[emo_step["episode"] >= split]["emotion"].value_counts(normalize=True)

        print(f"\n     Top emotions (early -> late):")
        all_emo = set(early_emotions.index) | set(late_emotions.index)
        for emo in sorted(all_emo, key=lambda e: early_emotions.get(e, 0), reverse=True)[:5]:
            e_pct = early_emotions.get(emo, 0) * 100
            l_pct = late_emotions.get(emo, 0) * 100
            arrow = "UP" if l_pct > e_pct else "DOWN" if l_pct < e_pct else "="
            print(f"       {emo:12s}: {e_pct:5.1f}% -> {l_pct:5.1f}% {arrow}")

        # Generate learning curve plot
        plot_learning_curves(emo_result, base_result)

    print("\n  [OK] Experiment 3 complete.")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    """Run all experiments."""
    start_time = time.time()

    print_header("EMOTION-AWARE REINFORCEMENT LEARNING AGENT")
    print("  Based on: 'Modeling Cognitive-Affective Processes")
    print("             with Appraisal and Reinforcement Learning'")
    print(f"\n  Plots directory: {PLOT_DIR}")
    print("\n  Upgrades active:")
    print("    - Multi-algorithm support (Q-Learning / SARSA / Expected SARSA)")
    print("    - N-step bootstrapping for anticipatory appraisals")
    print("    - Boredom-driven dynamic exploration")
    print("  (Run 'compare_results.py' for full algorithm comparison)")

    # Experiment 1: Power -> Emotion mapping
    exp1_results = run_experiment1()

    # Experiment 2: Full comparison (with reduced episodes for speed)
    n_episodes = 500
    print(f"\n  Running {n_episodes} episodes per environment...")
    all_results = run_experiment2(n_episodes=n_episodes)

    # Experiment 3: Learning effect analysis
    run_experiment3(all_results)

    # Final summary
    elapsed = time.time() - start_time
    print_header("FINAL SUMMARY")
    print(f"  Total runtime: {elapsed:.1f}s")
    print(f"  Plots saved to: {PLOT_DIR}")

    plot_files = os.listdir(PLOT_DIR)
    print(f"  Generated {len(plot_files)} plots:")
    for f in sorted(plot_files):
        print(f"    - {f}")

    print("\n  Key Findings:")
    print("  1. Same event produces different emotions based on perceived power/control")
    print("  2. Emotion-aware agents adapt exploration dynamically to context")
    print("  3. Fear reduces exploration (safety), boredom increases it (novelty-seeking)")
    print("  4. Despair reduces learning rate (motivation loss)")
    print("  5. Boredom-driven exploration prevents stagnation in predictable states")
    print("\n  [OK] All experiments complete!")


if __name__ == "__main__":
    main()
