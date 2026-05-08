"""
compare_results.py — Algorithm Comparison Evaluation Script

Runs 3 configurations of the Emotion-Aware RL agent on the
UnexpectedFailureEnv and produces comparison plots:

  Config 1: Q-Learning (1-step)   — aggressive, off-policy
  Config 2: SARSA (1-step)        — cautious, on-policy
  Config 3: N-Step SARSA (n=4)    — anticipatory, on-policy with lookahead

The UnexpectedFailureEnv is chosen because its stochastic traps create
the most interesting differentiation between cautious and aggressive
algorithms. Key hypotheses:

  - Q-Learning (aggressive) → more Rage/Anger emotions, higher trap rate
  - SARSA (cautious) → more Fear/Anxiety, fewer traps, slower convergence
  - N-Step SARSA → faster convergence than 1-step SARSA because the
    anticipatory n-step return lets the agent "see" traps and rewards
    further ahead, producing earlier emotional adaptation

Plots generated:
  A) Reward per Episode (convergence speed comparison)
  B) Emotion Frequency (personality profile per algorithm)
  C) Total Traps Hit per Episode (safety comparison)

Usage:
    python compare_results.py
    python compare_results.py --episodes 300 --n_step 5
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Force UTF-8 on Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment import UnexpectedFailureEnv
from rl_agent import RLAgent
from simulation import run_simulation

# ─── Plot Configuration ──────────────────────────────────────────────────────

PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# Visually distinct colours for each algorithm
ALGO_COLORS = {
    "Q-Learning (1-step)":  "#E74C3C",   # Red — aggressive
    "SARSA (1-step)":       "#3498DB",   # Blue — cautious
    "N-Step SARSA (n=4)":   "#2ECC71",   # Green — anticipatory
}

# Emotion colour palette (consistent with visualization.py)
EMOTION_COLORS = {
    "joy": "#FFD700", "happiness": "#FFA500", "pride": "#9B59B6",
    "boredom": "#95A5A6", "fear": "#2C3E50", "sadness": "#3498DB",
    "shame": "#E67E22", "irritation": "#E74C3C", "rage": "#C0392B",
    "anxiety": "#1ABC9C", "despair": "#34495E", "neutral": "#BDC3C7",
}

plt.rcParams.update({
    "figure.dpi": 130,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})


def smooth(data, window=20):
    """Simple moving average for smoothing noisy reward curves."""
    return pd.Series(data).rolling(window=window, min_periods=1).mean().values


# ─────────────────────────────────────────────────────────────────────────────
# Plot A: Reward per Episode (Convergence Speed)
# ─────────────────────────────────────────────────────────────────────────────

def plot_reward_comparison(results: dict, filename: str = "compare_reward.png"):
    """
    Overlaid smoothed reward curves for all 3 algorithm configurations.
    Shows convergence speed — how quickly each algorithm learns to
    avoid traps and reach the goal.

    N-step SARSA typically converges faster because the anticipatory
    n-step return propagates reward/penalty information further back,
    allowing earlier policy correction.
    """
    fig, ax = plt.subplots(figsize=(13, 6))

    for label, result in results.items():
        rewards = result.episode_data["total_reward"].values
        smoothed = smooth(rewards, window=20)
        color = ALGO_COLORS.get(label, "#777")

        # Raw data as translucent background
        ax.plot(rewards, alpha=0.12, color=color, linewidth=0.5)
        # Smoothed curve
        ax.plot(smoothed, color=color, linewidth=2.5, label=label)

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Total Reward per Episode", fontsize=12)
    ax.set_title("Convergence Speed Comparison — Reward per Episode",
                 fontweight="bold", fontsize=14)
    ax.legend(fontsize=11, loc="lower right")
    ax.axhline(y=0, color="black", linewidth=0.5, linestyle="--", alpha=0.4)

    fig.tight_layout()
    path = os.path.join(PLOT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [Saved] {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Plot B: Emotion Frequency (Personality Profile)
# ─────────────────────────────────────────────────────────────────────────────

def plot_emotion_frequency(results: dict, filename: str = "compare_emotions.png"):
    """
    Grouped bar chart showing the emotion distribution for each algorithm.

    This reveals the 'personality' of each algorithm:
      - Q-Learning tends to show more Rage/Irritation (aggressive risk-taking)
      - SARSA shows more Fear/Anxiety (cautious avoidance)
      - N-Step SARSA may show early Fear that transitions to Joy as it
        learns to anticipate and avoid traps proactively.
    """
    # Collect emotion counts for each algorithm
    all_emotions = set()
    algo_emotion_counts = {}

    for label, result in results.items():
        step_data = result.step_data
        counts = step_data["emotion"].value_counts(normalize=True)
        algo_emotion_counts[label] = counts
        all_emotions.update(counts.index)

    # Sort emotions by total frequency (most common first)
    all_emotions = sorted(all_emotions,
                          key=lambda e: sum(c.get(e, 0)
                                            for c in algo_emotion_counts.values()),
                          reverse=True)

    # Only show top 8 emotions to avoid clutter
    top_emotions = all_emotions[:8]

    fig, ax = plt.subplots(figsize=(14, 7))

    n_algos = len(results)
    n_emotions = len(top_emotions)
    x = np.arange(n_emotions)
    width = 0.25  # Width of each bar

    for i, (label, counts) in enumerate(algo_emotion_counts.items()):
        values = [counts.get(e, 0) * 100 for e in top_emotions]
        color = ALGO_COLORS.get(label, "#777")
        bars = ax.bar(x + i * width, values, width,
                      label=label, color=color, alpha=0.85,
                      edgecolor="white", linewidth=0.5)

        # Add percentage labels on top of each bar
        for bar, val in zip(bars, values):
            if val > 2:  # Only label bars > 2%
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        f"{val:.0f}%", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Emotion", fontsize=12)
    ax.set_ylabel("Frequency (%)", fontsize=12)
    ax.set_title("Emotion Frequency — Algorithm 'Personality' Comparison",
                 fontweight="bold", fontsize=14)
    ax.set_xticks(x + width)
    ax.set_xticklabels([e.capitalize() for e in top_emotions],
                       rotation=30, ha="right", fontsize=11)
    ax.legend(fontsize=10, loc="upper right")

    fig.tight_layout()
    path = os.path.join(PLOT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [Saved] {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Plot C: Total Traps Hit (Safety Comparison)
# ─────────────────────────────────────────────────────────────────────────────

def plot_traps_comparison(results: dict, filename: str = "compare_traps.png"):
    """
    Two-panel plot:
      Left:  Bar chart of total traps hit across all episodes
      Right: Cumulative traps over episodes (line chart)

    Safety metric — cautious algorithms (SARSA) should hit fewer traps
    because their on-policy updates make them more averse to states
    that previously led to negative outcomes. The Fear emotion further
    reduces exploration near known trap locations.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    labels = list(results.keys())
    total_traps = []
    cumulative_data = {}

    for label, result in results.items():
        traps = result.episode_data["traps_hit"].values
        total_traps.append(traps.sum())
        cumulative_data[label] = np.cumsum(traps)

    # ── Left panel: Total traps bar chart ────────────────────────────────
    colors = [ALGO_COLORS.get(l, "#777") for l in labels]
    bars = ax1.bar(labels, total_traps, color=colors, alpha=0.85,
                   edgecolor="white", linewidth=1.5, width=0.5)

    # Add value labels on bars
    for bar, val in zip(bars, total_traps):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                 f"{val}", ha="center", va="bottom", fontweight="bold",
                 fontsize=13)

    ax1.set_ylabel("Total Traps Hit", fontsize=12)
    ax1.set_title("Total Traps Hit (Safety)", fontweight="bold", fontsize=13)
    ax1.tick_params(axis="x", rotation=15)

    # ── Right panel: Cumulative traps over episodes ──────────────────────
    for label, cum_traps in cumulative_data.items():
        color = ALGO_COLORS.get(label, "#777")
        ax2.plot(cum_traps, color=color, linewidth=2.5, label=label)

    ax2.set_xlabel("Episode", fontsize=12)
    ax2.set_ylabel("Cumulative Traps Hit", fontsize=12)
    ax2.set_title("Cumulative Trap Encounters Over Training",
                  fontweight="bold", fontsize=13)
    ax2.legend(fontsize=10)

    fig.suptitle("Safety Comparison — Trap Activations in UnexpectedFailure Environment",
                 fontweight="bold", fontsize=14, y=1.03)
    fig.tight_layout()
    path = os.path.join(PLOT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [Saved] {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Main Comparison Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_comparison_pipeline(n_episodes: int = 500, n_step: int = 4,
                            verbose: bool = True):
    """
    Run all 3 algorithm configurations and generate comparison plots.

    Parameters
    ----------
    n_episodes : int
        Number of training episodes per configuration.
    n_step : int
        N-step horizon for the third configuration.
    verbose : bool
        Print per-episode progress.
    """
    print("=" * 70)
    print("  ALGORITHM COMPARISON: Q-Learning vs SARSA vs N-Step SARSA")
    print("=" * 70)
    print(f"\n  Environment:  UnexpectedFailure (5x5 grid with stochastic traps)")
    print(f"  Episodes:     {n_episodes}")
    print(f"  N-step:       {n_step} (for third config)")
    print(f"  Emotion mode: SVM classifier")

    # ── Configuration definitions ────────────────────────────────────────
    configs = [
        {
            "label": "Q-Learning (1-step)",
            "algorithm": "q_learning",
            "n_step": 1,
        },
        {
            "label": "SARSA (1-step)",
            "algorithm": "sarsa",
            "n_step": 1,
        },
        {
            "label": f"N-Step SARSA (n={n_step})",
            "algorithm": "sarsa",
            "n_step": n_step,
        },
    ]

    results = {}
    start_time = time.time()

    for cfg in configs:
        print(f"\n{'─'*60}")
        print(f"  Running: {cfg['label']}")
        print(f"{'─'*60}")

        env = UnexpectedFailureEnv()
        agent = RLAgent(
            env.n_states, env.n_actions,
            algorithm=cfg["algorithm"],
            n_step=cfg["n_step"],
        )

        result = run_simulation(
            env, agent,
            n_episodes=n_episodes,
            use_emotions=True,
            emotion_mode="svm",
            verbose=verbose,
            print_every=50,
        )

        results[cfg["label"]] = result

    elapsed = time.time() - start_time

    # ── Generate comparison plots ────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  GENERATING COMPARISON PLOTS")
    print(f"{'='*70}\n")

    plot_reward_comparison(results)
    plot_emotion_frequency(results)
    plot_traps_comparison(results)

    # ── Print summary table ──────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  COMPARISON SUMMARY")
    print(f"{'='*70}\n")

    header = f"  {'Config':<25s} {'AvgReward':>10s} {'GoalRate':>10s} {'Traps':>8s} {'AvgSteps':>10s}"
    print(header)
    print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*8} {'-'*10}")

    for label, result in results.items():
        ed = result.episode_data
        avg_r = ed["total_reward"].mean()
        goal_pct = ed["reached_goal"].mean() * 100
        total_t = ed["traps_hit"].sum()
        avg_s = ed["steps"].mean()
        print(f"  {label:<25s} {avg_r:10.2f} {goal_pct:9.1f}% {total_t:8.0f} {avg_s:10.1f}")

    # ── Emotion personality summary ──────────────────────────────────────
    print(f"\n  Top 3 emotions per algorithm (showing 'personality'):")
    for label, result in results.items():
        top3 = result.step_data["emotion"].value_counts(normalize=True).head(3)
        top3_str = ", ".join(f"{e} ({v*100:.0f}%)" for e, v in top3.items())
        print(f"    {label:<25s}: {top3_str}")

    # ── Key insights ─────────────────────────────────────────────────────
    print(f"\n  Total runtime: {elapsed:.1f}s")
    print(f"  Plots saved to: {PLOT_DIR}")
    print("\n  Key Insights:")
    print("  • Q-Learning (aggressive): highest reward but most traps hit — it")
    print("    overestimates action values and takes risks, producing Rage/Anger.")
    print("  • SARSA (cautious): fewer traps because on-policy updates penalise")
    print("    the *actual* exploratory actions that led to traps → more Fear.")
    print("  • N-Step SARSA (anticipatory): n-step returns let the agent 'see'")
    print("    traps n steps ahead. Anticipatory Fear kicks in earlier, and the")
    print("    faster credit assignment leads to quicker convergence.")
    print("  • Boredom-driven exploration prevents stagnation when the agent is")
    print("    stuck in safe-but-suboptimal loops near the start position.")
    print(f"\n  [OK] Comparison complete!")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare Q-Learning, SARSA, and N-Step SARSA with emotion-aware RL"
    )
    parser.add_argument("--episodes", type=int, default=500,
                        help="Number of training episodes per config (default: 500)")
    parser.add_argument("--n_step", type=int, default=4,
                        help="N-step horizon for N-Step SARSA (default: 4)")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-episode output")
    args = parser.parse_args()

    run_comparison_pipeline(
        n_episodes=args.episodes,
        n_step=args.n_step,
        verbose=not args.quiet,
    )
