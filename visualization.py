"""
visualization.py — Plotting Suite for Emotion-Aware RL Experiments

Generates publication-quality plots:
  1. Emotion distribution per episode
  2. Appraisal values over time (4-panel)
  3. TD error vs emotion (scatter)
  4. Policy behavior (epsilon/alpha over episodes)
  5. Reward comparison (emotion-aware vs baseline)
  6. Experiment 1: Same event, different emotions via power
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from collections import Counter

# ─── Style Configuration ─────────────────────────────────────────────────────

PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (12, 7),
    "figure.dpi": 120,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})

# Color palette for emotions
EMOTION_COLORS = {
    "joy": "#FFD700",
    "happiness": "#FFA500",
    "pride": "#9B59B6",
    "boredom": "#95A5A6",
    "fear": "#2C3E50",
    "sadness": "#3498DB",
    "shame": "#E67E22",
    "irritation": "#E74C3C",
    "rage": "#C0392B",
    "anxiety": "#1ABC9C",
    "despair": "#34495E",
    "neutral": "#BDC3C7",
}


def _save_plot(fig, filename: str, tight: bool = True):
    """Save figure to plots directory."""
    path = os.path.join(PLOT_DIR, filename)
    if tight:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [Saved] {path}")
    return path


def _smooth(data, window: int = 20) -> np.ndarray:
    """Simple moving average smoothing."""
    if len(data) < window:
        return np.array(data)
    return pd.Series(data).rolling(window=window, min_periods=1).mean().values


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1: Emotion Distribution Over Episodes
# ─────────────────────────────────────────────────────────────────────────────

def plot_emotion_distribution(result, bin_size: int = 25) -> str:
    """
    Stacked bar chart showing emotion frequency in bins of episodes.
    """
    step_data = result.step_data
    n_episodes = result.n_episodes

    bins = list(range(0, n_episodes, bin_size))
    if bins[-1] != n_episodes:
        bins.append(n_episodes)

    # Count emotions per bin
    all_emotions = sorted(step_data["emotion"].unique())
    emotion_counts_per_bin = []
    bin_labels = []

    for i in range(len(bins) - 1):
        mask = (step_data["episode"] >= bins[i]) & (step_data["episode"] < bins[i + 1])
        counts = step_data.loc[mask, "emotion"].value_counts()
        total = counts.sum()
        if total > 0:
            proportions = {e: counts.get(e, 0) / total for e in all_emotions}
        else:
            proportions = {e: 0 for e in all_emotions}
        emotion_counts_per_bin.append(proportions)
        bin_labels.append(f"{bins[i]}-{bins[i+1]}")

    fig, ax = plt.subplots(figsize=(14, 6))
    bottom = np.zeros(len(emotion_counts_per_bin))

    for emotion in all_emotions:
        values = [b.get(emotion, 0) for b in emotion_counts_per_bin]
        color = EMOTION_COLORS.get(emotion, "#777777")
        ax.bar(range(len(bin_labels)), values, bottom=bottom,
               label=emotion.capitalize(), color=color, alpha=0.85, width=0.8)
        bottom += np.array(values)

    ax.set_xlabel("Episode Range")
    ax.set_ylabel("Proportion")
    ax.set_title(f"Emotion Distribution Over Training — {result.env_name}", fontweight="bold")
    ax.set_xticks(range(len(bin_labels)))
    ax.set_xticklabels(bin_labels, rotation=45, ha="right")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9)
    ax.set_ylim(0, 1.05)

    return _save_plot(fig, f"emotion_distribution_{result.env_name}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2: Appraisal Values Over Time (4-Panel)
# ─────────────────────────────────────────────────────────────────────────────

def plot_appraisal_over_time(result, max_points: int = 5000) -> str:
    """
    4-panel line plot showing each appraisal dimension over training steps.
    Subsamples if too many points.
    """
    step_data = result.step_data
    if len(step_data) > max_points:
        step_data = step_data.iloc[::len(step_data) // max_points]

    dims = ["suddenness", "goal_relevance", "conduciveness", "power"]
    titles = ["Suddenness", "Goal Relevance", "Conduciveness", "Power"]
    colors = ["#E74C3C", "#3498DB", "#2ECC71", "#9B59B6"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, (dim, title, color) in enumerate(zip(dims, titles, colors)):
        values = step_data[dim].values
        smoothed = _smooth(values, window=50)
        x = range(len(values))

        axes[i].plot(x, values, alpha=0.15, color=color, linewidth=0.5)
        axes[i].plot(x, smoothed, color=color, linewidth=2, label=f"Smoothed {title}")
        axes[i].set_title(title, fontweight="bold", fontsize=13)
        axes[i].set_xlabel("Training Step")
        axes[i].set_ylabel("Value [0, 1]")
        axes[i].set_ylim(-0.05, 1.05)
        axes[i].legend(fontsize=9)

    fig.suptitle(f"Appraisal Dimensions Over Training — {result.env_name}",
                 fontweight="bold", fontsize=14, y=1.02)

    return _save_plot(fig, f"appraisals_over_time_{result.env_name}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3: TD Error vs Emotion (Scatter)
# ─────────────────────────────────────────────────────────────────────────────

def plot_td_vs_emotion(result, max_points: int = 3000) -> str:
    """
    Scatter plot of TD error colored by predicted emotion.
    """
    step_data = result.step_data
    if len(step_data) > max_points:
        step_data = step_data.sample(max_points, random_state=42)

    fig, ax = plt.subplots(figsize=(12, 7))

    emotions = step_data["emotion"].unique()
    for emotion in sorted(emotions):
        mask = step_data["emotion"] == emotion
        subset = step_data.loc[mask]
        color = EMOTION_COLORS.get(emotion, "#777777")
        ax.scatter(
            subset.index, subset["td_error"],
            c=color, label=emotion.capitalize(),
            alpha=0.5, s=12, edgecolors="none"
        )

    ax.set_xlabel("Step Index")
    ax.set_ylabel("TD Error (δ)")
    ax.set_title(f"TD Error Colored by Emotion — {result.env_name}", fontweight="bold")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9,
              markerscale=3)
    ax.axhline(y=0, color="black", linewidth=0.5, linestyle="--", alpha=0.5)

    return _save_plot(fig, f"td_vs_emotion_{result.env_name}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4: Policy Behavior (Epsilon & Alpha Over Episodes)
# ─────────────────────────────────────────────────────────────────────────────

def plot_policy_behavior(result) -> str:
    """
    Dual-axis plot: epsilon and alpha over episodes, annotated with dominant emotion.
    """
    ep_data = result.episode_data

    fig, ax1 = plt.subplots(figsize=(13, 6))
    ax2 = ax1.twinx()

    episodes = ep_data["episode"].values
    eps_vals = ep_data["final_epsilon"].values
    alpha_vals = ep_data["final_alpha"].values

    ax1.plot(episodes, eps_vals, color="#E74C3C", linewidth=2, label="ε (exploration)")
    ax2.plot(episodes, alpha_vals, color="#3498DB", linewidth=2, label="α (learning rate)")

    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Epsilon (ε)", color="#E74C3C")
    ax2.set_ylabel("Alpha (α)", color="#3498DB")
    ax1.tick_params(axis="y", labelcolor="#E74C3C")
    ax2.tick_params(axis="y", labelcolor="#3498DB")

    # Annotate dominant emotions at intervals
    interval = max(1, len(ep_data) // 10)
    for i in range(0, len(ep_data), interval):
        emotion = ep_data.iloc[i]["dominant_emotion"]
        color = EMOTION_COLORS.get(emotion, "#777")
        ax1.axvspan(i, min(i + interval, len(ep_data) - 1),
                     alpha=0.08, color=color)

    ax1.set_title(f"Policy Parameters Over Training — {result.env_name}",
                  fontweight="bold")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    return _save_plot(fig, f"policy_behavior_{result.env_name}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 5: Reward Comparison (Emotion vs Baseline)
# ─────────────────────────────────────────────────────────────────────────────

def plot_reward_comparison(emo_result, base_result) -> str:
    """
    Smoothed reward curves for emotion-aware vs baseline agent.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    emo_rewards = emo_result.episode_data["total_reward"].values
    base_rewards = base_result.episode_data["total_reward"].values

    window = 20
    emo_smooth = _smooth(emo_rewards, window)
    base_smooth = _smooth(base_rewards, window)

    ax.plot(emo_smooth, color="#2ECC71", linewidth=2.5, label="Emotion-Aware Agent")
    ax.fill_between(range(len(emo_smooth)),
                     emo_smooth - np.std(emo_rewards) * 0.3,
                     emo_smooth + np.std(emo_rewards) * 0.3,
                     alpha=0.15, color="#2ECC71")

    ax.plot(base_smooth, color="#E74C3C", linewidth=2.5, label="Baseline Agent")
    ax.fill_between(range(len(base_smooth)),
                     base_smooth - np.std(base_rewards) * 0.3,
                     base_smooth + np.std(base_rewards) * 0.3,
                     alpha=0.15, color="#E74C3C")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward (smoothed)")
    ax.set_title(f"Reward Comparison — {emo_result.env_name}", fontweight="bold")
    ax.legend(fontsize=12)

    return _save_plot(fig, f"reward_comparison_{emo_result.env_name}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 6: Experiment 1 — Same Event, Different Powers → Different Emotions
# ─────────────────────────────────────────────────────────────────────────────

def plot_experiment1_power_vs_emotion(appraisal_data: list, title: str = "") -> str:
    """
    Bar chart showing how varying power dimension (with same event)
    produces different emotions.

    Parameters
    ----------
    appraisal_data : list of dict
        Each dict: {"power": float, "appraisal": array, "emotion": str}
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    powers = [d["power"] for d in appraisal_data]
    emotions = [d["emotion"] for d in appraisal_data]
    appraisals = np.array([d["appraisal"] for d in appraisal_data])

    # Left panel: Stacked appraisal dimensions
    dim_names = ["Suddenness", "Goal Rel.", "Conduciveness", "Power"]
    colors_dim = ["#E74C3C", "#3498DB", "#2ECC71", "#9B59B6"]
    x = np.arange(len(powers))
    width = 0.18

    for i, (name, color) in enumerate(zip(dim_names, colors_dim)):
        ax1.bar(x + i * width, appraisals[:, i], width,
                label=name, color=color, alpha=0.85)

    ax1.set_xlabel("Scenario (varying power)")
    ax1.set_ylabel("Appraisal Value")
    ax1.set_title("Appraisal Vectors", fontweight="bold")
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels([f"P={p:.2f}" for p in powers])
    ax1.legend(fontsize=9)

    # Right panel: Resulting emotions
    emotion_colors = [EMOTION_COLORS.get(e, "#777") for e in emotions]
    bars = ax2.bar(x, [1] * len(emotions), color=emotion_colors, alpha=0.85)
    ax2.set_xlabel("Scenario")
    ax2.set_ylabel("")
    ax2.set_title("Predicted Emotion", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"P={p:.2f}\n→ {e}" for p, e in zip(powers, emotions)],
                         fontsize=10)
    ax2.set_ylim(0, 1.5)
    ax2.set_yticks([])

    fig.suptitle(title or "Experiment 1: Same Event, Different Power → Different Emotions",
                 fontweight="bold", fontsize=13, y=1.02)

    return _save_plot(fig, "experiment1_power_vs_emotion.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 7: Learning Curve Analysis (Experiment 3)
# ─────────────────────────────────────────────────────────────────────────────

def plot_learning_curves(emo_result, base_result) -> str:
    """
    Multi-panel: reward, steps-to-goal, TD error — emotion vs baseline.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    window = 20
    metrics = [
        ("total_reward", "Total Reward", axes[0]),
        ("steps", "Steps per Episode", axes[1]),
        ("avg_td_error", "Avg |TD Error|", axes[2]),
    ]

    for col, label, ax in metrics:
        emo_vals = _smooth(emo_result.episode_data[col].values, window)
        base_vals = _smooth(base_result.episode_data[col].values, window)

        ax.plot(emo_vals, color="#2ECC71", linewidth=2, label="Emotion-Aware")
        ax.plot(base_vals, color="#E74C3C", linewidth=2, label="Baseline")
        ax.set_xlabel("Episode")
        ax.set_ylabel(label)
        ax.set_title(label, fontweight="bold")
        ax.legend(fontsize=9)

    fig.suptitle(f"Learning Curve Analysis — {emo_result.env_name}",
                 fontweight="bold", fontsize=13, y=1.02)

    return _save_plot(fig, f"learning_curves_{emo_result.env_name}.png")


# ─────────────────────────────────────────────────────────────────────────────
# Master generate-all function
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_plots(emo_result, base_result=None) -> list:
    """Generate all available plots and return list of saved paths."""
    paths = []
    print(f"\n📊 Generating plots for {emo_result.env_name}...")

    paths.append(plot_emotion_distribution(emo_result))
    paths.append(plot_appraisal_over_time(emo_result))
    paths.append(plot_td_vs_emotion(emo_result))
    paths.append(plot_policy_behavior(emo_result))

    if base_result is not None:
        paths.append(plot_reward_comparison(emo_result, base_result))
        paths.append(plot_learning_curves(emo_result, base_result))

    return paths


if __name__ == "__main__":
    print("Visualization module loaded. Use generate_all_plots() to create plots.")
