"""
generate_final_plots.py — Comprehensive Visualization Suite for SVNIT Paper

Generates 4 categories of publication-quality figures:
  1. Original Paper Replication (Appraisals, Emotions, TD-Scatter)
  2. Innovation Proof Plots (Anticipatory Spike, Boredom Loop, Personality)
  3. Ablation Visuals (Safety & Efficiency bars)
  4. Spatial Affective Map (Grid-World Emotion Heatmap — the "Wow" factor)

All plots saved to final_visuals/ as high-resolution PNGs.
A summary_stats.json file is also generated with percentage improvements.

Usage:
    python3 generate_final_plots.py
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch
from collections import Counter

# Force UTF-8
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment import UnexpectedFailureEnv
from rl_agent import RLAgent
from simulation import run_simulation

# ── Output directory ──────────────────────────────────────────────────────────
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_visuals")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Professional styling ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 200,
    "figure.facecolor": "#FAFAFA",
    "axes.facecolor": "#FAFAFA",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

PALETTE = {
    "baseline": "#95A5A6",
    "reactive": "#3498DB",
    "innovative": "#2ECC71",
    "ablation": "#E67E22",
    "sarsa": "#E74C3C",
    "qlearn": "#9B59B6",
}

EMOTION_COLORS = {
    "joy": "#FFD700",
    "pride": "#F39C12",
    "happiness": "#F1C40F",
    "boredom": "#BDC3C7",
    "fear": "#E74C3C",
    "anxiety": "#C0392B",
    "rage": "#8E44AD",
    "irritation": "#D35400",
    "sadness": "#2980B9",
    "despair": "#1ABC9C",
    "shame": "#7F8C8D",
    "neutral": "#ECF0F1",
}

def smooth(data, window=15):
    """Pandas rolling‐mean smoother."""
    return pd.Series(data).rolling(window=window, min_periods=1).mean().values


def save(fig, name):
    """Save figure and print confirmation."""
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  [Saved] {path}")


# =============================================================================
# Data collection helper — run a config and return SimulationResult
# =============================================================================
def run_config(label, algorithm="q_learning", n_step=1,
               use_emotions=True, use_behavior_mod=True,
               boredom_threshold=15, n_episodes=500):
    """Run a single configuration silently and return result."""
    print(f"  Simulating: {label} ...")
    env = UnexpectedFailureEnv()
    agent = RLAgent(
        env.n_states, env.n_actions,
        algorithm=algorithm, n_step=n_step,
        boredom_threshold=boredom_threshold,
    )
    return run_simulation(
        env, agent, n_episodes=n_episodes,
        use_emotions=use_emotions,
        use_behavior_mod=use_behavior_mod,
        emotion_mode="svm", verbose=False,
    )


# =============================================================================
# CATEGORY 1 — ORIGINAL PAPER REPLICATION (modified for innovation)
# =============================================================================
def plot_appraisal_dynamics(result, n_steps=200):
    """
    1a. 4-panel line-plot of Suddenness, Goal Relevance, Conduciveness, Power
    over the first `n_steps` steps of the final episode.
    """
    sd = result.step_data
    last_ep = sd["episode"].max()
    ep_data = sd[sd["episode"] == last_ep].head(n_steps)

    dims = [
        ("suddenness",      "Suddenness  (As)",       "#E74C3C"),
        ("goal_relevance",  "Goal Relevance  (Ag)",    "#3498DB"),
        ("conduciveness",   "Conduciveness  (Ac)",     "#2ECC71"),
        ("power",           "Power  (Ap)",             "#F39C12"),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("Appraisal Vector Dynamics (Final Episode)", fontsize=14, weight="bold")

    for ax, (col, title, color) in zip(axes, dims):
        vals = ep_data[col].values
        ax.plot(vals, color=color, alpha=0.35, linewidth=0.8)
        ax.plot(smooth(vals, 5), color=color, linewidth=2.0, label=title)
        ax.set_ylabel(title.split("(")[0].strip(), fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper right", framealpha=0.6)

    axes[-1].set_xlabel("Step within Episode")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, "1a_appraisal_dynamics.png")


def plot_emotion_distribution(result):
    """
    1b. Stacked bar chart — emotion % across training quarters.
    """
    sd = result.step_data.copy()
    max_ep = sd["episode"].max()
    quarters = [0, max_ep // 4, max_ep // 2, 3 * max_ep // 4, max_ep]
    labels_q = ["Q1 (Early)", "Q2", "Q3", "Q4 (Late)"]

    all_emotions = sorted(sd["emotion"].unique())
    data_matrix = []  # rows=emotions, cols=quarters

    for i in range(4):
        chunk = sd[(sd["episode"] >= quarters[i]) & (sd["episode"] < quarters[i + 1])]
        counts = chunk["emotion"].value_counts(normalize=True)
        row = [counts.get(e, 0) * 100 for e in all_emotions]
        data_matrix.append(row)

    data_matrix = np.array(data_matrix).T  # (n_emotions, 4)

    fig, ax = plt.subplots(figsize=(8, 6))
    bottom = np.zeros(4)
    for idx, emo in enumerate(all_emotions):
        color = EMOTION_COLORS.get(emo, "#AAA")
        ax.bar(labels_q, data_matrix[idx], bottom=bottom,
               label=emo.capitalize(), color=color, edgecolor="white", linewidth=0.5)
        bottom += data_matrix[idx]

    ax.set_ylabel("Emotion Percentage (%)")
    ax.set_title("Emotion Distribution Across Training Duration", weight="bold")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "1b_emotion_distribution_stacked.png")


def plot_td_emotion_scatter(result):
    """
    1c. TD-error scatter plot, colored by emotion label.
    """
    sd = result.step_data.copy()
    # Subsample for visual clarity
    if len(sd) > 5000:
        sd = sd.sample(5000, random_state=42)

    fig, ax = plt.subplots(figsize=(10, 6))
    emotions = sd["emotion"].unique()

    for emo in sorted(emotions):
        mask = sd["emotion"] == emo
        color = EMOTION_COLORS.get(emo, "#AAA")
        ax.scatter(sd.loc[mask, "conduciveness"],
                   sd.loc[mask, "td_error"],
                   c=color, label=emo.capitalize(), alpha=0.45, s=12, edgecolors="none")

    ax.set_xlabel("Goal Conduciveness (Ac)")
    ax.set_ylabel("TD Error (δ)")
    ax.set_title("TD-Error vs. Emotion: SVM Affective Clustering", weight="bold")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, markerscale=2)
    fig.tight_layout()
    save(fig, "1c_td_vs_emotion_scatter.png")


# =============================================================================
# CATEGORY 2 — INNOVATION PROOF PLOTS
# =============================================================================
def plot_anticipatory_spike(result_1step, result_nstep):
    """
    2a. Compare anxiety intensity as agent approaches a trap.
    Shows n-step model spikes anxiety earlier.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    fig.suptitle("Anticipatory Anxiety: 1-Step vs. N-Step Near Traps", fontsize=13, weight="bold")

    for ax, (res, label, color) in zip(axes, [
        (result_1step, "1-Step (Reactive)", PALETTE["reactive"]),
        (result_nstep, "4-Step (Proactive)", PALETTE["innovative"]),
    ]):
        sd = res.step_data
        # Find episodes where agent hit a trap
        trap_eps = sd[sd["reward"] < -1.0]["episode"].unique()
        if len(trap_eps) == 0:
            ax.text(0.5, 0.5, "No trap data", transform=ax.transAxes, ha="center")
            ax.set_title(label)
            continue

        # For each trap hit, collect anxiety signal in the 10 steps BEFORE
        window = 10
        anxiety_traces = []
        for ep in trap_eps[:100]:  # sample first 100
            ep_data = sd[sd["episode"] == ep].reset_index(drop=True)
            trap_idx = ep_data.index[ep_data["reward"] < -1.0]
            if len(trap_idx) == 0:
                continue
            t = trap_idx[0]
            start = max(0, t - window)
            segment = ep_data.loc[start:t]
            # Anxiety proxy: 1.0 - conduciveness (low Ac = high threat feeling)
            values = (1.0 - segment["conduciveness"].values)
            # Pad to uniform length
            if len(values) < window + 1:
                values = np.pad(values, (window + 1 - len(values), 0), constant_values=np.nan)
            anxiety_traces.append(values[-(window + 1):])

        if len(anxiety_traces) > 0:
            arr = np.array(anxiety_traces)
            mean_trace = np.nanmean(arr, axis=0)
            std_trace = np.nanstd(arr, axis=0)
            x = np.arange(-window, 1)
            ax.plot(x, mean_trace, color=color, linewidth=2.5, label="Mean Anxiety")
            ax.fill_between(x, mean_trace - std_trace, mean_trace + std_trace,
                            color=color, alpha=0.15)
            ax.axvline(0, color="red", linestyle="--", alpha=0.6, label="Trap Hit")

        ax.set_xlabel("Steps Relative to Trap")
        ax.set_ylabel("Anticipatory Anxiety Signal")
        ax.set_title(label)
        ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "2a_anticipatory_anxiety_spike.png")


def plot_boredom_exploration(result):
    """
    2b. Dual-axis: Epsilon vs. Suddenness, showing boredom loop activation.
    """
    sd = result.step_data.copy()
    # Pick a representative early episode where boredom activates
    bored_steps = sd[sd["boredom_active"] == True]
    if len(bored_steps) > 0:
        target_ep = bored_steps["episode"].mode().values[0]
    else:
        target_ep = sd["episode"].max() // 4  # fallback early episode

    ep_data = sd[sd["episode"] == target_ep].reset_index(drop=True)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    steps = np.arange(len(ep_data))
    # Suddenness
    ax1.plot(steps, ep_data["suddenness"].values, color="#E74C3C",
             linewidth=1.8, label="Suddenness (As)", alpha=0.8)
    ax1.axhline(0.05, color="#E74C3C", linestyle=":", alpha=0.5, label="Boredom threshold (0.05)")
    ax1.set_ylabel("Suddenness (As)", color="#E74C3C")
    ax1.set_ylim(-0.02, 1.0)

    # Epsilon
    ax2.plot(steps, ep_data["epsilon"].values, color="#2ECC71",
             linewidth=2.2, label="Epsilon (ε)", alpha=0.9)
    ax2.set_ylabel("Epsilon (ε)", color="#2ECC71")

    # Highlight boredom regions
    boredom_mask = ep_data["boredom_active"].values.astype(bool)
    for i in range(len(boredom_mask)):
        if boredom_mask[i]:
            ax1.axvspan(i - 0.5, i + 0.5, color="#F39C12", alpha=0.12)

    ax1.set_xlabel("Step within Episode")
    fig.suptitle(f"Boredom–Exploration Correlation (Episode {target_ep})",
                 fontsize=13, weight="bold")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, "2b_boredom_exploration_correlation.png")


def plot_algorithm_personality(result_q, result_sarsa):
    """
    2c. Side-by-side bar chart: Anxiety + Fear levels, SARSA vs Q-Learning.
    """
    profiles = {}
    for label, res in [("Q-Learning", result_q), ("SARSA", result_sarsa)]:
        counts = res.step_data["emotion"].value_counts(normalize=True) * 100
        profiles[label] = {
            "Anxiety": counts.get("anxiety", 0),
            "Fear": counts.get("fear", 0),
            "Joy": counts.get("joy", 0),
            "Pride": counts.get("pride", 0),
            "Boredom": counts.get("boredom", 0),
        }

    emotions = list(profiles["Q-Learning"].keys())
    q_vals = [profiles["Q-Learning"][e] for e in emotions]
    s_vals = [profiles["SARSA"][e] for e in emotions]

    x = np.arange(len(emotions))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars_q = ax.bar(x - w / 2, q_vals, w, label="Q-Learning (Off-Policy)",
                    color=PALETTE["qlearn"], alpha=0.85)
    bars_s = ax.bar(x + w / 2, s_vals, w, label="SARSA (On-Policy)",
                    color=PALETTE["sarsa"], alpha=0.85)

    # Value labels
    for bar_group in [bars_q, bars_s]:
        for bar in bar_group:
            h = bar.get_height()
            if h > 0.3:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3,
                        f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(emotions)
    ax.set_ylabel("Emotion Frequency (%)")
    ax.set_title("Algorithm Personality: SARSA vs. Q-Learning (n=4)", weight="bold")
    ax.legend()
    fig.tight_layout()
    save(fig, "2c_algorithm_personality_heatmap.png")


# =============================================================================
# CATEGORY 3 — ABLATION VISUALS
# =============================================================================
def plot_ablation_bars(results_dict):
    """
    3a. 2-panel: Total Traps Hit + Avg Steps to Goal.
    """
    labels = list(results_dict.keys())
    traps = [r.episode_data["traps_hit"].sum() for r in results_dict.values()]
    goal_eps = [r.episode_data[r.episode_data["reached_goal"] == True] for r in results_dict.values()]
    avg_steps = [g["steps"].mean() if len(g) > 0 else 200 for g in goal_eps]

    colors = [PALETTE["innovative"], PALETTE["ablation"], PALETTE["ablation"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Ablation Study: Safety & Efficiency", fontsize=14, weight="bold")

    # Panel 1: Traps
    bars1 = ax1.bar(labels, traps, color=colors, alpha=0.85, edgecolor="white", linewidth=1.5)
    for bar, v in zip(bars1, traps):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + max(traps) * 0.02,
                 str(v), ha="center", fontweight="bold", fontsize=11)
    ax1.set_ylabel("Total Traps Hit")
    ax1.set_title("(a) Safety: Total Trap Activations")

    # Panel 2: Steps
    bars2 = ax2.bar(labels, avg_steps, color=colors, alpha=0.85, edgecolor="white", linewidth=1.5)
    for bar, v in zip(bars2, avg_steps):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + max(avg_steps) * 0.02,
                 f"{v:.1f}", ha="center", fontweight="bold", fontsize=11)
    ax2.set_ylabel("Avg Steps to Goal")
    ax2.set_title("(b) Efficiency: Convergence Speed")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, "3a_ablation_safety_efficiency.png")


def plot_ablation_reward_curves(results_dict):
    """
    3b. Overlay reward convergence curves for ablation configs.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    colors_list = [PALETTE["innovative"], PALETTE["ablation"], PALETTE["baseline"]]

    for (label, res), color in zip(results_dict.items(), colors_list):
        rewards = res.episode_data["total_reward"].values
        ax.plot(smooth(rewards, 20), label=label, color=color, linewidth=2.2, alpha=0.85)
        ax.plot(rewards, color=color, alpha=0.08, linewidth=0.5)

    ax.axhline(0, color="gray", linestyle=":", alpha=0.4)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward per Episode")
    ax.set_title("Ablation: Cumulative Reward Convergence", weight="bold")
    ax.legend()
    fig.tight_layout()
    save(fig, "3b_ablation_reward_convergence.png")


# =============================================================================
# CATEGORY 4 — SPATIAL AFFECTIVE MAP (the "Wow" factor)
# =============================================================================
def plot_spatial_emotion_heatmap(result, env):
    """
    4a. 5x5 grid where each cell is colored by the dominant emotion felt there.
    Red=Anxiety/Fear (near traps), Blue=Boredom (empty), Gold=Joy/Pride (near goal).
    """
    sd = result.step_data
    rows, cols = env.rows, env.cols

    # Compute dominant emotion per state
    state_emotions = {}
    for s in range(env.n_states):
        state_data = sd[sd["state"] == s]
        if len(state_data) == 0:
            state_emotions[s] = "neutral"
        else:
            state_emotions[s] = state_data["emotion"].mode().values[0]

    # Map emotions to numeric values for coloring
    emotion_to_value = {
        "anxiety": 0.0, "fear": 0.1,
        "rage": 0.2, "irritation": 0.25,
        "sadness": 0.3, "despair": 0.35, "shame": 0.4,
        "neutral": 0.5, "boredom": 0.55,
        "happiness": 0.7,
        "joy": 0.85, "pride": 0.95,
    }

    # Build heatmap grid
    grid_values = np.zeros((rows, cols))
    grid_labels = [[" " for _ in range(cols)] for _ in range(rows)]

    for s in range(env.n_states):
        r, c = divmod(s, cols)
        emo = state_emotions[s]
        grid_values[r, c] = emotion_to_value.get(emo, 0.5)
        grid_labels[r][c] = emo.capitalize()

    # Custom colormap: Red → Gray → Gold
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "emotion_map",
        ["#C0392B", "#E74C3C", "#BDC3C7", "#ECF0F1", "#F1C40F", "#FFD700"],
        N=256,
    )

    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(grid_values, cmap=cmap, vmin=0, vmax=1, aspect="equal")

    # Annotate cells
    for r in range(rows):
        for c in range(cols):
            s = r * cols + c
            label = grid_labels[r][c]

            # Special markers
            if s == env.start_state:
                label = f"START\n({label})"
            elif s == env.goal_state:
                label = f"GOAL\n({label})"
            elif s in env.trap_states:
                label = f"TRAP\n({label})"

            text_color = "white" if grid_values[r, c] < 0.25 else "black"
            ax.text(c, r, label, ha="center", va="center",
                    fontsize=8, fontweight="bold", color=text_color)

    # Grid lines
    for i in range(rows + 1):
        ax.axhline(i - 0.5, color="white", linewidth=2)
    for j in range(cols + 1):
        ax.axvline(j - 0.5, color="white", linewidth=2)

    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels([f"Col {c}" for c in range(cols)])
    ax.set_yticklabels([f"Row {r}" for r in range(rows)])
    ax.set_title("Spatial Affective Map: Dominant Emotion per Grid Cell",
                 fontsize=13, weight="bold", pad=15)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.75, pad=0.04)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["Anxiety/Fear", "Rage/Irritation",
                         "Neutral/Boredom", "Happiness", "Joy/Pride"])
    cbar.ax.tick_params(labelsize=8)

    fig.tight_layout()
    save(fig, "4a_spatial_emotion_heatmap.png")


def plot_avg_conduciveness_heatmap(result, env):
    """
    4b. 5x5 grid where each cell shows the average Conduciveness felt.
    Red = obstructive (near traps), Green = conducive (near goal).
    """
    sd = result.step_data
    rows, cols = env.rows, env.cols

    grid = np.full((rows, cols), 0.5)  # default neutral
    for s in range(env.n_states):
        state_data = sd[sd["state"] == s]
        if len(state_data) > 0:
            r, c = divmod(s, cols)
            grid[r, c] = state_data["conduciveness"].mean()

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "cond_map", ["#C0392B", "#ECF0F1", "#27AE60"], N=256
    )

    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="equal")

    for r in range(rows):
        for c in range(cols):
            s = r * cols + c
            val = grid[r, c]
            label = f"{val:.2f}"
            if s == env.start_state:
                label = f"S\n{val:.2f}"
            elif s == env.goal_state:
                label = f"G\n{val:.2f}"
            elif s in env.trap_states:
                label = f"T\n{val:.2f}"
            text_color = "white" if val < 0.3 else "black"
            ax.text(c, r, label, ha="center", va="center",
                    fontsize=9, fontweight="bold", color=text_color)

    for i in range(rows + 1):
        ax.axhline(i - 0.5, color="white", linewidth=2)
    for j in range(cols + 1):
        ax.axvline(j - 0.5, color="white", linewidth=2)

    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels([f"Col {c}" for c in range(cols)])
    ax.set_yticklabels([f"Row {r}" for r in range(rows)])
    ax.set_title("Spatial Conduciveness Map (Avg Ac per Cell)",
                 fontsize=13, weight="bold", pad=15)

    cbar = plt.colorbar(im, ax=ax, shrink=0.75, pad=0.04)
    cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["Obstructive", "Poor", "Neutral", "Good", "Conducive"])
    cbar.ax.tick_params(labelsize=8)

    fig.tight_layout()
    save(fig, "4b_spatial_conduciveness_map.png")


# =============================================================================
# SUMMARY STATS JSON
# =============================================================================
def generate_summary_json(results):
    """Write summary_stats.json with percentage improvements."""
    innovative = results["innovative"]
    no_nstep = results["no_nstep"]
    no_boredom = results["no_boredom"]
    baseline = results["baseline"]

    def metrics(res):
        ed = res.episode_data
        traps = int(ed["traps_hit"].sum())
        goal_df = ed[ed["reached_goal"] == True]
        avg_steps = float(goal_df["steps"].mean()) if len(goal_df) > 0 else float("nan")
        avg_reward = float(ed["total_reward"].mean())
        goal_rate = float(ed["reached_goal"].mean() * 100)
        return {"traps": traps, "avg_steps": avg_steps,
                "avg_reward": avg_reward, "goal_rate": goal_rate}

    m_inn = metrics(innovative)
    m_nos = metrics(no_nstep)
    m_nob = metrics(no_boredom)
    m_bas = metrics(baseline)

    trap_improvement = ((m_nos["traps"] - m_inn["traps"]) / m_nos["traps"]) * 100
    step_improvement = ((m_nos["avg_steps"] - m_inn["avg_steps"]) / m_nos["avg_steps"]) * 100
    trap_increase_without_nstep = ((m_nos["traps"] - m_inn["traps"]) / m_inn["traps"]) * 100

    stats = {
        "innovative": m_inn,
        "baseline": m_bas,
        "ablation_no_nstep": m_nos,
        "ablation_no_boredom": m_nob,
        "percentage_improvements": {
            "trap_reduction_vs_no_nstep": round(trap_improvement, 2),
            "step_efficiency_vs_no_nstep": round(step_improvement, 2),
            "trap_increase_without_nstep_pct": round(trap_increase_without_nstep, 2),
            "trap_reduction_vs_baseline": round(
                ((m_bas["traps"] - m_inn["traps"]) / m_bas["traps"]) * 100, 2
            ),
        },
        "algorithm_comparison": {
            "q_learning_cautious_emotion_pct": results.get("q_cautious", 0),
            "sarsa_cautious_emotion_pct": results.get("s_cautious", 0),
        },
    }

    path = os.path.join(OUT_DIR, "summary_stats.json")
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  [Saved] {path}")
    return stats


# =============================================================================
# MAIN
# =============================================================================
def main():
    t0 = time.time()
    N_EPS = 500

    print("=" * 60)
    print("  GENERATING FINAL PUBLICATION VISUALS")
    print("=" * 60)

    # ── Run all configs ───────────────────────────────────────────────────
    print("\n[Phase 1] Running simulations...")
    res_baseline   = run_config("Baseline (No Emotions)",
                                n_step=1, use_emotions=False, n_episodes=N_EPS)
    res_reactive   = run_config("Reactive (1-Step Emotions)",
                                n_step=1, use_emotions=True, n_episodes=N_EPS)
    res_innovative = run_config("Innovative (4-Step + Boredom)",
                                n_step=4, use_emotions=True,
                                boredom_threshold=15, n_episodes=N_EPS)
    res_no_nstep   = run_config("Ablated: No N-Step",
                                n_step=1, use_emotions=True,
                                boredom_threshold=15, n_episodes=N_EPS)
    res_no_boredom = run_config("Ablated: No Boredom",
                                n_step=4, use_emotions=True,
                                boredom_threshold=int(1e9), n_episodes=N_EPS)
    res_sarsa      = run_config("SARSA (n=4)",
                                algorithm="sarsa", n_step=4,
                                use_emotions=True, n_episodes=N_EPS)

    # ── CATEGORY 1: Paper Replication ─────────────────────────────────────
    print("\n[Phase 2] Category 1: Original Paper Replication...")
    plot_appraisal_dynamics(res_innovative)
    plot_emotion_distribution(res_innovative)
    plot_td_emotion_scatter(res_innovative)

    # ── CATEGORY 2: Innovation Proof ──────────────────────────────────────
    print("\n[Phase 3] Category 2: Innovation Proof Plots...")
    plot_anticipatory_spike(res_reactive, res_innovative)
    plot_boredom_exploration(res_innovative)
    plot_algorithm_personality(res_innovative, res_sarsa)

    # ── CATEGORY 3: Ablation Visuals ──────────────────────────────────────
    print("\n[Phase 4] Category 3: Ablation Visuals...")
    ablation_dict = {
        "Full Model": res_innovative,
        "No Boredom": res_no_boredom,
        "No N-Step": res_no_nstep,
    }
    plot_ablation_bars(ablation_dict)
    plot_ablation_reward_curves(ablation_dict)

    # ── CATEGORY 4: Spatial Maps ──────────────────────────────────────────
    print("\n[Phase 5] Category 4: Spatial Affective Maps...")
    env_for_map = UnexpectedFailureEnv()
    plot_spatial_emotion_heatmap(res_innovative, env_for_map)
    plot_avg_conduciveness_heatmap(res_innovative, env_for_map)

    # ── Summary JSON ──────────────────────────────────────────────────────
    print("\n[Phase 6] Writing summary statistics...")
    q_counts = res_innovative.step_data["emotion"].value_counts(normalize=True) * 100
    s_counts = res_sarsa.step_data["emotion"].value_counts(normalize=True) * 100
    stats = generate_summary_json({
        "innovative": res_innovative,
        "baseline": res_baseline,
        "no_nstep": res_no_nstep,
        "no_boredom": res_no_boredom,
        "q_cautious": round(q_counts.get("anxiety", 0) + q_counts.get("fear", 0), 2),
        "s_cautious": round(s_counts.get("anxiety", 0) + s_counts.get("fear", 0), 2),
    })

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  ALL VISUALS GENERATED in {elapsed:.1f}s")
    print(f"  Output folder: {OUT_DIR}")
    print(f"  Total plots: 9 PNGs + 1 JSON")
    print(f"{'=' * 60}")

    # Print key stats
    pi = stats["percentage_improvements"]
    print(f"\n  KEY METRICS FOR PAPER:")
    print(f"    Trap reduction vs No-NStep:  {pi['trap_reduction_vs_no_nstep']}%")
    print(f"    Step efficiency vs No-NStep: {pi['step_efficiency_vs_no_nstep']}%")
    print(f"    Trap reduction vs Baseline:  {pi['trap_reduction_vs_baseline']}%")


if __name__ == "__main__":
    main()
