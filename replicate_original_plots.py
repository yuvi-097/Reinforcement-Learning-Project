"""
replicate_original_plots.py — Replication of 6 Core Paper Figures
Using Upgraded N-Step Proactive Emotion-Aware RL Model

Generates:
  1. Emotion Distribution per Episode (stacked bars)
  2. 4-Panel Appraisal Dynamics (line subplots)
  3. TD-Error vs. Emotion Scatter (SVM clusters)
  4. Policy Behavior Curves (ε, α with emotion annotations)
  5. Reward Comparison: Proactive vs. Baseline (smoothed lines)
  6. Experiment 1: Power vs. Emotion (heat-strip)

All plots saved to paper_replication_plots/ as high-resolution PNGs.
"""

import os
import sys
import time
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from collections import Counter

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment import UnexpectedFailureEnv
from rl_agent import RLAgent
from simulation import run_simulation
from emotion_model import EmotionPredictor, RuleBasedEmotionPredictor

# ── Output ────────────────────────────────────────────────────────────────────
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "paper_replication_plots")
os.makedirs(OUT, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 200,
    "figure.facecolor": "white",
    "axes.facecolor": "#F8F9FA",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

EMOTION_COLORS = {
    "joy":        "#FFD700",
    "pride":      "#F39C12",
    "happiness":  "#F1C40F",
    "boredom":    "#95A5A6",
    "fear":       "#E74C3C",
    "anxiety":    "#C0392B",
    "rage":       "#8E44AD",
    "irritation": "#E67E22",
    "sadness":    "#3498DB",
    "despair":    "#1ABC9C",
    "shame":      "#7F8C8D",
    "neutral":    "#BDC3C7",
}

ALL_EMOTIONS = ["joy", "pride", "happiness", "boredom", "fear",
                "anxiety", "rage", "irritation", "sadness", "despair", "shame"]

def smooth(data, w=20):
    return pd.Series(data).rolling(window=w, min_periods=1).mean().values

def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  [Saved] {p}")


# =============================================================================
# PLOT 1: Emotion Distribution per Episode (Stacked Bar)
# =============================================================================
def plot_1_emotion_distribution(result):
    """Stacked bars: emotion % across 500 episodes, grouped into 10 bins."""
    sd = result.step_data.copy()
    max_ep = int(sd["episode"].max()) + 1
    n_bins = 10
    bin_size = max_ep // n_bins

    fig, ax = plt.subplots(figsize=(12, 6))
    bottom = np.zeros(n_bins)
    bin_labels = []

    for i in range(n_bins):
        lo, hi = i * bin_size, (i + 1) * bin_size
        bin_labels.append(f"{lo+1}–{hi}")

    for emo in ALL_EMOTIONS:
        vals = []
        for i in range(n_bins):
            lo, hi = i * bin_size, (i + 1) * bin_size
            chunk = sd[(sd["episode"] >= lo) & (sd["episode"] < hi)]
            total = len(chunk) if len(chunk) > 0 else 1
            count = (chunk["emotion"] == emo).sum()
            vals.append(count / total * 100)
        vals = np.array(vals)
        color = EMOTION_COLORS.get(emo, "#CCC")
        ax.bar(range(n_bins), vals, bottom=bottom, label=emo.capitalize(),
               color=color, edgecolor="white", linewidth=0.4, width=0.85)
        bottom += vals

    ax.set_xticks(range(n_bins))
    ax.set_xticklabels(bin_labels, rotation=35, ha="right", fontsize=8)
    ax.set_xlabel("Episode Range")
    ax.set_ylabel("Emotion Frequency (%)")
    ax.set_title("Fig. 1 — Emotion Distribution Across Training (500 Episodes)",
                 fontweight="bold")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7,
              ncol=1, framealpha=0.9)
    ax.set_ylim(0, 105)
    fig.tight_layout()
    save(fig, "fig1_emotion_distribution.png")


# =============================================================================
# PLOT 2: 4-Panel Appraisal Dynamics
# =============================================================================
def plot_2_appraisal_dynamics(result):
    """4 subplots: As, Ag, Ac, Ap over one representative episode."""
    sd = result.step_data
    # Pick a mid-training episode with decent length
    mid_ep = int(sd["episode"].max()) // 4
    ep_data = sd[sd["episode"] == mid_ep].reset_index(drop=True)
    if len(ep_data) < 5:
        # Fallback: use a longer episode
        ep_lens = sd.groupby("episode").size()
        mid_ep = int(ep_lens.idxmax())
        ep_data = sd[sd["episode"] == mid_ep].reset_index(drop=True)

    steps = np.arange(len(ep_data))
    dims = [
        ("suddenness",     "Suddenness (As)",       "#E74C3C"),
        ("goal_relevance", "Goal Relevance (Agr)",   "#3498DB"),
        ("conduciveness",  "Conduciveness (Ac)",     "#27AE60"),
        ("power",          "Power (Ap)",             "#F39C12"),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(f"Fig. 2 — Appraisal Dynamics (Episode {mid_ep})",
                 fontsize=14, fontweight="bold")

    for ax, (col, label, color) in zip(axes, dims):
        raw = ep_data[col].values
        ax.fill_between(steps, 0, raw, color=color, alpha=0.12)
        ax.plot(steps, raw, color=color, alpha=0.3, linewidth=0.7)
        ax.plot(steps, smooth(raw, 3), color=color, linewidth=2.2, label=label)
        ax.set_ylabel(label, fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.7)

        # Annotate emotions at key spikes
        if col == "suddenness":
            peak_idx = np.argmax(raw)
            emo_at_peak = ep_data.loc[peak_idx, "emotion"]
            ax.annotate(f"'{emo_at_peak}'", xy=(peak_idx, raw[peak_idx]),
                        xytext=(peak_idx + 3, min(raw[peak_idx] + 0.15, 1.0)),
                        fontsize=7, color=color, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=color, lw=0.8))

    axes[-1].set_xlabel("Step within Episode")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, "fig2_appraisal_dynamics.png")


# =============================================================================
# PLOT 3: TD Error vs. Emotion Scatter
# =============================================================================
def plot_3_td_emotion_scatter(result):
    """Scatter: X = n-step TD error, Y = Conduciveness, color = emotion."""
    sd = result.step_data.copy()
    # Subsample for readability
    if len(sd) > 6000:
        sd = sd.sample(6000, random_state=42)

    fig, ax = plt.subplots(figsize=(10, 7))
    legend_handles = []

    for emo in ALL_EMOTIONS:
        mask = sd["emotion"] == emo
        if mask.sum() == 0:
            continue
        color = EMOTION_COLORS.get(emo, "#AAA")
        ax.scatter(sd.loc[mask, "td_error"],
                   sd.loc[mask, "conduciveness"],
                   c=color, alpha=0.4, s=14, edgecolors="none",
                   label=emo.capitalize())
        legend_handles.append(
            Line2D([0], [0], marker="o", color="w", markerfacecolor=color,
                   markersize=8, label=emo.capitalize())
        )

    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5,
               label="Neutral Conduciveness")
    ax.axvline(0.0, color="gray", linestyle=":", alpha=0.3)
    ax.set_xlabel("N-Step TD Error (δₙ)")
    ax.set_ylabel("Goal Conduciveness (Ac)")
    ax.set_title("Fig. 3 — TD-Error vs. Emotion: Affective Clustering",
                 fontweight="bold")
    ax.legend(handles=legend_handles, bbox_to_anchor=(1.01, 1),
              loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    save(fig, "fig3_td_vs_emotion_scatter.png")


# =============================================================================
# PLOT 4: Policy Behavior Curves (ε and α)
# =============================================================================
def plot_4_policy_behavior(result):
    """
    Line plot of base ε and α over episodes, with markers where
    BehaviorModifier spiked/dropped them due to emotions.
    """
    ed = result.episode_data.copy()
    episodes = ed["episode"].values
    epsilons = ed["final_epsilon"].values
    alphas = ed["final_alpha"].values

    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax2 = ax1.twinx()

    # ε curve
    ax1.plot(episodes, epsilons, color="#2ECC71", linewidth=1.8, alpha=0.9,
             label="ε (Exploration Rate)")
    ax1.set_ylabel("Epsilon (ε)", color="#2ECC71", fontsize=11)
    ax1.set_ylim(0, max(epsilons) * 1.15)

    # α curve
    ax2.plot(episodes, alphas, color="#9B59B6", linewidth=1.8, alpha=0.9,
             label="α (Learning Rate)")
    ax2.set_ylabel("Alpha (α)", color="#9B59B6", fontsize=11)

    # Annotate dominant emotion at key episodes
    checkpoints = np.linspace(0, len(ed) - 1, 8, dtype=int)
    for idx in checkpoints:
        emo = ed.iloc[idx]["dominant_emotion"]
        ep = ed.iloc[idx]["episode"]
        eps_val = epsilons[idx]
        color = EMOTION_COLORS.get(emo, "#999")
        ax1.annotate(emo.capitalize(),
                     xy=(ep, eps_val),
                     xytext=(ep, eps_val + max(epsilons) * 0.08),
                     fontsize=7, color=color, fontweight="bold",
                     ha="center",
                     arrowprops=dict(arrowstyle="->", color=color, lw=0.7))

    ax1.set_xlabel("Episode")
    fig.suptitle("Fig. 4 — Policy Behavior: ε and α with Emotion Annotations",
                 fontsize=13, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right",
               fontsize=8, framealpha=0.9)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, "fig4_policy_behavior_curves.png")


# =============================================================================
# PLOT 5: Reward Comparison — Proactive vs. Baseline
# =============================================================================
def plot_5_reward_comparison(result_innovative, result_baseline):
    """Smoothed reward comparison: N-step proactive vs 1-step baseline."""
    fig, ax = plt.subplots(figsize=(11, 5))

    r_inn = result_innovative.episode_data["total_reward"].values
    r_bas = result_baseline.episode_data["total_reward"].values

    # Raw faint lines
    ax.plot(r_inn, color="#2ECC71", alpha=0.08, linewidth=0.5)
    ax.plot(r_bas, color="#95A5A6", alpha=0.08, linewidth=0.5)

    # Smoothed bold lines
    ax.plot(smooth(r_inn, 25), color="#2ECC71", linewidth=2.5,
            label="Proactive (n=4, Emotions + Boredom)")
    ax.plot(smooth(r_bas, 25), color="#95A5A6", linewidth=2.5,
            label="Baseline (1-step, No Emotions)")

    ax.axhline(0, color="gray", linestyle=":", alpha=0.4)

    # Shade the convergence advantage
    s_inn = smooth(r_inn, 25)
    s_bas = smooth(r_bas, 25)
    ax.fill_between(range(len(s_inn)), s_bas, s_inn,
                    where=(s_inn > s_bas), alpha=0.08, color="#2ECC71",
                    label="Innovation advantage")

    # Mark first episode crossing zero
    cross_inn = np.argmax(s_inn > 0) if np.any(s_inn > 0) else len(s_inn)
    cross_bas = np.argmax(s_bas > 0) if np.any(s_bas > 0) else len(s_bas)
    if cross_inn < len(s_inn):
        ax.axvline(cross_inn, color="#2ECC71", linestyle="--", alpha=0.4)
        ax.text(cross_inn + 3, ax.get_ylim()[1] * 0.85,
                f"Proactive → 0\n(Ep {cross_inn})", fontsize=8, color="#2ECC71")
    if cross_bas < len(s_bas):
        ax.axvline(cross_bas, color="#95A5A6", linestyle="--", alpha=0.4)
        ax.text(cross_bas + 3, ax.get_ylim()[1] * 0.70,
                f"Baseline → 0\n(Ep {cross_bas})", fontsize=8, color="#95A5A6")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward per Episode")
    ax.set_title("Fig. 5 — Reward Convergence: Proactive Agent vs. Baseline",
                 fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    save(fig, "fig5_reward_comparison.png")


# =============================================================================
# PLOT 6: Power vs. Emotion (Experiment 1 Heat-Strip)
# =============================================================================
def plot_6_power_vs_emotion():
    """
    Fixed event: S=0.8, G=0.8, C=0.2.
    Vary Power from 0.0 to 1.0 in 21 steps.
    Show shift from Fear (low power) to Rage (high power).
    Uses both Rule-Based and SVM predictors.
    """
    power_values = np.linspace(0.0, 1.0, 21)

    # Rule-based predictions
    rule_pred = RuleBasedEmotionPredictor()
    rule_emotions = [rule_pred.predict(np.array([0.8, 0.8, 0.2, p]))
                     for p in power_values]

    # SVM predictions
    svm_pred = EmotionPredictor(mode="svm")
    svm_emotions = [svm_pred.predict(np.array([0.8, 0.8, 0.2, p]))
                    for p in power_values]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    fig.suptitle("Fig. 6 — Experiment 1: Power vs. Emotion (Fixed S=0.8, G=0.8, C=0.2)",
                 fontsize=13, fontweight="bold")

    for ax, emotions, title in [
        (ax1, rule_emotions, "Rule-Based Predictor"),
        (ax2, svm_emotions, "SVM Classifier"),
    ]:
        colors = [EMOTION_COLORS.get(e, "#CCC") for e in emotions]
        for i, (p, emo, col) in enumerate(zip(power_values, emotions, colors)):
            ax.barh(0, 1, left=i, color=col, edgecolor="white", linewidth=0.5)
            ax.text(i + 0.5, 0, emo[:3].upper(), ha="center", va="center",
                    fontsize=7, fontweight="bold",
                    color="white" if emo in ["fear", "anxiety", "rage", "despair"] else "black")

        ax.set_yticks([])
        ax.set_title(title, fontsize=10, pad=3)
        ax.set_xlim(0, len(power_values))

        # Power axis labels
        tick_positions = np.arange(0.5, len(power_values), 1)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([f"{p:.2f}" for p in power_values],
                           rotation=45, ha="right", fontsize=7)

    ax2.set_xlabel("Power (Ap)")

    # Legend
    unique_emotions = sorted(set(rule_emotions + svm_emotions))
    patches = [mpatches.Patch(color=EMOTION_COLORS.get(e, "#CCC"),
                              label=e.capitalize()) for e in unique_emotions]
    fig.legend(handles=patches, loc="center right",
               bbox_to_anchor=(1.12, 0.5), fontsize=8)

    fig.tight_layout(rect=[0, 0, 0.90, 0.94])
    save(fig, "fig6_power_vs_emotion.png")


# =============================================================================
# MAIN
# =============================================================================
def main():
    t0 = time.time()
    N = 500

    print("=" * 60)
    print("  GENERATING 6 PAPER REPLICATION PLOTS")
    print("=" * 60)

    # ── Run simulations ───────────────────────────────────────────────────
    print("\n[1/3] Running Innovative Agent (n=4, Emotions, Boredom)...")
    env1 = UnexpectedFailureEnv()
    agent1 = RLAgent(env1.n_states, env1.n_actions,
                     algorithm="q_learning", n_step=4, boredom_threshold=15)
    res_innovative = run_simulation(
        env1, agent1, n_episodes=N,
        use_emotions=True, use_behavior_mod=True,
        emotion_mode="svm", verbose=False,
    )

    print("[2/3] Running Baseline Agent (1-step, No Emotions)...")
    env2 = UnexpectedFailureEnv()
    agent2 = RLAgent(env2.n_states, env2.n_actions,
                     algorithm="q_learning", n_step=1,
                     boredom_threshold=int(1e9))
    res_baseline = run_simulation(
        env2, agent2, n_episodes=N,
        use_emotions=False, verbose=False,
    )

    # ── Generate all 6 figures ────────────────────────────────────────────
    print("\n[3/3] Generating plots...")

    print("  Plot 1: Emotion Distribution...")
    plot_1_emotion_distribution(res_innovative)

    print("  Plot 2: Appraisal Dynamics...")
    plot_2_appraisal_dynamics(res_innovative)

    print("  Plot 3: TD-Error vs Emotion...")
    plot_3_td_emotion_scatter(res_innovative)

    print("  Plot 4: Policy Behavior Curves...")
    plot_4_policy_behavior(res_innovative)

    print("  Plot 5: Reward Comparison...")
    plot_5_reward_comparison(res_innovative, res_baseline)

    print("  Plot 6: Power vs Emotion...")
    plot_6_power_vs_emotion()

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  ALL 6 FIGURES GENERATED in {elapsed:.1f}s")
    print(f"  Output: {OUT}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
