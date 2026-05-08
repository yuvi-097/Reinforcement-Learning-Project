"""
performance_analysis.py — Validation & Ablation Script for SVNIT RL Project

Generates quantitative data for the 'Results' and 'Ablation Study'
sections of the Semester-VI 12-page paper.

Features:
1. QUANTITATIVE COMPARISON:
   - Baseline (1-step Q-Learning, No Emotions)
   - Reactive (1-step TD Emotions, Original model)
   - Innovative (n-step TD Emotions + Boredom Loop)
   Generates plots for Cumulative Reward, Trap Activation Count, and Learning Stability.

2. ABLATION STUDY:
   - Evaluates "Leave-One-Out" configs on the Innovative agent:
     -> No Boredom Loop
     -> No n-step Foresight (1-step only)
   - Generates 'ablation_steps_to_goal.csv'.

3. ALGORITHM BEHAVIORAL ANALYSIS:
   - Compares Q-Learning vs SARSA (both n-step) to record Average Anxiety Intensity.

DISCUSSION (For SVNIT RL Syllabus context):
  - Exploration-Exploitation Trade-off: The Boredom loop dynamically forces exploration
    when TD-errors decay (plateau), preventing convergence to local optima. The 
    variance of the TD-error spikes when Boredom activates, showing renewed learning.
  - Bootstrapping: N-step bootstrapping (G = R_t+1 + ... + γ^n Q(S_t+n, A_t+n)) allows
    rewards/penalties to propagate back n-steps immediately. This provides "Temporal
    Affective Foresight," resulting in the agent predicting traps mathematically and
    experiencing "Anticipatory Anxiety" earlier.
  - SARSA vs Q-Learning: Being on-policy, SARSA evaluates the epsilon-greedy actions it
    actually takes. Because exploration near traps can be fatal, SARSA explicitly learns a
    more cautious/anxious emotional profile than Q-Learning (off-policy), which assumes
    perfect exploitation next step.

Usage:
    python3 performance_analysis.py
"""

import os
import sys
import time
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

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
os.makedirs(RESULTS_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})

def smooth(data, window=20):
    return pd.Series(data).rolling(window=window, min_periods=1).mean().values

# ─────────────────────────────────────────────────────────────────────────────
# 1. Quantitative Comparison (Innovation vs Baseline)
# ─────────────────────────────────────────────────────────────────────────────
def run_quantitative_comparison(n_episodes=500):
    print("\n" + "="*50)
    print("1. RUNNING QUANTITATIVE COMPARISON")
    print("="*50)

    configs = {
        "A) Baseline": {
            "algorithm": "q_learning", "n_step": 1, "use_emotions": False, "boredom_threshold": int(1e9)
        },
        "B) Reactive": {
            "algorithm": "q_learning", "n_step": 1, "use_emotions": True, "boredom_threshold": int(1e9)
        },
        "C) Innovative": {
            "algorithm": "q_learning", "n_step": 4, "use_emotions": True, "boredom_threshold": 15
        }
    }

    results = {}
    colors = {"A) Baseline": "#7F8C8D", "B) Reactive": "#3498DB", "C) Innovative": "#2ECC71"}

    for label, cfg in configs.items():
        print(f"  Running {label}...")
        env = UnexpectedFailureEnv()
        agent = RLAgent(
            env.n_states, env.n_actions,
            algorithm=cfg["algorithm"],
            n_step=cfg["n_step"],
            boredom_threshold=cfg["boredom_threshold"]
        )
        res = run_simulation(
            env, agent, n_episodes=n_episodes,
            use_emotions=cfg["use_emotions"], use_behavior_mod=cfg["use_emotions"],
            emotion_mode="svm", verbose=False
        )
        results[label] = res

    # Plot 1: Cumulative Reward (Learning Curve)
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, res in results.items():
        rewards = res.episode_data["total_reward"].values
        ax.plot(smooth(rewards, 20), label=label, color=colors[label], linewidth=2.5)
    ax.set_title("Quantitative Comparison: Reward per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward (Smoothed)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "quant_cumulative_reward.png"))
    plt.close(fig)

    # Plot 2: Trap Activation Count
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(results.keys())
    traps = [res.episode_data["traps_hit"].sum() for res in results.values()]
    ax.bar(labels, traps, color=[colors[l] for l in labels], alpha=0.85)
    for i, v in enumerate(traps):
        ax.text(i, v + max(traps)*0.02, str(v), ha='center', fontweight='bold')
    ax.set_title("Quantitative Comparison: Total Traps Hit")
    ax.set_ylabel("Total Traps Activated")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "quant_traps_hit.png"))
    plt.close(fig)

    # Plot 3: Learning Stability (TD-Error Variance)
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, res in results.items():
        td_var = res.step_data.groupby("episode")["td_error"].var().fillna(0).values
        ax.plot(smooth(td_var, 15), label=label, color=colors[label], linewidth=2.0, alpha=0.8)
    ax.set_title("Learning Stability: Variance of TD-Error over Episodes")
    ax.set_xlabel("Episode")
    ax.set_ylabel("TD-Error Variance (Smoothed)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "quant_learning_stability.png"))
    plt.close(fig)
    print("  [Saved Quantitative Plots]")

    return results

# ─────────────────────────────────────────────────────────────────────────────
# 2. Ablation Study
# ─────────────────────────────────────────────────────────────────────────────
def run_ablation_study(n_episodes=500):
    print("\n" + "="*50)
    print("2. RUNNING ABLATION STUDY")
    print("="*50)

    configs = {
        "Innovative (Full)": {
            "n_step": 4, "boredom_threshold": 15
        },
        "Ablation: No Boredom": {
            "n_step": 4, "boredom_threshold": int(1e9)
        },
        "Ablation: No N-Step": {
            "n_step": 1, "boredom_threshold": 15
        }
    }

    ablation_data = []

    for label, cfg in configs.items():
        print(f"  Running {label}...")
        env = UnexpectedFailureEnv()
        agent = RLAgent(
            env.n_states, env.n_actions,
            algorithm="q_learning",
            n_step=cfg["n_step"],
            boredom_threshold=cfg["boredom_threshold"]
        )
        res = run_simulation(
            env, agent, n_episodes=n_episodes,
            use_emotions=True, use_behavior_mod=True,
            emotion_mode="svm", verbose=False
        )
        # Calculate Average Steps to Goal
        # Filter only episodes where goal was reached
        goal_eps = res.episode_data[res.episode_data["reached_goal"] == True]
        avg_steps = goal_eps["steps"].mean() if not goal_eps.empty else np.nan
        total_traps = res.episode_data["traps_hit"].sum()

        ablation_data.append({
            "Configuration": label,
            "Avg Steps to Goal": avg_steps,
            "Total Traps Hit": total_traps
        })
    
    df_ablation = pd.DataFrame(ablation_data)
    csv_path = os.path.join(RESULTS_DIR, "ablation_steps_to_goal.csv")
    df_ablation.to_csv(csv_path, index=False)
    print(f"  [Saved Ablation Data: {csv_path}]")
    print(df_ablation.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# 3. Algorithm Behavioral Analysis (SARSA vs Q-Learning)
# ─────────────────────────────────────────────────────────────────────────────
def run_behavioral_analysis(n_episodes=500):
    print("\n" + "="*50)
    print("3. ALGORITHM BEHAVIORAL ANALYSIS")
    print("="*50)

    algorithms = ["q_learning", "sarsa"]
    results = {}

    for algo in algorithms:
        print(f"  Running {algo.upper()}...")
        env = UnexpectedFailureEnv()
        agent = RLAgent(
            env.n_states, env.n_actions,
            algorithm=algo,
            n_step=4,
            boredom_threshold=15
        )
        res = run_simulation(
            env, agent, n_episodes=n_episodes,
            use_emotions=True, use_behavior_mod=True,
            emotion_mode="svm", verbose=False
        )
        results[algo] = res
    
    print("\n  Behavioral Profile Comparison:")
    for algo, res in results.items():
        step_df = res.step_data
        # Calculate frequency of "anxiety" and "fear"
        counts = step_df["emotion"].value_counts(normalize=True)
        anxiety_intensity = counts.get("anxiety", 0.0) * 100
        fear_intensity = counts.get("fear", 0.0) * 100
        total_cautious_intensity = anxiety_intensity + fear_intensity
        
        print(f"    Agent: {algo.upper()}")
        print(f"      Average Anxiety Frequency:  {anxiety_intensity:.2f}%")
        print(f"      Average Fear Frequency:     {fear_intensity:.2f}%")
        print(f"      Combined Cautious Emotion:  {total_cautious_intensity:.2f}%")

if __name__ == "__main__":
    start_time = time.time()
    
    # 500 episodes as requested
    run_quantitative_comparison(n_episodes=500)
    run_ablation_study(n_episodes=500)
    run_behavioral_analysis(n_episodes=500)

    print(f"\nAll validations completed in {time.time() - start_time:.1f}s.")
    print(f"Check the '{RESULTS_DIR}' folder for PNG plots and CSV files.")
