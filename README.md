# 🧠 Emotion-Aware Reinforcement Learning Agent

> An RL agent that learns tasks, computes cognitive appraisals from RL signals, generates emotions, and uses those emotions to dynamically influence its behavior.

Based on the paper: *"Modeling Cognitive-Affective Processes with Appraisal and Reinforcement Learning"*

---

## 🏗️ Architecture

```
Environment (MDP)
       ↓
RL Agent (Q-Learning)     ←── learns policy, computes Q-values & TD error
       ↓
Appraisal Module          ←── extracts cognitive appraisals from RL signals
       ↓
Emotion Predictor         ←── maps appraisals → emotions (Rule-based / SVM)
       ↓
Behavior Modifier         ←── emotions alter exploration rate, learning rate
       ↓
Agent Behavior Changes    ←── fear → cautious, boredom → explore, etc.
```

---

## 📁 Project Structure

```
EmotionRL/
│
├── environment.py         # 3 Grid-World MDPs
├── rl_agent.py            # Q-Learning agent with TD error tracking
├── appraisal.py           # Cognitive appraisal computation
├── emotion_model.py       # Emotion prediction (rule-based + SVM)
├── behavior_modifier.py   # Emotion → policy modulation
├── simulation.py          # Multi-episode simulation engine
├── visualization.py       # Publication-quality plots
├── main.py                # Entry point — runs all experiments
├── requirements.txt       # Python dependencies
├── README.md              # This file
└── plots/                 # Generated visualizations
```

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run All Experiments

```bash
python main.py
```

This runs 3 experiments and generates plots in `plots/`.

---

## 🧩 Modules

### `environment.py` — Three Grid-World MDPs

| Environment | Description |
|---|---|
| **GoalReachingEnv** | 5×5 grid, deterministic, step penalty + goal reward |
| **UnexpectedFailureEnv** | 5×5 grid with stochastic trap tiles (teleport back) |
| **ControllableObstacleEnv** | 6×6 grid with walls, penalty zones, bonus zones |

### `rl_agent.py` — Q-Learning Agent

- Tabular Q-learning with ε-greedy action selection
- Tracks transition frequencies for suddenness computation
- Exposes TD error, Q-values, and transition probabilities

### `appraisal.py` — Cognitive Appraisal Module

Computes 4 dimensions from RL signals:

| Dimension | Formula | Interpretation |
|---|---|---|
| **Suddenness** | `1 − P(s'|s,a)` | Rare transitions → surprising |
| **Goal Relevance** | `|TD error| / max_TD` | Large errors → important event |
| **Conduciveness** | `clamp(δ, −1, 1)·0.5+0.5` | Positive δ → good outcome |
| **Power** | `(mean Q − min Q) / (max Q − min Q)` | More options → more control |

### `emotion_model.py` — Emotion Prediction

- **Rule-based**: Deterministic threshold mapping
- **SVM classifier**: Trained on 2200 synthetic samples (Gaussian per emotion)
- Supports 11 emotions: joy, happiness, pride, boredom, fear, sadness, shame, irritation, rage, anxiety, despair

### `behavior_modifier.py` — Emotion → Policy Modulation

| Emotion | Effect |
|---|---|
| Fear | ε ↓ 50% (play safe) |
| Anger/Rage | ε ↑ 30-40% (risk-taking) |
| Boredom | ε ↑ 80% (seek novelty) |
| Joy/Pride | ε ↓ 20-25% (stabilize) |
| Despair | α ↓ 40% (low motivation) |
| Anxiety | ε ↓ 30%, α ↓ 10% |

---

## 📊 Experiments

### Experiment 1: Same Event → Different Emotions
Shows that identical events produce different emotions based on perceived "power" (control):
- **Low power** → Fear (helplessness)
- **Medium power** → Anxiety / Sadness
- **High power** → Anger / Rage (controllable threat)

### Experiment 2: Emotion-Aware vs Baseline
Runs both agents across all 3 environments (500 episodes each) and compares rewards and goal rates.

### Experiment 3: Learning Curve Analysis
Analyzes how emotions change over training and affect convergence speed, showing early vs late performance and emotion distribution shifts.

---

## 📈 Generated Plots

| Plot | Description |
|---|---|
| `emotion_distribution_*.png` | Stacked bar of emotion frequencies per episode range |
| `appraisals_over_time_*.png` | 4-panel: S, G, C, P over training steps |
| `td_vs_emotion_*.png` | TD error scatter colored by emotion |
| `policy_behavior_*.png` | ε and α over episodes with emotion shading |
| `reward_comparison_*.png` | Smoothed reward: emotion-aware vs baseline |
| `learning_curves_*.png` | 3-panel: reward, steps, TD error comparison |
| `experiment1_power_vs_emotion.png` | Power → emotion mapping demo |

---

## 🔑 Key Insights

1. **Emotions emerge naturally** from the RL learning process via appraisal dimensions
2. **Fear makes agents cautious** — they exploit known safe paths
3. **Boredom drives exploration** — agents discover new strategies when nothing interesting happens
4. **Despair reduces learning** — agents "give up" in hopeless situations
5. **The same event produces different emotions** depending on context (power/control)

---

## 📚 References

- Moerland, T.M., Broekens, J., & Jonker, C.M. (2018). *Modeling Cognitive-Affective Processes with Appraisal and Reinforcement Learning*
- Scherer, K.R. (2001). Appraisal Theory (Component Process Model)
- Watkins, C.J., & Dayan, P. (1992). Q-learning

---

## 📜 License

MIT License — Academic and research use.
