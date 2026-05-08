# 🧠 EmotionRL — Complete Project Walkthrough

> **Purpose of this document**: If you ever forget what this project does, read this top-to-bottom. Every file, every function, every formula, and every design decision is explained here in plain language. Nothing is skipped.

---

## Table of Contents

1. [What is This Project?](#1-what-is-this-project)
2. [The Big Idea (In Plain English)](#2-the-big-idea-in-plain-english)
3. [Architecture & Data Flow](#3-architecture--data-flow)
4. [Project File Map](#4-project-file-map)
5. [File-by-File Deep Dive](#5-file-by-file-deep-dive)
   - 5.1 [environment.py — The World the Agent Lives In](#51-environmentpy--the-world-the-agent-lives-in)
   - 5.2 [rl_agent.py — The Brain of the Agent](#52-rl_agentpy--the-brain-of-the-agent)
   - 5.3 [appraisal.py — The Agent's "Perception of Events"](#53-appraisalpy--the-agents-perception-of-events)
   - 5.4 [emotion_model.py — From Perception to Feeling](#54-emotion_modelpy--from-perception-to-feeling)
   - 5.5 [behavior_modifier.py — Emotions Change Behavior](#55-behavior_modifierpy--emotions-change-behavior)
   - 5.6 [simulation.py — The Engine That Runs Everything](#56-simulationpy--the-engine-that-runs-everything)
   - 5.7 [visualization.py — Making Pretty Plots](#57-visualizationpy--making-pretty-plots)
   - 5.8 [main.py — The Entry Point](#58-mainpy--the-entry-point)
   - 5.9 [compare_results.py — Algorithm Comparison](#59-compare_resultspy--algorithm-comparison)
   - 5.10 [evaluate_innovation.py — Ablation Study](#510-evaluate_innovationpy--ablation-study)
   - 5.11 [performance_analysis.py — Quantitative Analysis](#511-performance_analysispy--quantitative-analysis)
   - 5.12 [generate_report.py — DOCX Report Generator](#512-generate_reportpy--docx-report-generator)
6. [The Three Experiments in main.py](#6-the-three-experiments-in-mainpy)
7. [Key Mathematical Formulas](#7-key-mathematical-formulas)
8. [The Three Innovations (What Makes This Project Special)](#8-the-three-innovations-what-makes-this-project-special)
9. [All 11 Emotions and What They Do](#9-all-11-emotions-and-what-they-do)
10. [How to Run Everything](#10-how-to-run-everything)
11. [Generated Output Files](#11-generated-output-files)
12. [Key Insights & Findings](#12-key-insights--findings)
13. [Dependencies](#13-dependencies)
14. [Reference Paper](#14-reference-paper)

---

## 1. What is This Project?

This is an **Emotion-Aware Reinforcement Learning** system. It is a B.Tech III (AI) Semester-VI project for SVNIT, for the subject **AI332: Reinforcement Learning**.

In normal Reinforcement Learning, an agent learns to navigate a grid world by trial and error — it gets rewards for reaching goals and penalties for bad actions. That's it. The agent has no "feelings."

**This project adds a full emotional system on top of standard RL.** The agent doesn't just learn from rewards — it also:
1. **Perceives** what happened (was it expected? was it good or bad? does it have control?)
2. **Feels** an emotion based on that perception (fear, joy, boredom, rage, etc.)
3. **Changes its behavior** because of that emotion (fear → be cautious; boredom → explore more)

This mimics how humans and animals learn: our emotions are not just side effects — they actively guide our decisions.

> **Based on the paper**: *"Modeling Cognitive-Affective Processes with Appraisal and Reinforcement Learning"* by Moerland, Broekens, & Jonker (2018)

---

## 2. The Big Idea (In Plain English)

Imagine you're walking through a forest:

1. **You take a step** → something happens (you see a snake)
2. **Your brain evaluates the event**:
   - Was it sudden/unexpected? → YES (high suddenness)
   - Is it relevant to your goal (staying alive)? → YES (high goal-relevance)
   - Is it good or bad? → BAD (low conduciveness)
   - Do you have control? → DEPENDS (power)
3. **An emotion emerges**: If you have low control → **Fear**. If you have high control → **Anger** (you can fight it)
4. **Your behavior changes**: Fear → you freeze and take the safe path. Anger → you push through aggressively

This project implements exactly this loop for an RL agent navigating grid worlds.

---

## 3. Architecture & Data Flow

Here is the complete pipeline that runs **every single step** the agent takes:

```mermaid
graph TD
    A["Environment (Grid World MDP)"] -->|"state, reward, done"| B["RL Agent (Q-Learning / SARSA / Expected SARSA)"]
    B -->|"Q-values, TD error, transition counts"| C["Appraisal Module"]
    C -->|"4D appraisal vector: [S, G, C, P]"| D["Emotion Predictor (Rule-based or SVM)"]
    D -->|"predicted emotion (e.g. 'fear')"| E["Behavior Modifier"]
    E -->|"modified ε and α"| B
    B -->|"action"| A
```

**Step-by-step per training step:**

1. Agent is in state `s`, chooses action `a` (ε-greedy)
2. Environment returns `next_state`, `reward`, `done`
3. Agent computes TD error `δ` (or n-step return `G`)
4. Appraisal module reads the agent's signals and computes 4 numbers:
   - **Suddenness**: how unexpected was this transition?
   - **Goal Relevance**: how important is this event?
   - **Conduciveness**: was this event good or bad?
   - **Power**: how much control does the agent have?
5. Emotion predictor maps `[S, G, C, P]` → one of 11 emotions
6. Behavior modifier adjusts `epsilon` (exploration rate) and `alpha` (learning rate) based on the emotion
7. Agent takes next action with modified parameters
8. Repeat for the entire episode, then decay epsilon

---

## 4. Project File Map

```
EmotionRL/
│
├── environment.py           # 3 grid-world environments (MDP definitions)
├── rl_agent.py              # Multi-algorithm RL agent (Q-Learning, SARSA, Expected SARSA)
├── appraisal.py             # Computes 4D cognitive appraisal from RL signals
├── emotion_model.py         # Maps appraisal → emotion (Rule-based + SVM classifier)
├── behavior_modifier.py     # Maps emotion → hyperparameter changes (ε, α)
├── simulation.py            # Runs the full loop for N episodes, logs everything
├── visualization.py         # Generates 7 types of publication-quality plots
├── main.py                  # Entry point — runs 3 experiments
│
├── compare_results.py       # Compares Q-Learning vs SARSA vs N-Step SARSA
├── evaluate_innovation.py   # 4-config ablation study (Baseline/Reactive/Proactive/Ablated)
├── performance_analysis.py  # Quantitative & ablation analysis for paper
├── generate_report.py       # Generates SVNIT_RL_Project_Report.docx
│
├── requirements.txt         # Python dependencies (numpy, matplotlib, scikit-learn, pandas)
├── README.md                # Project README
├── SVNIT_RL_Project_Report.docx  # Generated Word report
│
├── plots/                   # 25 generated PNG plot files
│   ├── emotion_distribution_*.png
│   ├── appraisals_over_time_*.png
│   ├── td_vs_emotion_*.png
│   ├── policy_behavior_*.png
│   ├── reward_comparison_*.png
│   ├── learning_curves_*.png
│   ├── experiment1_power_vs_emotion.png
│   ├── compare_reward.png
│   ├── compare_emotions.png
│   ├── compare_traps.png
│   ├── eval_reward_convergence.png
│   ├── eval_traps_safety.png
│   └── eval_emotion_heatmap.png
│
└── result/                  # Performance analysis outputs
    ├── quant_cumulative_reward.png
    ├── quant_traps_hit.png
    ├── quant_learning_stability.png
    └── ablation_steps_to_goal.csv
```

---

## 5. File-by-File Deep Dive

### 5.1 `environment.py` — The World the Agent Lives In

**Location**: [environment.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/environment.py)  
**Lines**: 311  
**Purpose**: Defines 3 grid-world environments that the agent navigates. Each environment is a Markov Decision Process (MDP).

#### Base Class: `BaseEnvironment` (Lines 19–89)

All 3 environments inherit from this abstract class. It provides:

- **Grid dimensions**: `rows × cols`, each cell is a "state" numbered 0 to `n_states - 1`
- **4 actions**: UP (0), DOWN (1), LEFT (2), RIGHT (3) — stored in `ACTIONS` and `ACTION_DELTAS` dictionaries
- **State encoding**: Position `(row, col)` ↔ state integer via `_pos_to_state()` and `_state_to_pos()`. The formula is: `state = row * cols + col`
- **Movement**: `_move(state, action)` returns the next state after a deterministic move. If the move goes off-grid, the agent stays in place ("wall bounce")
- **Transition tracking**: A 3D array `transition_counts[s, a, s']` counts how many times action `a` in state `s` led to state `s'`. This is used by the appraisal module to compute how "surprising" a transition is
- **Transition probability estimation**: `get_transition_probs(s, a)` and `get_transition_prob(s, a, s')` compute P(s'|s,a) from the recorded counts
- **Episode limit**: `max_steps = 200` — if the agent doesn't reach the goal in 200 steps, the episode ends as a timeout

#### Environment 1: `GoalReachingEnv` (Lines 96–134)

The simplest environment. A **5×5 grid** with:

- **Start**: top-left corner `(0,0)` → state 0
- **Goal**: bottom-right corner `(4,4)` → state 24
- **Rewards**: `-0.1` per step (encourages efficiency), `+10.0` at goal
- **Transitions**: Fully deterministic — no randomness
- **Purpose**: Baseline test case. The agent should learn the shortest path. Emotions here are mostly "boredom" (nothing surprising happens) with "joy" when reaching the goal

#### Environment 2: `UnexpectedFailureEnv` (Lines 141–198)

The most interesting environment. A **5×5 grid** with **stochastic traps**:

- **Start**: `(0,0)`, **Goal**: `(4,4)`
- **4 trap tiles** placed randomly (avoiding start and goal), seeded with `seed=42` for reproducibility
- **Trap mechanics**: When the agent steps onto a trap tile, there is a **70% chance** (`TRAP_PROBABILITY = 0.7`) the trap activates. If it activates:
  - Agent is **teleported back to start** `(0,0)`
  - Agent receives a **-5.0 penalty**
  - This creates high-suddenness events (unexpected teleportation)
- **Reward**: `-0.1` per step, `+10.0` at goal
- **Purpose**: Tests how emotions handle unexpected negative events. Fear should make the agent avoid trap tiles. This is the primary environment used in all comparison studies

#### Environment 3: `ControllableObstacleEnv` (Lines 205–287)

A **6×6 grid** with walls, penalty zones, and bonus zones:

- **Start**: `(0,0)`, **Goal**: `(5,5)`
- **Walls** (impassable): states at positions `(1,2)`, `(2,2)`, `(3,2)`, `(3,3)`. The `_move()` method is overridden to block movement into wall cells
- **Penalty zones**: `(1,4)` and `(2,4)` each give `-2.0` reward — a risky shortcut
- **Bonus zone**: `(1,5)` gives `+3.0` reward — the reward for taking the risky path
- **Two paths**: The agent can go the safe (long) way around the walls, or take the risky (short) path through penalty/bonus zones
- **Purpose**: Tests the "power" appraisal dimension. The agent has meaningful choices (control), leading to higher power appraisals. This differentiates anger (high power + bad outcome) from fear (low power + bad outcome)

#### Factory function: `create_all_environments()` (Line 294–296)

Simply returns a list of all 3 environment instances: `[GoalReachingEnv(), UnexpectedFailureEnv(), ControllableObstacleEnv()]`

#### Smoke test (Lines 299–310)

If you run `python environment.py` directly, it creates all 3 environments and runs 50 random steps in each, printing the total reward and step count. This is just a sanity check.

---

### 5.2 `rl_agent.py` — The Brain of the Agent

**Location**: [rl_agent.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/rl_agent.py)  
**Lines**: 462  
**Purpose**: Implements a tabular RL agent that supports 3 algorithms, n-step bootstrapping, and boredom-driven exploration.

#### Class: `RLAgent` (Lines 37–412)

This is the core learning component. It has these key capabilities:

**Constructor `__init__()` (Lines 70–143)**:
- Creates a **Q-table**: a 2D numpy array of shape `(n_states, n_actions)`, initialized to all zeros. `Q[s, a]` stores the estimated value of taking action `a` in state `s`
- Creates a **transition count table**: a 3D array `transition_counts[s, a, s']` tracking how often each transition occurs
- Stores **hyperparameters**: `alpha` (learning rate, default 0.1), `gamma` (discount factor, default 0.99), `epsilon` (exploration rate, default 1.0)
- Saves `base_alpha` and `base_epsilon` — the "original" values before any emotion-based modification. The behavior modifier multiplies these base values, not the current ones
- Selects **algorithm**: one of `"q_learning"`, `"sarsa"`, or `"expected_sarsa"`
- Creates an **n-step buffer**: a deque with `maxlen=n_step`. This stores the last `n` transitions `(state, action, reward)` for computing the n-step return
- Initializes **boredom parameters**: `boredom_threshold=15`, `boredom_suddenness_low=0.05`, `boredom_suddenness_high=0.5`, `boredom_epsilon_multiplier=1.5`

**Action Selection: `choose_action(state)` (Lines 147–151)**:
- **ε-greedy policy**: With probability `epsilon`, pick a random action (exploration). Otherwise, pick the action with the highest Q-value in that state (exploitation)
- This is the standard exploration-exploitation tradeoff

**Bootstrap Value: `_bootstrap_value(next_state, next_action)` (Lines 155–181)**:
- Computes the "target" value for the TD update, which differs by algorithm:
  - **Q-Learning** (off-policy): `max_a' Q(s', a')` — assumes the agent will act optimally next step. This is aggressive/optimistic
  - **SARSA** (on-policy): `Q(s', a'_actual)` — uses the action the agent will actually take. This is cautious/realistic because it accounts for the possibility that the agent might explore into a bad state
  - **Expected SARSA**: `E_π[Q(s', ·)]` = `(ε/|A|) · Σ_a Q(s',a) + (1-ε) · max_a Q(s',a)` — the expected value under the ε-greedy policy. This is a middle ground between Q-Learning and SARSA

**N-Step Episode Management (Lines 185–285)**:

- `begin_episode()` (Line 185): Clears the n-step buffer and resets boredom state. Called at the start of each episode
- `store_transition(state, action, reward)` (Line 191): Pushes a transition into the n-step buffer. Called BEFORE computing the update
- `compute_nstep_update(next_state, next_action)` (Lines 198–252): This is the heart of the n-step system:
  1. If the buffer doesn't have `n` entries yet, returns `(None, None)` — not enough data
  2. Computes the **n-step return**: `G = R_t + γ·R_{t+1} + … + γ^{n-1}·R_{t+n-1} + γ^n · bootstrap_value(s_{t+n})`
  3. The TD error is: `δ = G - Q(s_0, a_0)` where `(s_0, a_0)` is the **oldest** entry in the buffer
  4. Updates the Q-table: `Q(s_0, a_0) += α · δ`
  5. Removes the oldest entry from the buffer (sliding window)
  6. Returns `(td_error, G)` — the `G` value is exposed to the appraisal module for anticipatory emotion computation
- `flush_buffer(terminal_state)` (Lines 254–285): At episode end, drains remaining buffer entries with progressively shorter horizons. No bootstrap value is added (because the episode is over), so `G` is just the sum of remaining discounted rewards

**Legacy 1-Step Update (Lines 289–312)**:

- `get_td_error(state, action, reward, next_state)`: Computes the standard 1-step TD error: `δ = reward + γ · max_a' Q(s', a') - Q(s, a)`. Used as a fallback when the n-step buffer isn't full yet
- `update(state, action, reward, next_state)`: Performs a full 1-step Q-learning update. Provided for backward compatibility

**Boredom-Driven Exploration: `update_boredom(suddenness)` (Lines 316–352)**:

This is one of the three innovations:
- Every step, the agent checks if the current `suddenness` value is below `0.05` (very predictable/boring)
- If it stays below for **15 consecutive steps**, the agent enters a "bored" state
- When bored, `epsilon` is multiplied by `1.5x` to force exploration of new areas
- If a high-suddenness event occurs (suddenness > 0.5, something surprising happened), boredom is reset and epsilon returns to normal
- **Why this matters**: Without boredom, the agent can get stuck in a "safe loop" — it knows a safe path and just repeats it forever, never finding the optimal path. Boredom kicks it out of these loops

**Accessor Methods (Lines 354–376)**:
- `get_nstep_return()`: Returns the most recently computed n-step return `G`. Used by the appraisal module
- `get_q_values(state)`: Returns Q-values for all actions in a state (as a copy)
- `get_transition_prob(s, a, s')`: Returns estimated P(s'|s,a) from transition counts
- `get_state_value(state)`: Returns `V(s) = max_a Q(s, a)` — the value of a state

**Utilities (Lines 378–412)**:
- `reset_hyperparams()`: Resets epsilon and alpha to their base values (called before emotion modulation)
- `decay_epsilon(decay_rate=0.995, min_epsilon=0.01)`: Multiplies `base_epsilon` by the decay rate after each episode. This gradually shifts the agent from exploration to exploitation. The minimum is 0.01 (always keep 1% exploration)
- `copy()`: Deep copy of the agent for comparison experiments
- `QLearningAgent = RLAgent` (Line 417): Backward compatibility alias so old code using `QLearningAgent` still works

---

### 5.3 `appraisal.py` — The Agent's "Perception of Events"

**Location**: [appraisal.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/appraisal.py)  
**Lines**: 245  
**Purpose**: Computes a 4-dimensional "appraisal vector" from RL signals. This is the bridge between raw RL numbers and human-like emotional assessment.

#### Class: `AppraisalVector` (Lines 26–54)

A dataclass that holds the 4 appraisal dimensions:
- `suddenness`: float in [0, 1]
- `goal_relevance`: float in [0, 1]
- `conduciveness`: float in [0, 1]
- `power`: float in [0, 1]

Has helper methods:
- `to_array()` → numpy array of shape (4,) — needed for the SVM classifier
- `to_dict()` → dictionary — for logging
- `__repr__()` → pretty string like `Appraisal(S=0.800, G=0.500, C=0.200, P=0.700)`

#### Class: `AppraisalModule` (Lines 57–217)

The core appraisal computation engine.

**Constructor (Lines 69–72)**:
- `max_td_error`: Maximum expected |TD error| for normalization (default 10.0)
- `smoothing`: Laplace smoothing factor (default 1.0) — prevents division by zero in early episodes

**Main method: `compute()` (Lines 74–109)**:
Takes the agent, the full transition tuple `(state, action, reward, next_state)`, the TD error, and optionally the n-step return. Returns an `AppraisalVector`.

**Dimension 1 — Suddenness: `_compute_suddenness()` (Lines 113–149)**:

Formula: `Suddenness = 1 - P(s'|s,a)`

- Uses the agent's transition counts to estimate how likely the observed transition was
- **Laplace smoothing**: `P(s'|s,a) = (counts[s'] + λ) / (total_counts + λ · n_states)` to avoid 0/0 in early episodes
- **Rare transitions → high suddenness** (e.g., a trap teleporting the agent back is very unexpected early in training)
- **N-step upgrade**: When an n-step return `G` is available, it also computes an "anticipatory suddenness": `|G - V(s)| / (|V(s)| + 1)`. If the n-step outlook deviates strongly from the current state value, that's also surprising. The final suddenness is the **max** of the transition-based and anticipatory values
- **Why this matters**: This lets the agent feel surprised not just by immediate events, but also by discovering that the future looks very different from expected

**Dimension 2 — Goal Relevance: `_compute_goal_relevance()` (Lines 151–160)**:

Formula: `GoalRelevance = min(1, |TD error|)`

- Simply the absolute value of the TD error, capped at 1.0
- **Large TD errors → high goal relevance** (the event significantly changed the agent's value estimates)
- If the agent's prediction was already accurate (small TD error), the event doesn't matter much
- This is matched exactly to the reference paper's formula

**Dimension 3 — Conduciveness: `_compute_conduciveness()` (Lines 162–196)**:

Formula: `Conduciveness = clamp(signal, -1, 1) * 0.5 + 0.5`

- Maps a signal to the range [0, 1] where:
  - 0.0 = maximally bad (obstructive)
  - 0.5 = neutral
  - 1.0 = maximally good (conducive)
- **Without n-step**: the signal is just the raw TD error (`δ`)
  - Positive TD error → better than expected → conducive (> 0.5)
  - Negative TD error → worse than expected → obstructive (< 0.5)
- **With n-step**: the signal is still the TD error, but now `δ = G - Q(s,a)` where `G` is the n-step return. This makes conduciveness **anticipatory** — the agent now feels good or bad based on the cumulative expected return over the next n steps, not just the immediate reward
- **Why this matters**: This is the key innovation. With 1-step, the agent only feels fear AFTER stepping on a trap. With n-step, it feels anticipatory fear BEFORE reaching the trap, because the n-step return already includes the trap's penalty

**Dimension 4 — Power: `_compute_power()` (Lines 198–217)**:

Formula (from reference repo):
```
if |q_min| < q_max and q_max ≠ 0:
    Power = |(q_max - q_mean) / q_max|
elif q_min ≠ 0:
    Power = |(q_min - q_mean) / q_min|
else:
    Power = 0
```

- Measures how much "control" the agent has in the current state
- **High power** = the agent has good options relative to the average (there's a clearly good action)
- **Low power** = all actions are roughly equally bad (the agent has no good choices)
- **Why this matters**: Power determines whether a negative event produces fear (low power = helpless) or anger (high power = controllable threat). This is a core principle of appraisal theory

---

### 5.4 `emotion_model.py` — From Perception to Feeling

**Location**: [emotion_model.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/emotion_model.py)  
**Lines**: 305  
**Purpose**: Takes the 4D appraisal vector `[S, G, C, P]` and predicts one of 11 emotions.

#### The 11 Emotions

```
joy, happiness, pride, boredom, fear, sadness, shame, irritation, rage, anxiety, despair
```

#### Threshold Levels

```python
LOW  = 0.33
HIGH = 0.66
```

These divide each appraisal dimension into 3 zones: Low (< 0.33), Medium (0.33–0.66), High (> 0.66).

#### Class: `RuleBasedEmotionPredictor` (Lines 39–104)

A **deterministic** rule-based system. Takes `[S, G, C, P]` and applies if-else rules:

| Condition | Emotion |
|---|---|
| Conduciveness > HIGH, Goal Relevance > HIGH, Power > HIGH | **Pride** |
| Conduciveness > HIGH, Goal Relevance > HIGH | **Joy** |
| Conduciveness > HIGH, Goal Relevance > LOW | **Happiness** |
| Conduciveness < LOW, Suddenness > HIGH, Goal Rel > HIGH, Power < LOW | **Fear** |
| Conduciveness < LOW, Goal Rel > HIGH, Power > HIGH, Suddenness > HIGH | **Rage** |
| Conduciveness < LOW, Goal Rel > HIGH, Power > HIGH | **Irritation** (anger) |
| Conduciveness < LOW, Goal Rel > HIGH, Power < LOW, Suddenness > LOW | **Anxiety** |
| Conduciveness < LOW, Goal Rel > HIGH, Power < LOW | **Despair** |
| Conduciveness < LOW, Goal Rel > HIGH, Power < HIGH | **Sadness** |
| Conduciveness < LOW, Goal Rel > LOW, Power < LOW | **Shame** |
| Goal Relevance < LOW (nothing important happening) | **Boredom** |
| Default fallback | **Irritation** or **Boredom** |

The rules cascade: high conduciveness is checked first (good outcomes), then low conduciveness (bad outcomes), then low goal relevance (nothing interesting).

#### Function: `_generate_synthetic_data()` (Lines 111–167)

Generates **synthetic training data** for the SVM classifier. For each of the 11 emotions, it generates 200 samples (2,200 total) from a predefined Gaussian profile:

Each emotion has a profile defining expected values for `[S, G, C, P]`:
- `very_low`: halfnorm centered at 0 with scale 0.05
- `low`: halfnorm centered at 0 with scale 0.1
- `medium`: normal centered at 0.5 with scale 0.05
- `high`: 1 minus halfnorm with scale 0.1
- `very_high`: 1 minus halfnorm with scale 0.05
- `obstruct`: same as very_low (close to 0)
- `open`: uniform random [0, 1]

Example profiles:
- `boredom`: `['very_low', 'low', 'open', 'medium']` → low suddenness, low relevance
- `fear`: `['high', 'high', 'obstruct', 'very_low']` → high surprise, high relevance, bad outcome, no control
- `rage`: `['high', 'high', 'obstruct', 'high']` → same as fear but WITH control

#### Class: `SVMEmotionClassifier` (Lines 174–236)

An **SVM-based classifier** trained on the synthetic data:
- Uses `sklearn.svm.SVC` with RBF kernel, `C=10.0`, `gamma="scale"`, `probability=True`
- Data is preprocessed with `StandardScaler` (zero mean, unit variance)
- Train/test split: 80/20 with stratification
- After training, provides `predict()` for single vectors and `predict_proba()` for probability distributions over all 11 emotions

#### Class: `EmotionPredictor` (Lines 243–282)

**Unified interface** that wraps both predictors:
- `mode="rule"`: Use rule-based predictor only
- `mode="svm"`: Use SVM classifier (trains automatically on initialization)
- `mode="ensemble"`: Try SVM first, fall back to rule-based
- `predict(appraisal_vector)`: Returns the emotion string
- `predict_with_confidence(appraisal_vector)`: Returns `(emotion, confidence)` where confidence is the SVM's probability for that emotion

> [!NOTE]
> The SVM is trained on synthetic data **every time** the EmotionPredictor is instantiated with `mode="svm"`. This means a training log is printed at the start of every simulation run. There is no saved model file.

---

### 5.5 `behavior_modifier.py` — Emotions Change Behavior

**Location**: [behavior_modifier.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/behavior_modifier.py)  
**Lines**: 192  
**Purpose**: The final step in the pipeline — takes the predicted emotion and modifies the agent's hyperparameters.

#### Class: `BehaviorModification` (Lines 18–26)

A dataclass recording what was modified: the emotion, epsilon before/after, alpha before/after, and a description string.

#### Emotion Effects Table: `EMOTION_EFFECTS` (Lines 31–81)

Each emotion maps to `(epsilon_multiplier, alpha_multiplier, description)`:

| Emotion | ε Multiplier | α Multiplier | Behavioral Effect |
|---|---|---|---|
| **Fear** | 0.50 | 1.0 | Cut exploration in HALF — play safe, stick to known paths |
| **Anger** | 1.30 | 1.0 | Increase exploration 30% — aggressive risk-taking |
| **Rage** | 1.40 | 1.0 | Increase exploration 40% — reckless risk-taking |
| **Boredom** | 1.80 | 1.0 | Increase exploration 80% — strongly seek novelty |
| **Joy** | 0.80 | 1.0 | Reduce exploration 20% — stabilize the good policy |
| **Happiness** | 0.85 | 1.0 | Slight stabilization |
| **Pride** | 0.75 | 1.0 | Reduce exploration 25% — confident, exploit strong policy |
| **Despair** | 1.00 | 0.60 | Reduce learning rate 40% — "give up", low motivation |
| **Sadness** | 1.00 | 0.80 | Mild learning rate reduction |
| **Anxiety** | 0.70 | 0.90 | Reduce exploration 30% + slight learning slowdown |
| **Shame** | 0.85 | 0.85 | Reduce both exploration and learning — "withdraw" |
| **Irritation** | 1.15 | 1.0 | Slight exploration increase — restlessness |

**Key insight**: The multipliers are applied to the **base** epsilon/alpha (before any emotion modification), not the current values. This prevents runaway accumulation.

#### Class: `BehaviorModifier` (Lines 84–177)

**`modify(agent, emotion)` method (Lines 112–154)**:
1. Record current epsilon and alpha
2. Look up the emotion in `EMOTION_EFFECTS`
3. Compute new values: `new_epsilon = base_epsilon × epsilon_multiplier`
4. Clamp to valid ranges: epsilon in `[0.01, 1.0]`, alpha minimum `0.005`
5. Set the agent's epsilon and alpha to the new values
6. Record the modification in history

**`get_summary_stats()` method (Lines 156–177)**: Returns statistics: total modifications, emotion counts, average epsilon change, average alpha change.

---

### 5.6 `simulation.py` — The Engine That Runs Everything

**Location**: [simulation.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/simulation.py)  
**Lines**: 389  
**Purpose**: Orchestrates the full training loop across multiple episodes. Logs every single step for analysis.

#### Class: `EpisodeLog` (Lines 34–46)

Dataclass storing per-episode summary: episode number, total reward, steps taken, average TD error, final epsilon/alpha, emotion counts, dominant emotion, whether goal was reached, traps hit.

#### Class: `SimulationResult` (Lines 49–71)

Container for all simulation output:
- `env_name`: name of the environment
- `n_episodes`: how many episodes were run
- `use_emotions`: whether the emotion system was active
- `step_data`: a **pandas DataFrame** with one row per step — contains state, action, reward, next_state, td_error, all 4 appraisal values, emotion, epsilon, alpha, boredom_active
- `episode_data`: a pandas DataFrame with one row per episode — contains totals and summaries
- `summary()`: returns a formatted string with average reward, goal rate, and average steps

#### Function: `run_simulation()` (Lines 74–315)

This is the **most important function in the project**. It runs the full emotion-aware RL loop for `n_episodes` episodes.

**Parameters**:
- `env`: the grid-world environment
- `agent`: the RL agent
- `n_episodes`: number of training episodes (default 500)
- `use_emotions`: if True, the appraisal → emotion → behavior loop is active
- `use_behavior_mod`: if True AND `use_emotions` is True, the BehaviorModifier changes agent parameters. If False, emotions are computed and logged but don't affect behavior (used for ablation studies)
- `emotion_mode`: `"svm"`, `"rule"`, or `"ensemble"`
- `verbose` and `print_every`: control console output

**The Training Loop (Lines 146–295)**:

For each episode:
1. Reset the environment → get initial state
2. Call `agent.begin_episode()` → reset n-step buffer and boredom
3. For SARSA: choose the first action before the loop
4. For each step (up to `max_steps`):
   - **For non-SARSA**: choose a new action each step
   - **Environment step**: `next_state, reward, done, info = env.step(action)`
   - **Track traps**: if `info["event"] == "trap_activated"`, increment trap counter
   - **Choose next_action**: needed for SARSA and for logging
   - **Store transition** in n-step buffer: `agent.store_transition(state, action, reward)`
   - **Compute n-step update**: `td_error, nstep_return = agent.compute_nstep_update(next_state, next_action)`. If buffer isn't full yet, fall back to 1-step TD error
   - **Compute appraisal**: `appraisal_vec = appraisal_module.compute(agent, state, action, reward, next_state, td_error, nstep_return=nstep_return)`
   - **Update boredom**: `agent.update_boredom(appraisal_vec.suddenness)`
   - **Predict emotion**: `emotion = emotion_predictor.predict(appraisal_vec.to_array())`
   - **Modify behavior**: `behavior_mod.modify(agent, emotion)` — changes epsilon/alpha
   - **Log everything**: append a dictionary with all values to `step_records`
   - **Advance**: `state = next_state`, for SARSA: `action = next_action`
5. End of episode:
   - Flush remaining n-step buffer entries
   - Decay epsilon: `agent.decay_epsilon()`
   - Count emotions, find dominant emotion
   - Log episode summary

#### Function: `run_comparison()` (Lines 318–370)

A convenience function that runs the **same environment** twice — once with emotions and once without — for fair comparison. Creates fresh environments and agents for each run to avoid state leakage.

---

### 5.7 `visualization.py` — Making Pretty Plots

**Location**: [visualization.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/visualization.py)  
**Lines**: 392  
**Purpose**: Generates 7 types of publication-quality plots using matplotlib.

**Configuration (Lines 22–51)**:
- All plots saved to `plots/` directory
- Uses Agg backend (non-interactive, for saving files)
- Custom color palette for emotions (gold for joy, dark teal for fear, etc.)
- 120 DPI, grid enabled, clean style (no top/right spines)

**Plot Functions**:

| Function | Plot Type | What It Shows |
|---|---|---|
| `plot_emotion_distribution()` | Stacked bar chart | Emotion frequencies in bins of 25 episodes. Shows how emotions shift during training (early: fear/boredom → late: joy/pride) |
| `plot_appraisal_over_time()` | 4-panel line plot | Each appraisal dimension (S, G, C, P) over training steps. Raw values in translucent + smoothed curve (window=50) |
| `plot_td_vs_emotion()` | Scatter plot | TD error on Y-axis, step index on X-axis, colored by emotion. Shows which emotions occur at which TD error magnitudes |
| `plot_policy_behavior()` | Dual-axis line plot | Epsilon (red) and Alpha (blue) over episodes, with background color bands showing dominant emotion. Shows how emotions modulate exploration over time |
| `plot_reward_comparison()` | Overlaid line plot | Smoothed reward curves for emotion-aware vs baseline agent. With shaded ±0.3σ bands |
| `plot_experiment1_power_vs_emotion()` | Two-panel bar chart | Left: appraisal dimensions for varying power levels. Right: resulting emotions. Demonstrates "same event, different emotion" |
| `plot_learning_curves()` | 3-panel line plot | Total reward, steps per episode, and avg TD error — all smoothed, emotion vs baseline |

**`generate_all_plots()`** (Lines 373–387): Master function that calls all plot functions for a given result pair.

---

### 5.8 `main.py` — The Entry Point

**Location**: [main.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/main.py)  
**Lines**: 262  
**Purpose**: Run `python main.py` to execute all 3 experiments.

**Windows Fix (Lines 23–25)**: Forces UTF-8 encoding on Windows console to prevent Unicode errors.

#### Experiment 1: `run_experiment1()` (Lines 61–109) — Same Event → Different Emotions

**What it does**: Creates an `EmotionPredictor(mode="svm")` and feeds it the SAME appraisal vector with only the **Power** dimension varying from 0.05 to 0.95.

Fixed values: `S=0.85` (unexpected), `G=0.85` (important), `C=0.15` (bad outcome)

Varying: `P = [0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95]`

**Expected results**:
- Low power (0.05–0.15) → **Fear** (the agent is helpless)
- Medium power (0.30–0.50) → **Anxiety** or **Sadness**
- High power (0.70–0.95) → **Rage** (the agent has control over a threat)

**Point**: This demonstrates a key principle of appraisal theory — the same event can produce completely different emotions depending on the agent's perceived control.

#### Experiment 2: `run_experiment2()` (Lines 116–158) — Emotion-Aware vs Baseline

Runs `run_comparison()` on all 3 environments with 500 episodes each. Compares average reward, goal rate, and total traps hit between emotion-aware and baseline agents. Generates comparison plots.

#### Experiment 3: `run_experiment3()` (Lines 165–208) — Learning Curve Analysis

Uses results from Experiment 2. For each environment:
- Splits episodes into first half (early) and second half (late)
- Compares reward improvement between emotion-aware and baseline
- Analyzes how the emotion distribution shifts during training (e.g., more boredom early → more joy late)
- Generates learning curve plots

#### `main()` function (Lines 215–261):
Runs all 3 experiments in sequence, prints a final summary with total runtime, all generated plots, and 5 key findings.

---

### 5.9 `compare_results.py` — Algorithm Comparison

**Location**: [compare_results.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/compare_results.py)  
**Lines**: 402  
**Purpose**: Compares 3 RL algorithms on the UnexpectedFailureEnv to show how different algorithms produce different "emotional personalities."

Run: `python compare_results.py [--episodes 500] [--n_step 4] [--quiet]`

**3 Configurations**:
1. **Q-Learning (1-step)**: Aggressive, off-policy. Overestimates action values → more risk-taking → more Rage/Anger, more traps hit
2. **SARSA (1-step)**: Cautious, on-policy. Accounts for its own exploration mistakes → more Fear/Anxiety, fewer traps
3. **N-Step SARSA (n=4)**: Anticipatory, on-policy with lookahead. Sees traps ahead → earlier fear response → fastest convergence

**3 Comparison Plots**:
- `compare_reward.png`: Reward convergence speed
- `compare_emotions.png`: Grouped bar chart of emotion frequencies per algorithm
- `compare_traps.png`: Total traps hit (bar) + cumulative traps over episodes (line)

---

### 5.10 `evaluate_innovation.py` — Ablation Study

**Location**: [evaluate_innovation.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/evaluate_innovation.py)  
**Lines**: 528  
**Purpose**: The formal ablation study for the paper. Runs 4 configurations that systematically isolate each component's contribution.

Run: `python evaluate_innovation.py [--episodes 500] [--n_step 4] [--quiet]`

**4 Configurations (Ablation Chain)**:

| Config | Emotions | N-Step | Behavior Mod | What It Isolates |
|---|---|---|---|---|
| **A) Baseline** | OFF | 1 | OFF | Pure RL performance (control group) |
| **B) Reactive** | ON | 1 | ON | Effect of adding emotions (vs A) |
| **C) Proactive** | ON | n=4 | ON | Effect of n-step foresight (vs B) |
| **D) Ablated** | ON (logged only) | n=4 | OFF | Effect of behavior modification (vs C) |

**Analysis**:
- B - A = contribution of emotion system
- C - B = contribution of n-step anticipatory foresight
- C - D = contribution of behavior modification (emotions actually changing policy)

**3 Evaluation Plots**:
- `eval_reward_convergence.png`: Convergence speed for all 4 configs
- `eval_traps_safety.png`: Safety comparison (total + cumulative traps)
- `eval_emotion_heatmap.png`: Emotion frequency × configuration matrix heatmap

---

### 5.11 `performance_analysis.py` — Quantitative Analysis

**Location**: [performance_analysis.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/performance_analysis.py)  
**Lines**: 262  
**Purpose**: Generates quantitative data for the "Results" and "Ablation Study" sections of the paper.

Run: `python performance_analysis.py`

**3 Analysis Sections**:

1. **Quantitative Comparison** (Lines 79–155):
   - Runs 3 configs: Baseline (no emotions, no boredom), Reactive (1-step emotions, no boredom), Innovative (n=4 step, with boredom)
   - Note: Boredom is disabled in Baseline/Reactive by setting `boredom_threshold` to an impossibly high value (10⁹)
   - Generates 3 plots: cumulative reward, traps hit, and learning stability (TD-error variance over episodes)
   - Outputs saved to `result/` directory

2. **Ablation Study** (Lines 160–209):
   - Runs 3 configs: Full innovative, no boredom, no n-step
   - Measures average steps-to-goal (only counting episodes where goal was reached) and total traps
   - Saves results to `result/ablation_steps_to_goal.csv`

3. **Algorithm Behavioral Analysis** (Lines 214–250):
   - Runs Q-Learning vs SARSA (both n=4 step with boredom)
   - Compares anxiety and fear frequencies
   - Expected: SARSA has higher anxiety+fear because it's on-policy and "knows" its own exploration mistakes

---

### 5.12 `generate_report.py` — DOCX Report Generator

**Location**: [generate_report.py](file:///c:/Users/sriva/OneDrive/Desktop/EmotionRL%202/EmotionRL/generate_report.py)  
**Lines**: 140  
**Purpose**: Generates the `SVNIT_RL_Project_Report.docx` Word document using `python-docx`.

**Sections generated**:
1. **Title Page**: "Proactive Affective Intelligence: Enhancing CPM-RL with N-Step Temporal Foresight and Boredom-Driven Exploration"
2. **Abstract**: Summary with headline result (58% reduction in trap activations)
3. **Methodology**: Mathematical formulas for 1-step vs n-step returns
4. **Innovation Pillars**: N-step foresight, SARSA vs Q-Learning profiles, Boredom loop
5. **Results & Ablation Study**: Table with trap hit counts
6. **Syllabus Alignment**: How the project maps to AI332 course outcomes

> [!IMPORTANT]
> This script requires the `python-docx` library, which is **not** in `requirements.txt`. Install it with `pip install python-docx` before running.

---

## 6. The Three Experiments in main.py

### Experiment 1: Same Event → Different Emotions

**Research Question**: Can the same environmental event produce different emotions?

**Setup**: Feed the emotion predictor an appraisal vector representing a "bad surprise" (S=0.85, G=0.85, C=0.15) while varying only Power (0.05 → 0.95).

**Result**: Yes — low power → Fear, medium power → Anxiety/Sadness, high power → Rage. This validates appraisal theory.

### Experiment 2: Emotion-Aware vs Baseline

**Research Question**: Do emotions actually help the agent perform better?

**Setup**: Run the same environment with and without the emotion system. Compare reward, goal rate, and trap avoidance.

**Result**: Emotion-aware agents adapt their exploration dynamically. Fear reduces exploration near traps → fewer trap hits. Boredom increases exploration when stuck → discovering better paths.

### Experiment 3: Learning Curve Analysis

**Research Question**: How do emotions change over the course of training?

**Setup**: Split training into early/late halves. Compare emotion distribution and performance improvement.

**Result**: Early training has more fear/boredom (unknown environment). Late training has more joy/pride (agent has learned). Emotion-aware agents show faster convergence (steeper improvement curve).

---

## 7. Key Mathematical Formulas

### Q-Learning Update (1-step)
```
Q(s, a) ← Q(s, a) + α · [r + γ · max_a' Q(s', a') - Q(s, a)]
                              ↑ TD error (δ)
```

### N-Step Return
```
G = R_t + γ·R_{t+1} + γ²·R_{t+2} + ... + γ^{n-1}·R_{t+n-1} + γ^n · Q_bootstrap(s_{t+n})
```

### N-Step TD Error
```
δ = G - Q(s_0, a_0)
```

### SARSA Bootstrap
```
Q_bootstrap = Q(s', a'_actual)    ← on-policy, uses the action the agent will actually take
```

### Expected SARSA Bootstrap
```
Q_bootstrap = (ε/|A|) · Σ_a Q(s',a) + (1-ε) · max_a Q(s',a)    ← expected value under ε-greedy
```

### Appraisal Formulas

| Dimension | Formula | Range |
|---|---|---|
| Suddenness | `1 - P(s'\|s,a)` with Laplace smoothing | [0, 1] |
| Goal Relevance | `min(1, \|TD error\|)` | [0, 1] |
| Conduciveness | `clamp(δ, -1, 1) · 0.5 + 0.5` | [0, 1] |
| Power | `\|(Q_max - Q_mean) / Q_max\|` or `\|(Q_min - Q_mean) / Q_min\|` | [0, 1] |

### Epsilon Decay
```
base_epsilon ← max(0.01, base_epsilon × 0.995)    ← applied at end of each episode
```

### Behavior Modification
```
new_epsilon = base_epsilon × emotion_epsilon_multiplier
new_alpha   = base_alpha   × emotion_alpha_multiplier
```

---

## 8. The Three Innovations (What Makes This Project Special)

### Innovation 1: N-Step Temporal Affective Foresight

**Problem**: In standard 1-step RL, the agent only feels emotions about what JUST happened. If a trap is 3 steps away, the agent has no emotional response until it actually steps on it.

**Solution**: Use n-step bootstrapping (n=4). The n-step return `G` is a sum of rewards over the next 4 steps plus a bootstrap value. When `G` is fed to the appraisal module:
- **Conduciveness** becomes anticipatory: the agent feels bad (low conduciveness) 4 steps BEFORE reaching a trap
- **Suddenness** becomes anticipatory: if the n-step outlook deviates from the state value, the agent is "surprised" about the future
- **Result**: The agent experiences "anticipatory fear" or "anticipatory anxiety" and adjusts its behavior BEFORE encountering the danger

### Innovation 2: Multi-Algorithm Emotional Profiles

**Insight**: Q-Learning and SARSA produce different emotional "personalities":
- **Q-Learning** (off-policy): Optimistically assumes it will act perfectly next step. This makes it blind to its own exploration errors → produces more Rage/Irritation (aggressive emotions) and hits more traps
- **SARSA** (on-policy): Realistically accounts for the probability of exploring into a bad state → produces more Fear/Anxiety (cautious emotions) and hits fewer traps

The emotional profile is an emergent property of the algorithm choice, not something explicitly programmed.

### Innovation 3: Boredom-Driven Dynamic Exploration

**Problem**: An agent can get stuck in a "safe loop" — it finds a safe path and repeats it forever, never discovering the optimal path.

**Solution**: Monitor the Suddenness appraisal. If it stays below 0.05 for 15 consecutive steps, the environment has become fully predictable. The agent enters a "bored" state:
- Epsilon is boosted by 1.5x → forces exploration of new areas
- Once something surprising happens (suddenness > 0.5), boredom resets

This is inspired by curiosity-driven exploration but uses the existing appraisal signal rather than a separate prediction error network.

---

## 9. All 11 Emotions and What They Do

| Emotion | When It Occurs | Behavioral Effect |
|---|---|---|
| **Joy** | High conduciveness + high goal relevance | ε ×0.80 — stabilize the good strategy |
| **Happiness** | High conduciveness + medium relevance | ε ×0.85 — slight stabilization |
| **Pride** | High conduciveness + high relevance + high power | ε ×0.75 — confidently exploit |
| **Boredom** | Low goal relevance (nothing interesting happening) | ε ×1.80 — strongly explore for novelty |
| **Fear** | High suddenness + high relevance + low conduciveness + low power | ε ×0.50 — play it safe! |
| **Sadness** | High relevance + low conduciveness + low power, low suddenness | α ×0.80 — mild learning slowdown |
| **Shame** | Medium relevance + low power | ε ×0.85, α ×0.85 — withdraw |
| **Irritation** | Medium conditions, conflict state | ε ×1.15 — restlessness |
| **Rage** | High suddenness + high relevance + low conduciveness + HIGH power | ε ×1.40 — reckless risk-taking |
| **Anxiety** | Medium suddenness + high relevance + low conduciveness + low power | ε ×0.70, α ×0.90 — cautious + slow |
| **Despair** | High relevance + very low conduciveness + very low power | α ×0.60 — give up, stop learning |

---

## 10. How to Run Everything

### Install Dependencies
```bash
pip install numpy matplotlib scikit-learn pandas
```

### Run the Main Experiments (3 experiments)
```bash
python main.py
```
This produces ~19 plots in `plots/` and takes about 2–5 minutes.

### Run Algorithm Comparison
```bash
python compare_results.py
python compare_results.py --episodes 300 --n_step 5
```
Produces 3 comparison plots in `plots/`.

### Run Ablation Study
```bash
python evaluate_innovation.py
python evaluate_innovation.py --episodes 300 --n_step 5
```
Produces 3 evaluation plots in `plots/`.

### Run Performance Analysis
```bash
python performance_analysis.py
```
Produces 3 plots + 1 CSV in `result/`.

### Generate the Word Report
```bash
pip install python-docx
python generate_report.py
```
Produces `SVNIT_RL_Project_Report.docx` in the project root.

### Run Individual Module Smoke Tests
```bash
python environment.py      # 3 envs, 50 random steps each
python rl_agent.py          # All algos + n-step + boredom test
python appraisal.py         # Appraisal computation with mock agent
python emotion_model.py     # SVM training + sample predictions
python behavior_modifier.py # 5 emotion effects
```

---

## 11. Generated Output Files

### `plots/` Directory (25 files)

**Per-environment plots** (3 environments × 6 plot types = 18 files):
- `emotion_distribution_{env}.png` — How emotion frequencies change over training
- `appraisals_over_time_{env}.png` — All 4 appraisal dimensions over training steps
- `td_vs_emotion_{env}.png` — TD error scatter colored by emotion
- `policy_behavior_{env}.png` — Epsilon and alpha with emotion shading
- `reward_comparison_{env}.png` — Emotion-aware vs baseline reward curves
- `learning_curves_{env}.png` — 3-panel reward/steps/TD comparison

**Experiment 1 plot** (1 file):
- `experiment1_power_vs_emotion.png` — Power vs emotion mapping demo

**Algorithm comparison plots** (3 files):
- `compare_reward.png` — Convergence speed across 3 algorithms
- `compare_emotions.png` — Emotion frequency per algorithm
- `compare_traps.png` — Safety comparison (traps hit)

**Evaluation plots** (3 files):
- `eval_reward_convergence.png` — All 4 ablation configs reward curves
- `eval_traps_safety.png` — Safety across ablation configs
- `eval_emotion_heatmap.png` — Emotion frequency heatmap

### `result/` Directory (5 files)

- `quant_cumulative_reward.png` — Baseline vs Reactive vs Innovative reward
- `quant_traps_hit.png` — Total traps comparison bar chart
- `quant_learning_stability.png` — TD-error variance over episodes
- `ablation_steps_to_goal.csv` — Ablation data table
- `paper_draft_sections.tex` — LaTeX draft sections for the paper

---

## 12. Key Insights & Findings

1. **Emotions emerge naturally** from the RL learning process via appraisal dimensions — they are not hard-coded. The agent's "feelings" are a direct consequence of its learning signals
2. **The same event produces different emotions** depending on context. A negative surprise with low power → Fear; with high power → Rage. This matches human psychology
3. **Fear makes agents cautious** (ε ×0.50) — they stick to known safe paths, avoiding traps. This is the primary safety mechanism
4. **Boredom drives exploration** (ε ×1.80) — when nothing interesting happens for 15+ steps, the agent gets "bored" and explores new areas. This prevents getting stuck in local optima
5. **Despair reduces learning** (α ×0.60) — in truly hopeless situations, the agent "gives up" and stops updating its policy. This prevents destructive learning from consistently negative experiences
6. **N-step foresight creates anticipatory emotions** — the agent feels fear BEFORE reaching a trap, not just after. This produces a ~58% reduction in trap activations vs the reactive baseline
7. **SARSA produces more cautious emotional profiles** than Q-Learning — because it accounts for its own exploration mistakes when computing bootstrap values
8. **The emotion-aware agent adapts exploration dynamically** — unlike fixed epsilon decay, the agent explores more when bored and less when scared, responding to the actual environment structure

---

## 13. Dependencies

From `requirements.txt`:
```
numpy          # Array math, Q-tables, random number generation
matplotlib     # All plot generation (Agg backend for file output)
scikit-learn   # SVM classifier, StandardScaler, train_test_split
pandas         # DataFrame logging of step-level and episode-level data
```

Additional (not in requirements.txt):
```
scipy          # Used internally by _generate_synthetic_data() for halfnorm distribution
python-docx    # Only needed for generate_report.py
```

---

## 14. Reference Paper

> Moerland, T.M., Broekens, J., & Jonker, C.M. (2018). *Modeling Cognitive-Affective Processes with Appraisal and Reinforcement Learning*

Other theoretical foundations:
- **Scherer, K.R. (2001)** — Appraisal Theory (Component Process Model): the psychological framework defining how cognitive evaluation of events leads to specific emotions
- **Watkins, C.J. & Dayan, P. (1992)** — Q-learning: the foundational RL algorithm used in this project
- **Pathak et al. (2017)** — Curiosity-driven exploration: inspiration for the boredom-driven exploration mechanism (though this project uses existing appraisal signals instead of a separate prediction error network)
