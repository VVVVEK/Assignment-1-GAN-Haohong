# CDS524 Assignment 1 Report Template (1000-1500 words)

## Title
**Bomber Arena with Deep Q-Learning (DQN): Reinforcement Learning Game Design and Evaluation**

## 1. Introduction
- Briefly introduce reinforcement learning and Q-learning.
- Explain why Bomber Arena is suitable for RL (sequential decisions, risk/reward, delayed outcomes).
- State project objective: train an agent that maximizes cumulative reward by defeating enemy while surviving.

## 2. Game Design

### 2.1 Objective and Rules
- Summarize win/lose/timeout conditions.
- Explain game elements: walls, crates, bombs, coin rewards, enemy behavior.

### 2.2 State Space and Action Space
- Action set (`stay`, `up`, `down`, `left`, `right`, `place_bomb`).
- State vector structure: `7x7 local observation + scalar features`.
- Why local observation is enough for tactical decisions.

### 2.3 Reward Function Design
- Present reward table from config.
- Explain positive rewards (win, hit enemy, crate/coin) and negative rewards (self-hit, invalid, danger, timeout).
- Explain shaping (`approach_enemy`) and why it helps exploration.

## 3. Q-Learning Implementation

### 3.1 Why DQN
- Classic Q-table is not practical for high-dimensional state.
- DQN approximates Q-values with neural network.

### 3.2 Algorithm Details
- Epsilon-greedy exploration.
- Experience replay.
- Target network update.
- TD target formula and loss.

### 3.3 Hyperparameters
- Learning rate, gamma, epsilon decay.
- Batch size, replay size, min replay size.
- Training episodes and max steps.

## 4. Game Interaction and UI
- Describe Pygame interface.
- Show that UI displays:
  - current state (arena)
  - agent and enemy actions
  - last and total reward
  - reward breakdown terms
- Mention manual controls and trained AI demo mode.

## 5. Evaluation Results

### 5.1 Training Curves
Insert and analyze:
- `reward_curve.png`
- `win_rate_curve.png`
- `steps_curve.png`
- `loss_curve.png`

### 5.2 Baseline Comparison
Use `evaluation_comparison.csv`:
- trained policy vs random policy
- discuss win rate and average reward gap

### 5.3 Key Findings
- What behavior was learned (e.g., safer bomb timing, approach-attack rhythm).
- Remaining failure cases.

## 6. Challenges and Solutions
- Reward balancing challenge (too aggressive / too passive behavior).
- Sparse rewards in early training.
- Stability issues solved with replay + target network.
- UI clarity challenge solved by reward breakdown panel.

## 7. Conclusion and Future Work
- Summarize performance and assignment goal achievement.
- Future improvements:
  - stronger enemy policy
  - larger maps / multiple enemies
  - double DQN or dueling DQN

## References
- Include GitHub/Paper references used for RL and Bomberman-like mechanics.
