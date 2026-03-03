# Demo Video Script (5-7 minutes)

## 0:00 - 0:40 Project Intro
- This is CDS524 Assignment 1.
- Project name: Bomber Arena with Deep Q-Learning.
- Objective: train an RL agent to maximize cumulative reward by defeating enemy in a bomb arena.

## 0:40 - 1:40 Game Design
- Show game map and explain objects (walls, crates, coins, bombs).
- Explain action space (6 actions).
- Explain terminal conditions: win / lose / timeout.

## 1:40 - 2:50 Q-Learning (DQN) Design
- Explain why DQN is used instead of Q-table.
- Explain epsilon-greedy, replay buffer, target network.
- Point to hyperparameters in `configs/default.yaml`.

## 2:50 - 4:10 Live Demo
- Run trained model demo:
  - `python main.py demo --model outputs/dqn_agent.pt`
- Highlight UI panel:
  - current action
  - reward breakdown
  - outcome and progress

## 4:10 - 5:20 Evaluation
- Show training curves from `outputs/`.
- Show trained-vs-random results from `evaluation_comparison.csv`.
- Explain performance gains.

## 5:20 - 6:30 Challenges and Solutions
- Reward shaping difficulty and balancing risk.
- Early exploration instability.
- How invalid-action penalties and danger penalties improved behavior.

## 6:30 - 7:00 Conclusion
- Summarize achievement of assignment requirements.
- Mention future extension ideas.
