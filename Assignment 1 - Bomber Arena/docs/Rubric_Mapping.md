# Rubric Mapping - CDS524 Assignment 1

This document maps project outputs to each rubric item.

## 1. Game Design (10 marks)

### 1.1 Clear objective and rules (2)
- Evidence: `README.md` section "Game Objective and Rules"
- Game objective, win/lose/timeout rules are explicit.

### 1.2 State space and action space defined (2)
- Evidence: `README.md` section "State Space, Action Space"
- Code: `bomber_arena/environment.py` (`ACTION_NAMES`, `_build_state`)

### 1.3 Reward function with positive/negative rewards (3)
- Evidence: `README.md` reward table
- Code: `bomber_arena/environment.py` (`step`, `reward_breakdown`)

### 1.4 Game design documentation and diagrams (3)
- Evidence: `README.md`, report template in `docs/Report_Template.md`

## 2. Q-Learning Implementation (10 marks)

### 2.1 Correct Q-learning implementation in language (3)
- Evidence: `bomber_arena/dqn.py`, `bomber_arena/replay_buffer.py`

### 2.2 Policy learned to maximize cumulative reward (3)
- Evidence: training logs and curves in `outputs/`
- `reward_curve.png`, `win_rate_curve.png`, `evaluation_comparison.csv`

### 2.3 Effective use of epsilon-greedy, learning rate, discount factor (2)
- Evidence: `configs/default.yaml` (`epsilon_*`, `learning_rate`, `gamma`)
- Code: `bomber_arena/dqn.py` (`act`, `end_episode`)

### 2.4 Documentation of implementation (2)
- Evidence: `README.md` and `docs/Report_Template.md`

## 3. Game Interaction (10 marks)

### 3.1 UI allows interaction with environment (3)
- Evidence: `bomber_arena/ui.py`, `python main.py play`

### 3.2 UI displays state, actions, rewards/penalties (3)
- Evidence: side panel in UI; reward breakdown shown per step

### 3.3 Appropriate use of frameworks (2)
- Evidence: Pygame (UI), PyTorch (DQN), Matplotlib (evaluation)

### 3.4 Smooth and intuitive interaction (2)
- Evidence: keyboard controls, replay loop, visual status panel

## 4. Documentation and Presentation (10 marks)

### 4.1 Report includes design, implementation, evaluation (4)
- Evidence: `docs/Report_Template.md`

### 4.2 Video demo and algorithm explanation (3)
- Evidence: `docs/Video_Presentation_Script.md`

### 4.3 Challenges and solutions explained (2)
- Evidence: sections included in report template/video script

### 4.4 Overall quality and clarity (1)
- Evidence: structured README, reproducible commands, outputs folder artifacts
