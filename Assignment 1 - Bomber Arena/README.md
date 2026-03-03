# CDS524 Assignment 1 - Bomber Arena (DQN Q-Learning)

This project is a complete reinforcement learning game implementation for **CDS524 Assignment 1**.

- Game type: Grid-based action game (Bomber Arena)
- Algorithm: **Deep Q-Learning (DQN)**, which is a deep learning implementation of Q-learning
- Stack: Python, PyTorch, Pygame, Matplotlib

## 1. Game Objective and Rules

### Objective
Control the blue agent tank (`A`) to defeat the red enemy (`E`) by movement and bomb placement.

### Rules
1. Arena contains hard walls (`#`), breakable crates (`C`), and random coins (`$`).
2. Both agent and enemy can move in 4 directions or place bombs.
3. Bomb explodes after a timer and creates cross-shaped blast damage.
4. Crates can be destroyed by blasts; some crates drop coins.
5. Agent wins if enemy dies first, loses if agent dies first, timeout if max steps reached.

## 2. State Space, Action Space, Reward Function

### Action Space
`6` discrete actions:
- `0`: stay
- `1`: up
- `2`: down
- `3`: left
- `4`: right
- `5`: place_bomb

### State Space
A fixed-size state vector (57 dimensions):
1. `7x7` local observation centered at agent (`49` values)
2. 8 scalar features:
   - agent alive
   - enemy alive
   - agent bomb cooldown
   - enemy bomb cooldown
   - step progress
   - normalized distance to enemy
   - agent in danger zone flag
   - enemy in danger zone flag

### Reward Function
Implemented in `bomber_arena/environment.py` and exposed in `info['reward_breakdown']`.

- `step`: -0.25
- `invalid_action`: -1.5
- `danger_zone`: -1.0
- `crate_destroy`: +4.0
- `collect_coin`: +6.0
- `hit_enemy`: +35.0
- `self_hit`: -35.0
- `win`: +120.0
- `lose`: -120.0
- `timeout`: -30.0
- `approach_enemy`: distance shaping reward

## 3. Q-Learning (DQN) Implementation

Core files:
- `bomber_arena/dqn.py`: Q-network, epsilon-greedy policy, target network update
- `bomber_arena/replay_buffer.py`: experience replay buffer
- `bomber_arena/trainer.py`: training loop, logging, plotting, checkpoint save

Key techniques used:
- Epsilon-greedy exploration/exploitation
- Learning rate and discount factor control
- Experience replay
- Target network stabilization
- SmoothL1 (Huber) TD loss

## 4. UI and Interaction

UI file: `bomber_arena/ui.py`

The UI displays:
- Current game state (map, bombs, flames, entities)
- Agent and enemy actions
- Last reward and total reward
- Reward breakdown terms (positive and negative)
- Episode and step progress

This directly matches rubric item **3.2**.

## 5. Setup

```bash
cd "Assignment 1 - Bomber Arena"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 6. Run Commands

### Train
```bash
python main.py --config configs/default.yaml --output-dir outputs train
```

Quick smoke train:
```bash
python main.py train --episodes 20
```

### Evaluate (Trained vs Random Baseline)
```bash
python main.py --output-dir outputs evaluate --model outputs/dqn_agent.pt --episodes 80
```

### Demo (Trained AI with UI)
```bash
python main.py --output-dir outputs demo --model outputs/dqn_agent.pt --episodes 3 --fps 8
```

### Manual Play
```bash
python main.py play
```

Controls:
- Move: `Arrow Keys` or `WASD`
- Place bomb: `Space` / `Enter`
- Stay: `X`
- Quit: `Q` / `Esc`

## 7. Generated Artifacts (for report)

Training outputs in `outputs/`:
- `dqn_agent.pt`
- `training_log.csv`
- `reward_curve.png`
- `win_rate_curve.png`
- `steps_curve.png`
- `loss_curve.png`
- `evaluation_summary.json`
- `evaluation_comparison.csv`

These artifacts can be used directly in the written report and video presentation.

## 8. Assignment Deliverable Checklist

See:
- `docs/Rubric_Mapping.md`
- `docs/Report_Template.md`
- `docs/Video_Presentation_Script.md`
