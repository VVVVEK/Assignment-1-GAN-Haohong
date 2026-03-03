# Bomber Arena: 训练好的 AI 一直 “stay” 不进攻——原因与修改说明（发给 Gemini 用）

## 一、现象

运行 `python main.py demo` 时，训练好的 DQN 智能体表现异常：
- 几乎只选择 **stay**，不移动、不放炸弹；
- 无法有效得分，Total Reward 很负（如 -47）；
- Epsilon 已为 0，纯利用学到的策略，说明是**策略学偏了**，不是探索不足。

---

## 二、原因分析

### 1. 放炸弹当步就被扣 “危险区” 分（主要原因）

- **逻辑**：`_danger_cells_from_bombs()` 会把**所有**炸弹的爆炸范围都算成“危险格”，不区分炸弹还剩几拍爆炸。
- **结果**：智能体在**放炸弹的那一回合**，自己脚下就在这颗炸弹的爆炸范围内，立刻被算进危险区，得到 **danger_zone: -1.0**。
- **影响**：每次放炸弹都先吃 -1.0，要等 3 步后才可能拿到 hit_enemy (+35) 或 crate_destroy (+4)，DQN 难以学到“放炸弹是好的”，反而学到“放炸弹 = 立刻被罚”，于是偏向 **stay**。

### 2. 每步 -0.25，导致“苟活”比“冒险”更划算

- **逻辑**：每步固定 **step: -0.25**，220 步最多 -55；而 timeout 只 -30。
- **结果**：若智能体认为“动/放炸弹”容易触发 self_hit (-35)、lose (-120) 或 danger_zone (-1.0)，就会学到：**一直 stay 只吃 -0.25/步，比乱动更“安全”**，形成局部最优。

### 3. 放炸弹没有即时正反馈

- 炸到敌人 (+35)、炸箱子 (+4) 都要等爆炸发生（约 3 步后），**放炸弹的当步没有任何正奖励**。
- 在延迟奖励 + 上面两条惩罚下，Q(s, place_bomb) 容易被估低，策略倾向于不放炸弹。

---

## 三、已做的代码与配置修改

### 修改 1：`bomber_arena/environment.py`

**1）危险区只惩罚“即将爆炸”的炸弹（timer ≤ 1）**

- 新增方法：`_danger_cells_imminent()`，只统计 **timer ≤ 1** 的炸弹的爆炸格（即下一拍或本拍就炸）。
- **奖励**里的 danger_zone 改为用 `_danger_cells_imminent()` 计算，不再用 `_danger_cells_from_bombs()`。
- **效果**：放炸弹当步不会因为“自己刚放的炸弹”而吃 -1.0；只有站在**即将爆炸**的炸弹范围内才扣分。状态里的 `agent_in_danger` 仍用原来的 `_danger_cells_from_bombs()`，不影响观测。

**2）放炸弹给小额即时奖励**

- 当智能体**成功**执行 place_bomb（且冷却为 0）时，增加一项奖励：`place_bomb`，数值来自配置（默认 0.5）。
- 在 `step()` 里用 `self.rewards.get("place_bomb", 0.0)`，兼容没有该键的旧配置。

### 修改 2：`configs/default.yaml`

- **rewards.step**：`-0.25` → **`-0.5`**  
  - 让“一直 stay”的累积惩罚更大，鼓励尽快结束对局（赢或输）而不是拖到 timeout。
- **rewards.place_bomb**：新增 **`0.5`**  
  - 给放炸弹一个小的即时正奖励，便于 DQN 学到“放炸弹有用”。
- **agent.epsilon_decay**：`0.995` → **`0.997`**  
  - 探索衰减更慢，更多步数里会尝试移动和放炸弹。
- **training.episodes**：`900` → **`1200`**  
  - 多训一些局，有利于学到更积极的策略。

---

## 四、需要你（或 Gemini）确认 / 可再做的

1. **重新训练**  
   - 修改后**必须重新跑** `python main.py train`，才会得到新的 `outputs/dqn_agent.pt`。  
   - 再用 `python main.py demo` 看效果，预期会更多移动和放炸弹。

2. **可选进一步调参**  
   - 若仍偏保守：可再提高 `step` 惩罚（如 -0.75）、或略提高 `place_bomb`（如 0.8）。  
   - 若太激进常自杀：可微调 `self_hit` / `lose` 或 `danger_zone` 的强度。

3. **文档与 Report**  
   - 若 Report/Table 1 里写了具体 reward 数值，请把 **step** 和新增的 **place_bomb** 同步更新，并可在“Challenges & Solutions”里加一句：通过“仅对即将爆炸的炸弹算危险区”和“放炸弹即时奖励”缓解了 agent 只选 stay 的问题。

---

## 五、文件清单（发给 Gemini 时建议附带）

- `bomber_arena/environment.py`（含 `_danger_cells_imminent`、danger_zone 奖励改用该函数、place_bomb 奖励）
- `configs/default.yaml`（step、place_bomb、epsilon_decay、episodes 的修改）

**请求 Gemini 时可以说：**  
“请根据上述原因和修改说明，检查 environment.py 和 default.yaml 的实现是否一致、有无遗漏或更稳妥的写法（例如是否应对 place_bomb 做上限或归一化等）。并确认按当前配置重新训练后，demo 时 agent 应更倾向于移动和放炸弹而非一直 stay。”
