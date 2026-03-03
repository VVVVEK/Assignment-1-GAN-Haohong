# 让 Demo 里 AI 主动放炸弹：需要改的代码位置（发给 Gemini 用）

## 问题
训练好的 AI 在 demo 里仍然以 **stay** 为主、不主动放炸弹。需要改奖励与逻辑，使「放炸弹」的即时收益明显高于「stay」。

---

## 需要修改的文件与内容

### 1. `configs/default.yaml`

**位置**：`rewards` 段里的 `place_bomb`。

**修改**：把 `place_bomb: 2.5` 改成 **`place_bomb: 6.0`**（或 5.0～8.0 之间）。  
这样单步「放炸弹」的即时奖励远大于「stay」的 -0.75，策略会更倾向放炸弹。

---

### 2. `bomber_arena/environment.py`

**位置**：在 `step()` 里，**成功执行 place_bomb 后**给奖励的那一段。即：`if agent_placed_bomb:` 里已经有一个 `place_bomb` 奖励；在这段**后面**再增加一段逻辑。

**要加的逻辑**：
- 当 `agent_placed_bomb` 为 True 时，找到**刚放的那颗炸弹**（`self.bombs` 里最后一个 `owner == "agent"` 的炸弹）。
- 用该炸弹调用 `_blast_cells(bomb)` 得到爆炸范围，检查 **`self.enemy_pos` 是否在这个范围内**（且 `self.enemy_alive`）。
- 若敌人在爆炸范围内，额外加一笔奖励，数值从配置读，例如新键 `place_bomb_near_enemy: 4.0`（在 `configs/default.yaml` 的 `rewards` 里新增），用 `self.rewards.get("place_bomb_near_enemy", 0.0)`，用 `_add_reward` 记到 `reward_breakdown`，key 可叫 `"place_bomb_near_enemy"`。

**目的**：让「在敌人附近放炸弹」得到更高即时奖励，促进主动放炸弹而不是一直 stay。

**在 default.yaml 里**：在 `rewards` 中增加一行：**`place_bomb_near_enemy: 4.0`**（可放在 `place_bomb` 下面）。

---

## 总结（给 Gemini 的执行清单）

| 文件 | 修改内容 |
|------|----------|
| **configs/default.yaml** | 1) `place_bomb: 2.5` → `place_bomb: 6.0`；2) 在 rewards 中新增 `place_bomb_near_enemy: 4.0`。 |
| **bomber_arena/environment.py** | 在 `if agent_placed_bomb:` 给完 `place_bomb` 奖励之后，增加：若刚放的炸弹的 `_blast_cells` 包含 `self.enemy_pos` 且敌人存活，则 `_add_reward(..., "place_bomb_near_enemy", self.rewards.get("place_bomb_near_enemy", 0.0))`。 |

修改完成后需要**重新训练**（`python main.py train`），再运行 `python main.py demo` 看效果。
