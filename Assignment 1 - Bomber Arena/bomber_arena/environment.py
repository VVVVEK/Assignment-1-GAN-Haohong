from __future__ import annotations
from dataclasses import dataclass
import random
from typing import Dict, List, Tuple
from collections import deque
import numpy as np

ACTION_NAMES = ("stay", "up", "down", "left", "right", "place_bomb")
ACTION_TO_DELTA = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}

@dataclass
class Bomb:
    x: int; y: int; timer: int; owner: str; blast_range: int

@dataclass
class Flame:
    x: int; y: int; timer: int

class BomberArenaEnv:
    def __init__(self, width: int, height: int, max_steps: int, bomb_timer: int, blast_range: int, crate_density: float, coin_drop_prob: float, agent_spawn: List[int], enemy_spawn: List[int], rewards: Dict[str, float], seed: int | None = None) -> None:
        self.width, self.height, self.max_steps = int(width), int(height), int(max_steps)
        self.default_bomb_timer, self.default_blast_range = int(bomb_timer), int(blast_range)
        self.crate_density, self.coin_drop_prob = float(crate_density), float(coin_drop_prob)
        self.agent_spawn, self.enemy_spawn = (int(agent_spawn[0]), int(agent_spawn[1])), (int(enemy_spawn[0]), int(enemy_spawn[1]))
        self.rewards = {k: float(v) for k, v in rewards.items()}
        self.rng = random.Random(seed)
        self.action_size = len(ACTION_NAMES) 
        self.reset()

    @property
    def state_size(self) -> int: return 73 

    def _is_in_bounds(self, x: int, y: int) -> bool: 
        return 0 <= x < self.width and 0 <= y < self.height
        
    def _tile(self, x: int, y: int) -> str: 
        return self.grid[y][x]
    
    def _is_walkable(self, x: int, y: int) -> bool:
        if not self._is_in_bounds(x, y): return False
        if self._tile(x, y) != ".": return False
        if any(b.x == x and b.y == y for b in self.bombs): return False
        return True
    
    def _manhattan(self, p1, p2): 
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def reset(self) -> np.ndarray:
        self.grid = [["." for _ in range(self.width)] for _ in range(self.height)]
        for x in range(self.width): self.grid[0][x] = self.grid[self.height-1][x] = "#"
        for y in range(self.height): self.grid[y][0] = self.grid[y][self.width-1] = "#"
        for y in range(2, self.height-1, 2):
            for x in range(2, self.width-1, 2): self.grid[y][x] = "#"
        
        safe = {(1,1),(1,2),(2,1),(self.enemy_spawn[0],self.enemy_spawn[1])}
        for y in range(1, self.height-1):
            for x in range(1, self.width-1):
                if self.grid[y][x] == "." and (x,y) not in safe and self.rng.random() < self.crate_density: 
                    self.grid[y][x] = "C"
                    
        self.agent_pos, self.enemy_pos = self.agent_spawn, self.enemy_spawn
        self.agent_alive = self.enemy_alive = True
        self.bombs, self.flames, self.steps, self.done = [], [], 0, False
        self.agent_bomb_cooldown = self.enemy_bomb_cooldown = 0
        return self._build_state()

    def _danger_cells(self):
        cells = set()
        for b in self.bombs:
            cells.add((b.x, b.y))
            for dx, dy in ((0,1),(0,-1),(1,0),(-1,0)):
                for s in range(1, b.blast_range + 1):
                    nx, ny = b.x + dx*s, b.y + dy*s
                    if not self._is_in_bounds(nx, ny) or self.grid[ny][nx] == "#": break
                    cells.add((nx, ny))
                    if self.grid[ny][nx] == "C": break
        return cells

    def _choose_enemy_action(self) -> int:
        """高级启发式敌人：使用 BFS 逃生并具备追踪攻击能力"""
        if not self.enemy_alive: return 0
        danger = self._danger_cells()
        ex, ey = self.enemy_pos

        # 1. 逃生优先级最高
        if (ex, ey) in danger:
            # BFS 寻找最近的安全位置
            queue = deque([(ex, ey, [])])
            visited = {(ex, ey)}
            while queue:
                cx, cy, path = queue.popleft()
                if (cx, cy) not in danger:
                    return path[0] if path else 0
                for act in [1, 2, 3, 4]:
                    dx, dy = ACTION_TO_DELTA[act]
                    nx, ny = cx + dx, cy + dy
                    if self._is_walkable(nx, ny) and (nx, ny) not in visited:
                        visited.add((nx, ny))
                        queue.append((nx, ny, path + [act]))
            return 0 # 躲无可躲

        # 2. 进攻：如果在玩家身边且 CD 好了
        dist = self._manhattan(self.enemy_pos, self.agent_pos)
        if self.enemy_bomb_cooldown == 0 and dist <= 1:
            return 5

        # 3. 追踪玩家
        best_act, min_d = 0, dist
        for act in [1, 2, 3, 4]:
            dx, dy = ACTION_TO_DELTA[act]
            nx, ny = ex + dx, ey + dy
            if self._is_walkable(nx, ny) and (nx, ny) != self.agent_pos:
                d = self._manhattan((nx, ny), self.agent_pos)
                if d < min_d:
                    min_d, best_act = d, act
        return best_act if best_act != 0 else random.choice([0, 1, 2, 3, 4])

    def _get_nearest_crate_pos(self, pos):
        min_d, best = float('inf'), pos
        for y in range(self.height):
            for x in range(self.width):
                if self.grid[y][x] == "C":
                    d = self._manhattan(pos, (x,y))
                    if d < min_d: min_d, best = d, (x,y)
        return best, min_d

    def _get_nearest_safe_pos(self, pos):
        danger = self._danger_cells()
        if pos not in danger: return pos, 0.0
        min_d, best = float('inf'), pos
        for y in range(self.height):
            for x in range(self.width):
                if (x,y) not in danger and self._is_walkable(x,y):
                    d = self._manhattan(pos, (x,y))
                    if d < min_d: min_d, best = d, (x,y)
        return best, min_d

    def _build_state(self) -> np.ndarray:
        ax, ay = self.agent_pos
        danger = self._danger_cells()
        obs = []
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                nx, ny = ax+dx, ay+dy
                if not self._is_in_bounds(nx, ny): obs.append(-1.0); continue
                t = self.grid[ny][nx]
                v = 0.0
                if t == "#": v = -1.0
                elif t == "C": v = 0.4
                if (nx, ny) in danger: v = -0.7
                if self.enemy_alive and (nx, ny) == self.enemy_pos: v = 1.0
                obs.append(v)
        
        legal = [1.0 if self._is_walkable(ax+dx, ay+dy) else 0.0 for dx, dy in [(0,-1),(0,1),(-1,0),(1,0)]]
        
        _, c_dist = self._get_nearest_crate_pos((ax, ay))
        e_dist = self._manhattan((ax, ay), self.enemy_pos)
        safe_p, _ = self._get_nearest_safe_pos((ax, ay))

        scalars = [
            float(self.agent_alive), float(self.enemy_alive), self.agent_bomb_cooldown/2.0, self.steps/self.max_steps,
            (self.enemy_pos[0]-ax)/self.width, (self.enemy_pos[1]-ay)/self.height, e_dist/22.0,
            float((ax, ay) in danger), (safe_p[0]-ax)/self.width, (safe_p[1]-ay)/self.height,
            1.0 if c_dist <= 1.5 else 0.0, 1.0 if e_dist <= 2.0 else 0.0
        ]
        while len(scalars) < 20: scalars.append(0.0)
        return np.asarray(obs + legal + scalars, dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        self.steps += 1
        reward, r_break = 0.0, []
        p_pos, p_e_dist = self.agent_pos, self._manhattan(self.agent_pos, self.enemy_pos)
        _, p_c_dist = self._get_nearest_crate_pos(p_pos)
        
        # 1. 玩家动作执行
        invalid = False
        if action == 0:
            if p_pos not in self._danger_cells(): reward -= 1.0; r_break.append(("stay_penalty", -1.0))
        elif action in ACTION_TO_DELTA:
            dx, dy = ACTION_TO_DELTA[action]
            nx, ny = p_pos[0]+dx, p_pos[1]+dy
            if self._is_walkable(nx, ny) and (nx, ny) != self.enemy_pos: self.agent_pos = (nx, ny)
            else: invalid = True
        elif action == 5:
            if self.agent_bomb_cooldown == 0:
                b = Bomb(p_pos[0], p_pos[1], 3, "agent", 2)
                self.bombs.append(b); self.agent_bomb_cooldown = 2
                blast = self._blast_cells(b)
                if self.enemy_alive and self.enemy_pos in blast: reward += 40.0; r_break.append(("aggressive_bomb", 40.0))
                elif any(self.grid[cy][cx] == "C" for cx, cy in blast): reward += 15.0; r_break.append(("effective_bomb", 15.0))
                else: reward -= 15.0; r_break.append(("useless_bomb", -15.0))
            else: invalid = True
        if invalid: reward += self.rewards["invalid_action"]; r_break.append(("invalid", self.rewards["invalid_action"]))

        # 2. 敌人动作执行 (BFS 启发式)
        e_action = self._choose_enemy_action()
        if e_action in ACTION_TO_DELTA:
            dx, dy = ACTION_TO_DELTA[e_action]
            nx, ny = self.enemy_pos[0]+dx, self.enemy_pos[1]+dy
            if self._is_walkable(nx, ny) and (nx, ny) != self.agent_pos: self.enemy_pos = (nx, ny)
        elif e_action == 5 and self.enemy_bomb_cooldown == 0:
            self.bombs.append(Bomb(self.enemy_pos[0], self.enemy_pos[1], 3, "enemy", 2))
            self.enemy_bomb_cooldown = 2

        # 3. 奖励计算 (Hunter Instinct)
        n_pos, n_e_dist = self.agent_pos, self._manhattan(self.agent_pos, self.enemy_pos)
        _, n_c_dist = self._get_nearest_crate_pos(n_pos)
        if n_pos not in self._danger_cells():
            if n_c_dist < p_c_dist: reward += self.rewards["approach_crate"]
            if n_e_dist < p_e_dist:
                bonus = self.rewards["approach_enemy"] * (1.0 + 10.0/(n_e_dist + 1.0))
                reward += bonus; r_break.append(("hunter_instinct", bonus))
        else:
            reward += self.rewards["danger_zone"]
            sp, _ = self._get_nearest_safe_pos(n_pos)
            if self._manhattan(n_pos, sp) < self._manhattan(p_pos, sp): reward += 4.0

        # 4. 爆炸处理
        for b in self.bombs: b.timer -= 1
        exploding = [b for b in self.bombs if b.timer <= 0]
        self.bombs = [b for b in self.bombs if b.timer > 0]
        for b in exploding:
            for cx, cy in self._blast_cells(b):
                if (cx, cy) == self.agent_pos: self.agent_alive = False
                if (cx, cy) == self.enemy_pos: self.enemy_alive = False
                if self.grid[cy][cx] == "C": 
                    self.grid[cy][cx] = "."
                    if b.owner == "agent": reward += self.rewards["crate_destroy"]

        if self.agent_alive and not self.enemy_alive: reward += self.rewards["hit_enemy"]
        if not self.agent_alive: self.done = True; reward += self.rewards["lose"]
        elif not self.enemy_alive: self.done = True; reward += self.rewards["win"]
        elif self.steps >= self.max_steps: self.done = True; reward += self.rewards["timeout"]

        outcome = "lose" if not self.agent_alive else "win" if not self.enemy_alive else "timeout" if self.steps >= self.max_steps else "ongoing"
        self.agent_bomb_cooldown = max(0, self.agent_bomb_cooldown - 1)
        self.enemy_bomb_cooldown = max(0, self.enemy_bomb_cooldown - 1)
        info = {
            "outcome": outcome,
            "step": self.steps,
            "reward_breakdown": r_break,
            "enemy_action": ACTION_NAMES[e_action],
            "agent_action": ACTION_NAMES[action],
        }
        return self._build_state(), float(reward), self.done, info

    def _blast_cells(self, b):
        cells = [(b.x, b.y)]
        for dx, dy in ((0,1),(0,-1),(1,0),(-1,0)):
            for s in range(1, b.blast_range + 1):
                nx, ny = b.x + dx*s, b.y + dy*s
                if not self._is_in_bounds(nx, ny) or self.grid[ny][nx] == "#": break
                cells.append((nx, ny))
                if self.grid[ny][nx] == "C": break
        return cells