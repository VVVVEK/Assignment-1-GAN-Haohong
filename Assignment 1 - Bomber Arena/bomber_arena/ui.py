from __future__ import annotations

from typing import List, Sequence, Tuple

import pygame

from .environment import ACTION_NAMES, BomberArenaEnv


class BomberArenaRenderer:
    def __init__(
        self,
        env: BomberArenaEnv,
        cell_size: int = 56,
        margin: int = 28,
        fps: int = 8,
        title: str = "Ancient Temple Arena - DQN Trial",
    ) -> None:
        pygame.init()
        pygame.display.set_caption(title)

        self.env = env
        self.cell_size = int(cell_size)
        self.margin = int(margin)
        self.fps = int(fps)

        self.grid_w = self.env.width * self.cell_size
        self.grid_h = self.env.height * self.cell_size
        self.panel_w = 430

        window_w = self.grid_w + self.margin * 2 + self.panel_w
        window_h = self.grid_h + self.margin * 2

        self.screen = pygame.display.set_mode((window_w, window_h))
        self.clock = pygame.time.Clock()

        self.font_title = self._font(["Avenir Next", "Futura", "Trebuchet MS"], 38, bold=True)
        self.font_subtitle = self._font(["Avenir Next", "Gill Sans", "Verdana"], 16, bold=False)
        self.font_main = self._font(["Avenir Next", "Trebuchet MS", "Verdana"], 19, bold=False)
        self.font_key = self._font(["Avenir Next", "Trebuchet MS", "Verdana"], 16, bold=True)
        self.font_small = self._font(["Avenir Next", "Trebuchet MS", "Verdana"], 15, bold=False)

        # 古庙/神庙风格配色方案
        self.colors = {
            "bg_top": (43, 48, 42),          # 幽暗苔藓绿
            "bg_bottom": (20, 22, 18),       # 深邃石板黑
            "bg_glow": (139, 115, 85),       # 摇曳的火炬暖光
            "board_shell": (38, 38, 38),     # 外层祭坛基座
            "board_border": (80, 75, 65),    # 祭坛石质边框
            "grid_line": (55, 50, 40),       # 地砖缝隙
            "floor_a": (114, 105, 83),       # 砂岩地砖A
            "floor_b": (98, 89, 68),         # 砂岩地砖B
            "wall": (65, 68, 62),            # 古老石墙
            "wall_inner": (45, 48, 42),      # 石墙裂纹/阴影
            "crate": (101, 67, 33),          # 腐朽的木箱/陶罐
            "crate_inner": (70, 45, 20),     # 木纹暗部
            "coin": (255, 215, 0),           # 神庙遗迹金币
            "coin_ring": (218, 165, 32),     # 金币暗角
            "agent": (64, 180, 229),         # 我方小人长袍 (青蓝色)
            "agent_ring": (20, 80, 100),     # 我方小人阴影
            "enemy": (200, 60, 60),          # 敌方小人长袍 (猩红色)
            "enemy_ring": (100, 20, 20),     # 敌方小人阴影
            "bomb": (35, 35, 35),            # 铁壳炸弹
            "bomb_ring": (180, 180, 180),    # 炸弹引线颜色
            "flame_core": (255, 230, 100),   # 爆炸核心高光
            "flame_outer": (255, 100, 20),   # 爆炸外围神火
            "panel_bg": (28, 28, 25),        # 侧边栏羊皮纸/石板底色
            "panel_border": (80, 75, 65),    # 侧边栏边框
            "chip_bg": (45, 42, 38),         # 数据板底色
            "chip_border": (90, 85, 75),     # 数据板边框
            "text_main": (230, 225, 210),    # 主文字 (羊皮纸白)
            "text_muted": (160, 155, 140),   # 次要文字 (风化石色)
            "ok": (100, 200, 120),           # 正向奖励绿
            "bad": (220, 90, 90),            # 负向奖励红
            "bar_bg": (40, 38, 35),          # 条形图底色
        }

        self._background = self._build_background_surface(window_w, window_h)

    def _font(self, candidates: Sequence[str], size: int, bold: bool) -> pygame.font.Font:
        for name in candidates:
            font_path = pygame.font.match_font(name)
            if font_path:
                return pygame.font.Font(font_path, size)
        return pygame.font.SysFont("sans", size, bold=bold)

    def _build_background_surface(self, width: int, height: int) -> pygame.Surface:
        surface = pygame.Surface((width, height))
        for y in range(height):
            t = y / max(1, height - 1)
            r = int(self.colors["bg_top"][0] * (1 - t) + self.colors["bg_bottom"][0] * t)
            g = int(self.colors["bg_top"][1] * (1 - t) + self.colors["bg_bottom"][1] * t)
            b = int(self.colors["bg_top"][2] * (1 - t) + self.colors["bg_bottom"][2] * t)
            pygame.draw.line(surface, (r, g, b), (0, y), (width, y))

        # 模拟神庙中摇曳的火光辉光
        glow = pygame.Surface((width, height), pygame.SRCALPHA)
        pygame.draw.circle(glow, (*self.colors["bg_glow"], 40), (width // 4, height // 2), height // 2)
        pygame.draw.circle(glow, (*self.colors["bg_glow"], 20), (width // 2, height // 3), height // 3)
        surface.blit(glow, (0, 0))

        return surface

    def _grid_origin(self) -> Tuple[int, int]:
        return self.margin, self.margin

    def _grid_frame_rect(self) -> pygame.Rect:
        return pygame.Rect(
            self.margin - 12,
            self.margin - 12,
            self.grid_w + 24,
            self.grid_h + 24,
        )

    def _cell_rect(self, x: int, y: int) -> pygame.Rect:
        ox, oy = self._grid_origin()
        return pygame.Rect(
            ox + x * self.cell_size,
            oy + y * self.cell_size,
            self.cell_size,
            self.cell_size,
        )

    def _cell_center(self, x: int, y: int) -> Tuple[int, int]:
        rect = self._cell_rect(x, y)
        return rect.centerx, rect.centery

    def _draw_tile(self, x: int, y: int, tile: str) -> None:
        rect = self._cell_rect(x, y)

        # 绘制砂岩地砖
        floor_color = self.colors["floor_a"] if (x + y) % 2 == 0 else self.colors["floor_b"]
        pygame.draw.rect(self.screen, floor_color, rect)

        inner = rect.inflate(-6, -6)

        if tile == "#":
            # 神庙石砖墙
            pygame.draw.rect(self.screen, self.colors["wall"], rect, border_radius=4)
            pygame.draw.rect(self.screen, self.colors["wall_inner"], inner, border_radius=2, width=3)
            # 添加石砖的横向缝隙，增加质感
            pygame.draw.line(self.screen, self.colors["wall_inner"], (rect.left + 4, rect.centery), (rect.right - 4, rect.centery), 2)
            
        elif tile == "C":
            # 腐朽的木箱/陶罐
            pygame.draw.rect(self.screen, self.colors["crate"], rect, border_radius=6)
            pygame.draw.rect(self.screen, self.colors["crate_inner"], inner, border_radius=4, width=3)
            # 交叉的木板纹路
            pygame.draw.line(self.screen, self.colors["crate_inner"], rect.topleft, rect.bottomright, 3)
            pygame.draw.line(self.screen, self.colors["crate_inner"], rect.topright, rect.bottomleft, 3)
            
        elif tile == "$":
            # 神庙金币/遗物
            cx, cy = rect.center
            pygame.draw.circle(self.screen, self.colors["coin_ring"], (cx, cy), self.cell_size // 4)
            pygame.draw.circle(self.screen, self.colors["coin"], (cx, cy), self.cell_size // 5)
            # 金币中间的孔或印记
            pygame.draw.rect(self.screen, self.colors["coin_ring"], (cx - 3, cy - 3, 6, 6))

        # 地砖缝隙
        pygame.draw.rect(self.screen, self.colors["grid_line"], rect, width=1)

    def poll_manual_input(self) -> Tuple[bool, int | None]:
        running = True
        action = None

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key in (pygame.K_UP, pygame.K_w):
                    action = 1
                elif event.key in (pygame.K_DOWN, pygame.K_s):
                    action = 2
                elif event.key in (pygame.K_LEFT, pygame.K_a):
                    action = 3
                elif event.key in (pygame.K_RIGHT, pygame.K_d):
                    action = 4
                elif event.key in (pygame.K_SPACE, pygame.K_RETURN):
                    action = 5
                elif event.key == pygame.K_x:
                    action = 0

        return running, action

    def check_quit_only(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
        return True

    def _draw_entity(self, pos: Tuple[int, int], base: Tuple[int, int, int], ring: Tuple[int, int, int], label: str) -> None:
        cx, cy = self._cell_center(pos[0], pos[1])
        
        # 绘制脚底阴影
        pygame.draw.ellipse(self.screen, ring, (cx - 15, cy + 10, 30, 12))
        
        # 绘制小人 (神庙守卫/探险者形象)
        # 头部
        pygame.draw.circle(self.screen, (240, 220, 200), (cx, cy - 12), 7)
        # 身体长袍
        pygame.draw.rect(self.screen, base, (cx - 8, cy - 5, 16, 18), border_radius=4)
        # 手臂
        pygame.draw.line(self.screen, base, (cx - 8, cy), (cx - 14, cy + 6), 4)
        pygame.draw.line(self.screen, base, (cx + 8, cy), (cx + 14, cy + 6), 4)
        # 腿部
        pygame.draw.line(self.screen, (40, 40, 40), (cx - 4, cy + 12), (cx - 6, cy + 20), 4)
        pygame.draw.line(self.screen, (40, 40, 40), (cx + 4, cy + 12), (cx + 6, cy + 20), 4)

        # 头部上方显示标识 (A 或 E)
        txt = self.font_key.render(label, True, (255, 255, 255))
        self.screen.blit(txt, txt.get_rect(center=(cx, cy - 26)))

    def _draw_bombs_and_flames(self) -> None:
        # 绘制神庙烈焰
        for flame in self.env.flames:
            rect = self._cell_rect(flame.x, flame.y).inflate(-8, -8)
            # 火焰外延
            pygame.draw.ellipse(self.screen, self.colors["flame_outer"], rect)
            # 火焰核心
            pygame.draw.ellipse(self.screen, self.colors["flame_core"], rect.inflate(-8, -12))

        ticks = pygame.time.get_ticks()
        for bomb in self.env.bombs:
            cx, cy = self._cell_center(bomb.x, bomb.y)
            # 炸弹实体 (铁球体)
            pygame.draw.circle(self.screen, self.colors["bomb"], (cx, cy + 4), self.cell_size // 4)
            # 炸弹高光，增加立体感
            pygame.draw.circle(self.screen, (80, 80, 80), (cx - 4, cy + 1), 4)
            
            # 绘制炸弹引线
            fuse_rect = [cx - 2, cy - 18, 16, 16]
            pygame.draw.arc(self.screen, self.colors["bomb_ring"], fuse_rect, 0, 3.14/1.5, 3)
            
            # 绘制引线上的火花
            pulse = 2 + ((ticks // 80) % 3)
            spark_x, spark_y = cx + 12, cy - 12
            pygame.draw.circle(self.screen, self.colors["flame_outer"], (spark_x, spark_y), pulse + 1)
            pygame.draw.circle(self.screen, self.colors["flame_core"], (spark_x, spark_y), pulse)

            # 倒计时显示在炸弹身上
            timer = self.font_small.render(str(max(0, bomb.timer)), True, (255, 255, 255))
            self.screen.blit(timer, timer.get_rect(center=(cx, cy + 4)))

    def _draw_chip(self, rect: pygame.Rect, text: str, color: Tuple[int, int, int]) -> None:
        pygame.draw.rect(self.screen, self.colors["chip_bg"], rect, border_radius=6)
        pygame.draw.rect(self.screen, self.colors["chip_border"], rect, width=2, border_radius=6)
        label = self.font_small.render(text, True, color)
        self.screen.blit(label, (rect.x + 10, rect.y + 8))

    def _render_stat_line(
        self,
        panel_rect: pygame.Rect,
        y: int,
        key: str,
        value: str,
        value_color: Tuple[int, int, int],
    ) -> int:
        key_surf = self.font_small.render(key, True, self.colors["text_muted"])
        value_surf = self.font_small.render(value, True, value_color)
        self.screen.blit(key_surf, (panel_rect.x + 18, y))
        self.screen.blit(value_surf, (panel_rect.right - value_surf.get_width() - 18, y))
        return y + 24

    def _draw_reward_breakdown(
        self,
        panel_rect: pygame.Rect,
        start_y: int,
        reward_breakdown: List[Tuple[str, float]] | None,
    ) -> int:
        title = self.font_key.render("Temple Relic Logs", True, self.colors["text_main"])
        self.screen.blit(title, (panel_rect.x + 16, start_y))
        y = start_y + 28

        if not reward_breakdown:
            text = self.font_small.render("No events recorded yet", True, self.colors["text_muted"])
            self.screen.blit(text, (panel_rect.x + 18, y))
            return y + 24

        recent = reward_breakdown[-6:]
        for key, value in recent:
            bar_rect = pygame.Rect(panel_rect.x + 18, y, panel_rect.width - 36, 22)
            pygame.draw.rect(self.screen, self.colors["bar_bg"], bar_rect, border_radius=4)

            normalized = min(1.0, abs(value) / 40.0)
            fill_width = max(2, int((bar_rect.width - 2) * normalized))
            fill_rect = pygame.Rect(bar_rect.x + 1, bar_rect.y + 1, fill_width, bar_rect.height - 2)
            fill_color = self.colors["ok"] if value >= 0 else self.colors["bad"]
            pygame.draw.rect(self.screen, fill_color, fill_rect, border_radius=3)

            label = f"{key}: {value:+.2f}"
            label_surf = self.font_small.render(label, True, (240, 240, 240))
            self.screen.blit(label_surf, (bar_rect.x + 8, bar_rect.y + 3))
            y += 27

        return y

    def draw(
        self,
        mode: str,
        episode: int,
        step: int,
        total_reward: float,
        last_reward: float,
        last_action: int | None,
        enemy_action: str,
        outcome: str,
        epsilon: float | None,
        reward_breakdown: List[Tuple[str, float]] | None,
    ) -> None:
        self.screen.blit(self._background, (0, 0))

        frame_rect = self._grid_frame_rect()
        pygame.draw.rect(self.screen, self.colors["board_shell"], frame_rect, border_radius=10)
        pygame.draw.rect(self.screen, self.colors["board_border"], frame_rect, width=4, border_radius=10)

        for y in range(self.env.height):
            for x in range(self.env.width):
                tile = self.env.grid[y][x]
                self._draw_tile(x, y, tile)

        self._draw_bombs_and_flames()

        if self.env.agent_alive:
            self._draw_entity(self.env.agent_pos, self.colors["agent"], self.colors["agent_ring"], "A")
        if self.env.enemy_alive:
            self._draw_entity(self.env.enemy_pos, self.colors["enemy"], self.colors["enemy_ring"], "E")

        panel_x = self.margin * 2 + self.grid_w
        panel_rect = pygame.Rect(panel_x, self.margin, self.panel_w - self.margin, self.grid_h)
        pygame.draw.rect(self.screen, self.colors["panel_bg"], panel_rect, border_radius=8)
        pygame.draw.rect(self.screen, self.colors["panel_border"], panel_rect, width=3, border_radius=8)

        title = self.font_title.render("TEMPLE ARENA", True, self.colors["text_main"])
        subtitle = self.font_subtitle.render("DQN Battle Console", True, self.colors["text_muted"])
        self.screen.blit(title, (panel_rect.x + 16, panel_rect.y + 16))
        self.screen.blit(subtitle, (panel_rect.x + 18, panel_rect.y + 60))

        chips_y = panel_rect.y + 88
        reward_color = self.colors["ok"] if last_reward >= 0 else self.colors["bad"]
        chip_w = (panel_rect.width - 42) // 2
        self._draw_chip(
            pygame.Rect(panel_rect.x + 16, chips_y, chip_w, 34),
            f"Last: {last_reward:+.2f}",
            reward_color,
        )
        self._draw_chip(
            pygame.Rect(panel_rect.x + 24 + chip_w, chips_y, chip_w, 34),
            f"Total: {total_reward:+.1f}",
            self.colors["text_main"],
        )

        y = chips_y + 48
        action_name = ACTION_NAMES[last_action] if last_action is not None else "none"
        outcome_color = self.colors["text_main"]
        if outcome == "win":
            outcome_color = self.colors["ok"]
        elif outcome in {"lose", "timeout", "draw"}:
            outcome_color = self.colors["bad"]

        y = self._render_stat_line(panel_rect, y, "Mode", mode, self.colors["text_main"])
        y = self._render_stat_line(panel_rect, y, "Episode", str(episode), self.colors["text_main"])
        y = self._render_stat_line(panel_rect, y, "Step", f"{step}/{self.env.max_steps}", self.colors["text_main"])
        y = self._render_stat_line(panel_rect, y, "Agent Action", action_name, self.colors["text_main"])
        y = self._render_stat_line(panel_rect, y, "Enemy Action", enemy_action, self.colors["text_main"])
        y = self._render_stat_line(panel_rect, y, "Outcome", outcome, outcome_color)
        y = self._render_stat_line(
            panel_rect,
            y,
            "Agent Bomb CD",
            str(self.env.agent_bomb_cooldown),
            self.colors["text_main"],
        )
        y = self._render_stat_line(
            panel_rect,
            y,
            "Enemy Bomb CD",
            str(self.env.enemy_bomb_cooldown),
            self.colors["text_main"],
        )
        if epsilon is not None:
            y = self._render_stat_line(panel_rect, y, "Epsilon", f"{epsilon:.3f}", self.colors["text_main"])

        y += 6
        y = self._draw_reward_breakdown(panel_rect, y, reward_breakdown)

        hint = self.font_small.render("Controls: WASD/Arrows | Space bomb | X stay", True, self.colors["text_muted"])
        self.screen.blit(hint, (panel_rect.x + 16, panel_rect.bottom - 28))

        pygame.display.flip()

    def delay(self, delay_ms: int) -> None:
        pygame.time.delay(int(delay_ms))

    def tick(self) -> None:
        self.clock.tick(self.fps)

    def close(self) -> None:
        pygame.quit()