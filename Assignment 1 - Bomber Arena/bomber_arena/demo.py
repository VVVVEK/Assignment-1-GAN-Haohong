from __future__ import annotations

from typing import Dict

from .environment import BomberArenaEnv
from .ui import BomberArenaRenderer


def _create_env(config: Dict[str, object], seed: int) -> BomberArenaEnv:
    env_cfg = config["env"]  # type: ignore[index]
    rewards = config["rewards"]  # type: ignore[arg-type]
    return BomberArenaEnv(
        width=env_cfg["width"],  # type: ignore[index]
        height=env_cfg["height"],  # type: ignore[index]
        max_steps=env_cfg["max_steps"],  # type: ignore[index]
        bomb_timer=env_cfg["bomb_timer"],  # type: ignore[index]
        blast_range=env_cfg["blast_range"],  # type: ignore[index]
        crate_density=env_cfg["crate_density"],  # type: ignore[index]
        coin_drop_prob=env_cfg.get("coin_drop_prob", 0.35),  # type: ignore[arg-type]
        agent_spawn=env_cfg.get("agent_spawn", [1, 1]),  # type: ignore[arg-type]
        enemy_spawn=env_cfg.get("enemy_spawn", [9, 9]),  # type: ignore[arg-type]
        rewards=rewards,
        seed=seed,
    )


def _load_trained_agent(
    config: Dict[str, object],
    model_path: str,
    env_state_size: int,
    env_action_size: int,
) -> object:
    from .trainer import create_agent

    seed = int(config.get("seed", 42))  # type: ignore[arg-type]
    agent = create_agent(config=config, state_size=env_state_size, action_size=env_action_size, seed=seed)
    agent.load(model_path)
    agent.epsilon = 0.0
    return agent


def run_demo(
    config: Dict[str, object],
    model_path: str,
    episodes_override: int | None = None,
    fps_override: int | None = None,
    step_delay_ms_override: int | None = None,
    hold_final_ms_override: int | None = None,
) -> None:
    seed = int(config.get("seed", 42))  # type: ignore[arg-type]
    env = _create_env(config, seed=seed)
    agent = _load_trained_agent(config, model_path, env.state_size, env.action_size)

    demo_cfg = config.get("demo") or {}
    episodes = int(episodes_override if episodes_override is not None else demo_cfg.get("episodes", 3))
    fps = int(fps_override if fps_override is not None else demo_cfg.get("fps", 8))
    step_delay_ms = int(
        step_delay_ms_override if step_delay_ms_override is not None else demo_cfg.get("step_delay_ms", 200)
    )
    hold_final_ms = int(
        hold_final_ms_override if hold_final_ms_override is not None else demo_cfg.get("hold_final_ms", 3000)
    )

    renderer = BomberArenaRenderer(env=env, fps=fps, title="Ancient Temple Arena - Trained AI Demo")

    try:
        running = True
        for episode in range(1, episodes + 1):
            if not running:
                break

            state = env.reset()
            done = False
            total_reward = 0.0
            last_reward = 0.0
            last_action = None
            enemy_action = "none"
            reward_breakdown = None
            outcome = "ongoing"

            renderer.draw(
                mode="Demo (Trained AI)",
                episode=episode,
                step=0,
                total_reward=total_reward,
                last_reward=last_reward,
                last_action=last_action,
                enemy_action=enemy_action,
                outcome=outcome,
                epsilon=agent.epsilon,
                reward_breakdown=reward_breakdown,
            )

            while not done:
                running = renderer.check_quit_only()
                if not running:
                    break

                action = agent.act(state, training=False)
                next_state, reward, done, info = env.step(action)

                state = next_state
                total_reward += reward
                last_reward = reward
                last_action = action
                enemy_action = str(info["enemy_action"])
                outcome = str(info["outcome"])
                reward_breakdown = info.get("reward_breakdown")

                renderer.draw(
                    mode="Demo (Trained AI)",
                    episode=episode,
                    step=int(info["step"]),
                    total_reward=total_reward,
                    last_reward=last_reward,
                    last_action=last_action,
                    enemy_action=enemy_action,
                    outcome=outcome,
                    epsilon=agent.epsilon,
                    reward_breakdown=reward_breakdown,  # type: ignore[arg-type]
                )
                renderer.delay(step_delay_ms)
                renderer.tick()

            if running and hold_final_ms > 0:
                renderer.delay(hold_final_ms)

    finally:
        renderer.close()


def run_manual_play(config: Dict[str, object], fps_override: int | None = None) -> None:
    seed = int(config.get("seed", 42))  # type: ignore[arg-type]
    env = _create_env(config, seed=seed)

    demo_cfg = config.get("demo") or {}
    fps = int(fps_override if fps_override is not None else demo_cfg.get("fps", 8))

    renderer = BomberArenaRenderer(env=env, fps=max(6, fps), title="Ancient Temple Arena - Manual Play")

    print("Manual controls: Arrow keys/WASD to move, Space/Enter to place bomb, X to stay, Q/Esc to quit.")

    try:
        running = True
        episode = 1
        state = env.reset()
        done = False
        total_reward = 0.0
        last_reward = 0.0
        last_action = None
        enemy_action = "none"
        outcome = "ongoing"
        reward_breakdown = None

        while running:
            renderer.draw(
                mode="Manual Play",
                episode=episode,
                step=env.steps,
                total_reward=total_reward,
                last_reward=last_reward,
                last_action=last_action,
                enemy_action=enemy_action,
                outcome=outcome,
                epsilon=None,
                reward_breakdown=reward_breakdown,  # type: ignore[arg-type]
            )

            running, action = renderer.poll_manual_input()
            if not running:
                break

            if action is not None and not done:
                state, reward, done, info = env.step(action)
                _ = state

                total_reward += reward
                last_reward = reward
                last_action = action
                enemy_action = str(info["enemy_action"])
                outcome = str(info["outcome"])
                reward_breakdown = info.get("reward_breakdown")

            if done:
                renderer.draw(
                    mode="Manual Play",
                    episode=episode,
                    step=env.steps,
                    total_reward=total_reward,
                    last_reward=last_reward,
                    last_action=last_action,
                    enemy_action=enemy_action,
                    outcome=outcome,
                    epsilon=None,
                    reward_breakdown=reward_breakdown,  # type: ignore[arg-type]
                )
                renderer.delay(1800)

                episode += 1
                state = env.reset()
                _ = state
                done = False
                total_reward = 0.0
                last_reward = 0.0
                last_action = None
                enemy_action = "none"
                outcome = "ongoing"
                reward_breakdown = None

            renderer.tick()

    finally:
        renderer.close()