from __future__ import annotations

import csv
import json
import os
from typing import Dict, List

import numpy as np

from .trainer import create_agent, create_env


def evaluate_policy(
    config: Dict[str, object],
    episodes: int,
    seed: int,
    policy: str,
    model_path: str | None = None,
) -> Dict[str, float]:
    env = create_env(config, seed=seed)

    if policy not in {"trained", "random"}:
        raise ValueError("policy should be 'trained' or 'random'")

    agent = None
    if policy == "trained":
        if model_path is None:
            raise ValueError("model_path is required for trained policy evaluation")
        agent = create_agent(config, state_size=env.state_size, action_size=env.action_size, seed=seed)
        agent.load(model_path)
        agent.epsilon = 0.0

    rewards: List[float] = []
    steps_list: List[int] = []
    wins = 0

    for episode_idx in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0.0
        total_steps = 0
        outcome = "ongoing"

        while not done:
            if policy == "trained":
                assert agent is not None
                action = agent.act(state, training=False)
            else:
                action = np.random.randint(0, env.action_size)

            state, reward, done, info = env.step(int(action))
            total_reward += float(reward)
            total_steps += 1
            outcome = str(info["outcome"])

        rewards.append(total_reward)
        steps_list.append(total_steps)
        if outcome == "win":
            wins += 1

    return {
        "episodes": float(episodes),
        "win_rate": float(wins / max(1, episodes)),
        "avg_reward": float(np.mean(rewards) if rewards else 0.0),
        "std_reward": float(np.std(rewards) if rewards else 0.0),
        "avg_steps": float(np.mean(steps_list) if steps_list else 0.0),
    }


def run_comparison(
    config: Dict[str, object],
    model_path: str,
    output_dir: str,
    episodes_override: int | None = None,
) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)

    eval_cfg = config["evaluation"]  # type: ignore[index]
    base_seed = int(config.get("seed", 42))  # type: ignore[arg-type]
    episodes = int(episodes_override if episodes_override is not None else eval_cfg["episodes"])  # type: ignore[index]

    trained = evaluate_policy(
        config=config,
        episodes=episodes,
        seed=base_seed,
        policy="trained",
        model_path=model_path,
    )
    random_policy = evaluate_policy(
        config=config,
        episodes=episodes,
        seed=base_seed + 1000,
        policy="random",
    )

    json_path = os.path.join(output_dir, "evaluation_summary.json")
    csv_path = os.path.join(output_dir, "evaluation_comparison.csv")

    payload = {
        "trained_policy": trained,
        "random_policy": random_policy,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["policy", "episodes", "win_rate", "avg_reward", "std_reward", "avg_steps"],
        )
        writer.writeheader()
        writer.writerow({"policy": "trained", **trained})
        writer.writerow({"policy": "random", **random_policy})

    return {
        "evaluation_json": json_path,
        "evaluation_csv": csv_path,
    }
