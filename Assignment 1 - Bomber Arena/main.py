from __future__ import annotations

import argparse
import os
from typing import Dict

import yaml


def load_config(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("Config root must be a mapping")
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CDS524 Assignment 1 - Bomber Arena (DQN)")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--output-dir", default="outputs", help="Artifacts output directory")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")

    subparsers = parser.add_subparsers(dest="command", required=False)

    train_p = subparsers.add_parser("train", help="Train DQN agent")
    train_p.add_argument("--episodes", type=int, default=None, help="Override training episodes")

    demo_p = subparsers.add_parser("demo", help="Render trained policy")
    demo_p.add_argument("--model", default=None, help="Path to dqn_agent.pt")
    demo_p.add_argument("--episodes", type=int, default=None, help="Demo episodes")
    demo_p.add_argument("--fps", type=int, default=None, help="Render FPS")
    demo_p.add_argument("--step-delay-ms", type=int, default=None, help="Delay between steps")
    demo_p.add_argument("--hold-final-ms", type=int, default=None, help="Pause after each episode")

    play_p = subparsers.add_parser("play", help="Manual play mode")
    play_p.add_argument("--fps", type=int, default=None, help="Render FPS")

    eval_p = subparsers.add_parser("evaluate", help="Compare trained policy vs random baseline")
    eval_p.add_argument("--model", default=None, help="Path to dqn_agent.pt")
    eval_p.add_argument("--episodes", type=int, default=None, help="Evaluation episodes")

    parser.set_defaults(command="play", fps=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    if args.seed is not None:
        config["seed"] = int(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.command == "train":
        from bomber_arena.trainer import run_training

        results = run_training(config=config, output_dir=args.output_dir, episodes_override=args.episodes)
        print("Training artifacts:")
        for key, path in results.items():
            print(f"  {key}: {path}")
        return 0

    if args.command == "demo":
        from bomber_arena.demo import run_demo

        model_path = args.model or os.path.join(args.output_dir, "dqn_agent.pt")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at '{model_path}'. Train first or pass --model path."
            )
        run_demo(
            config=config,
            model_path=model_path,
            episodes_override=args.episodes,
            fps_override=args.fps,
            step_delay_ms_override=args.step_delay_ms,
            hold_final_ms_override=args.hold_final_ms,
        )
        return 0

    if args.command == "play":
        from bomber_arena.demo import run_manual_play

        run_manual_play(config=config, fps_override=args.fps)
        return 0

    if args.command == "evaluate":
        from bomber_arena.evaluator import run_comparison

        model_path = args.model or os.path.join(args.output_dir, "dqn_agent.pt")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at '{model_path}'. Train first or pass --model path."
            )
        results = run_comparison(
            config=config,
            model_path=model_path,
            output_dir=args.output_dir,
            episodes_override=args.episodes,
        )
        print("Evaluation artifacts:")
        for key, path in results.items():
            print(f"  {key}: {path}")
        return 0

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
