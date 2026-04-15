#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent

from src.pipeline import available_robot_keys, run_single_robot



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quick smoke test for the ROB803 Assignment 03 submission package.")
    parser.add_argument("--robot", type=str, default="h1", help="Robot key to validate.")
    parser.add_argument("--duration", type=float, default=1.0, help="Short validation demo duration in seconds.")
    parser.add_argument("--fps", type=int, default=8, help="Short validation demo FPS.")
    parser.add_argument(
        "--no-mujoco",
        action="store_true",
        help="Force the packaged fallback renderer instead of the optional MuJoCo renderer.",
    )
    return parser



def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    valid_robot_keys = available_robot_keys(PACKAGE_ROOT)
    if args.robot not in valid_robot_keys:
        raise SystemExit(f"Unknown robot key '{args.robot}'. Available: {valid_robot_keys}")

    metrics, demo_path = run_single_robot(
        package_root=PACKAGE_ROOT,
        robot_key=args.robot,
        duration=args.duration,
        fps=args.fps,
        prefer_mujoco=not args.no_mujoco,
    )

    out_dir = PACKAGE_ROOT / "outputs" / args.robot
    required_files = [
        demo_path,
        out_dir / "preview.png",
        out_dir / "trajectory.npz",
        out_dir / "metrics.json",
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise SystemExit("Validation failed. Missing files: " + ", ".join(missing))

    if metrics["num_frames"] <= 0:
        raise SystemExit("Validation failed: num_frames must be positive.")
    if metrics["num_controlled_joints"] <= 0:
        raise SystemExit("Validation failed: num_controlled_joints must be positive.")
    if metrics["num_effectors"] <= 0:
        raise SystemExit("Validation failed: num_effectors must be positive.")

    print("Validation successful.")
    print(f"Robot: {metrics['display_name']}")
    print(f"Backend: {metrics['backend']}")
    print(f"Frames: {metrics['num_frames']}")
    print(f"Mean task error: {metrics['mean_task_error_mm']:.3f} mm")
    print(f"Demo: {demo_path}")


if __name__ == "__main__":
    main()
