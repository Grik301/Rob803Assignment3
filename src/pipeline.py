from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import json

import cv2
import imageio.v2 as imageio
import numpy as np

from .core import build_robot_from_config, load_robot_configs
from .motion import build_scripted_targets
from .solver import solve_sequence
from .rendering import render_fallback_video, try_render_mujoco_video


DEFAULT_DURATION = 4.0
DEFAULT_FPS = 12



def _write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)



def _stack_text_card(lines: List[str], width: int = 1280, height: int = 720, seconds: float = 2.0, fps: int = 24) -> List[np.ndarray]:
    nframes = int(round(seconds * fps))
    frames: List[np.ndarray] = []
    for _ in range(nframes):
        canvas = np.full((height, width, 3), 248, dtype=np.uint8)
        y = 120
        for idx, line in enumerate(lines):
            scale = 1.12 if idx == 0 else 0.78
            thickness = 2 if idx == 0 else 2
            cv2.putText(canvas, line, (60, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25), thickness, cv2.LINE_AA)
            y += 62 if idx == 0 else 44
        frames.append(canvas)
    return frames



def _read_video_frames(path: Path) -> Iterable[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()



def _open_cv_writer(path: Path, fps: int, width: int = 1280, height: int = 720) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    return writer



def _extract_midframe(video_path: Path, preview_path: Path) -> None:
    reader = imageio.get_reader(video_path)
    frame = None
    try:
        total = reader.count_frames()
        mid_idx = max(0, total // 2)
        for idx, item in enumerate(reader):
            if idx == mid_idx:
                frame = item
                break
    except Exception:
        frame = None
    finally:
        try:
            reader.close()
        except Exception:
            pass
    if frame is not None:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(preview_path, frame)



def compose_showcase_video(video_infos: List[Tuple[str, Path]], output_path: Path, fps: int = DEFAULT_FPS) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = _open_cv_writer(output_path, fps=fps)
    intro = _stack_text_card(
        [
            "ROB803 Assignment 03",
            "MuJoCo Menagerie robots + JAX inverse kinematics",
            "Local Menagerie assets supported via --menagerie-root",
            "Main robot registry: configs/robots.json",
        ],
        fps=fps,
        seconds=2.6,
    )
    for frame in intro:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    for robot_name, video_path in video_infos:
        for frame in _stack_text_card([robot_name, video_path.name], fps=fps, seconds=1.0):
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        for frame in _read_video_frames(video_path):
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()



def compose_supplementary_video(
    package_root: Path,
    robot_keys: List[str],
    output_path: Path,
    summary_metrics: Dict,
    fps: int = DEFAULT_FPS,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = _open_cv_writer(output_path, fps=fps)

    intro_lines = [
        "Supplementary run summary",
        "Main entry point: python run_assignment3.py --all",
        "Interactive viewer: python run_assignment3.py --robot h1 --viewer",
        "Toggle V/C for visual vs collision geometry in MuJoCo",
        "Bundled fallback assets are also included in third_party",
    ]
    for frame in _stack_text_card(intro_lines, fps=fps, seconds=3.0):
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    for robot_key in robot_keys:
        metrics = summary_metrics[robot_key]
        preview_path = package_root / "outputs" / robot_key / "preview.png"
        preview = imageio.imread(preview_path)
        preview = cv2.resize(preview, (960, 540))
        frames = int(round(2.5 * fps))
        for _ in range(frames):
            canvas = np.full((720, 1280, 3), 248, dtype=np.uint8)
            canvas[120:660, 290:1250] = preview
            text_lines = [
                metrics["display_name"],
                f"category: {metrics['robot_category']} | backend: {metrics['backend']}",
                f"mean task error: {metrics['mean_task_error_mm']:.2f} mm",
                f"mean solve time: {metrics['mean_solve_time_ms']:.2f} ms / frame",
                f"controlled joints: {metrics['num_controlled_joints']} | effectors: {metrics['num_effectors']}",
            ]
            y = 70
            for idx, line in enumerate(text_lines):
                cv2.putText(canvas, line, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.88 if idx == 0 else 0.72, (25, 25, 25), 2, cv2.LINE_AA)
                y += 42
            writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    outro_lines = [
        "Included files",
        "- README.md with step-by-step instructions",
        "- configs/robots.json as the robot registry",
        "- bundled Menagerie robot folders and source XMLs",
        "- per-robot MP4 demos, metrics, and trajectories",
        "- interactive viewer mode with visual/collision toggles",
    ]
    for frame in _stack_text_card(outro_lines, fps=fps, seconds=3.0):
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()



def _per_robot_metrics(robot_key: str, config: Dict, result, motion, duration: float, fps: int, chosen_root: Path, source_xml: Path, render_xml: Path) -> Dict:
    per_eff_errors = np.linalg.norm(motion.target_traj - result.effector_traj, axis=2)
    per_eff_means = {name: float(np.mean(per_eff_errors[:, idx]) * 1000.0) for idx, name in enumerate(motion.effector_names)}
    per_eff_max = {name: float(np.max(per_eff_errors[:, idx]) * 1000.0) for idx, name in enumerate(motion.effector_names)}
    return {
        "robot_key": robot_key,
        "display_name": config["display_name"],
        "robot_category": config.get("robot_category", "unknown"),
        "backend": result.backend,
        "duration_s": float(duration),
        "fps": int(fps),
        "num_frames": int(result.q_traj.shape[0]),
        "num_controlled_joints": int(result.q_traj.shape[1]),
        "num_effectors": int(result.effector_traj.shape[1]),
        "effector_names": list(motion.effector_names),
        "per_effector_mean_error_mm": per_eff_means,
        "per_effector_max_error_mm": per_eff_max,
        "mean_task_error_mm": float(np.mean(result.frame_errors) * 1000.0),
        "max_task_error_mm": float(np.max(result.frame_errors) * 1000.0),
        "mean_solve_time_ms": float(np.mean(result.solve_times_ms)),
        "max_solve_time_ms": float(np.max(result.solve_times_ms)),
        "mean_iterations": float(np.mean(result.iterations_per_frame)),
        "max_iterations": int(np.max(result.iterations_per_frame)),
        "resolved_menagerie_root": str(chosen_root),
        "source_xml": str(source_xml),
        "render_xml": str(render_xml),
    }



def run_single_robot(
    package_root: Path,
    robot_key: str,
    menagerie_root: Path | None = None,
    duration: float = DEFAULT_DURATION,
    fps: int = DEFAULT_FPS,
    prefer_mujoco: bool = True,
) -> Tuple[Dict, Path]:
    config, _, robot, source_xml, render_xml, chosen_root = build_robot_from_config(package_root, robot_key, menagerie_root=menagerie_root)
    motion = build_scripted_targets(robot, duration=duration, fps=fps)
    result = solve_sequence(robot, motion)

    robot_out_dir = package_root / "outputs" / robot_key
    robot_out_dir.mkdir(parents=True, exist_ok=True)
    demo_path = robot_out_dir / f"{robot_key}_demo.mp4"
    preview_path = robot_out_dir / "preview.png"
    trajectory_path = robot_out_dir / "trajectory.npz"
    metrics_path = robot_out_dir / "metrics.json"

    rendered = False
    if prefer_mujoco:
        rendered = try_render_mujoco_video(
            render_xml_path=render_xml,
            robot=robot,
            result=result,
            output_path=demo_path,
            width=1280,
            height=720,
            fps=fps,
        )
    if not rendered:
        render_fallback_video(
            robot=robot,
            motion=motion,
            result=result,
            output_path=demo_path,
            preview_path=preview_path,
            width=1280,
            height=720,
            fps=fps,
        )
    else:
        _extract_midframe(demo_path, preview_path)

    np.savez(
        trajectory_path,
        q_traj=result.q_traj,
        effector_traj=result.effector_traj,
        frame_errors=result.frame_errors,
        solve_times_ms=result.solve_times_ms,
        iterations_per_frame=result.iterations_per_frame,
        target_traj=motion.target_traj,
        neutral_targets=motion.neutral_targets,
        effector_names=np.asarray(motion.effector_names),
        times=motion.times,
    )
    metrics = _per_robot_metrics(robot_key, config, result, motion, duration, fps, chosen_root, source_xml, render_xml)
    _write_json(metrics_path, metrics)
    return metrics, demo_path



def run_all(
    package_root: Path,
    robot_keys: List[str],
    menagerie_root: Path | None = None,
    duration: float = DEFAULT_DURATION,
    fps: int = DEFAULT_FPS,
    prefer_mujoco: bool = True,
) -> Dict:
    outputs_dir = package_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    summary_metrics: Dict[str, Dict] = {}
    video_infos: List[Tuple[str, Path]] = []
    for robot_key in robot_keys:
        metrics, video_path = run_single_robot(
            package_root=package_root,
            robot_key=robot_key,
            menagerie_root=menagerie_root,
            duration=duration,
            fps=fps,
            prefer_mujoco=prefer_mujoco,
        )
        summary_metrics[robot_key] = metrics
        video_infos.append((metrics["display_name"], video_path))

    showcase_path = outputs_dir / "assignment3_showcase.mp4"
    supplementary_path = outputs_dir / "assignment3_supplementary_run.mp4"
    summary_metrics_path = outputs_dir / "summary_metrics.json"

    compose_showcase_video(video_infos, showcase_path, fps=fps)
    compose_supplementary_video(package_root, robot_keys, supplementary_path, summary_metrics, fps=fps)
    _write_json(summary_metrics_path, summary_metrics)
    return {
        "summary_metrics": summary_metrics,
        "showcase_path": showcase_path,
        "supplementary_path": supplementary_path,
        "summary_metrics_path": summary_metrics_path,
    }



def available_robot_keys(package_root: Path) -> List[str]:
    config_path = package_root / "configs" / "robots.json"
    return sorted(load_robot_configs(config_path).keys())
