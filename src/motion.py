from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import KinematicRobot


@dataclass
class MotionTargets:
    times: np.ndarray
    target_traj: np.ndarray  # shape (T, E, 3)
    neutral_targets: np.ndarray  # shape (E, 3)
    effector_names: list[str]



def _smooth_envelope(u: np.ndarray) -> np.ndarray:
    return np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 2



def _build_bimanual_targets(robot: KinematicRobot, duration: float, fps: int) -> MotionTargets:
    nframes = int(round(duration * fps))
    times = np.linspace(0.0, duration, nframes, endpoint=False)
    neutral = robot.effector_positions(robot.nominal_q)
    ref_lengths = robot.estimate_reference_lengths()
    amp = float(robot.config.get("task", {}).get("motion_scale", 0.16)) * float(np.mean(ref_lengths))

    target_traj = np.zeros((nframes, robot.num_effectors, 3), dtype=float)
    u = times / max(duration, 1e-6)
    env = _smooth_envelope(u)

    phase_left = 2.0 * np.pi * u
    phase_right = phase_left + 0.65
    left_disp = np.stack(
        [
            0.80 * amp * np.sin(phase_left),
            0.26 * amp * np.cos(phase_left),
            0.42 * amp * (0.5 - 0.5 * np.cos(phase_left)),
        ],
        axis=1,
    )
    right_disp = np.stack(
        [
            0.80 * amp * np.sin(phase_right),
            -0.26 * amp * np.cos(phase_right),
            0.42 * amp * (0.5 - 0.5 * np.cos(phase_right)),
        ],
        axis=1,
    )
    target_traj[:, 0, :] = neutral[0][None, :] + env[:, None] * left_disp
    target_traj[:, 1, :] = neutral[1][None, :] + env[:, None] * right_disp
    return MotionTargets(times=times, target_traj=target_traj, neutral_targets=neutral, effector_names=robot.effector_names)



def _build_quadruped_targets(robot: KinematicRobot, duration: float, fps: int) -> MotionTargets:
    nframes = int(round(duration * fps))
    times = np.linspace(0.0, duration, nframes, endpoint=False)
    neutral = robot.effector_positions(robot.nominal_q)
    ref_lengths = robot.estimate_reference_lengths()
    base_amp = float(robot.config.get("task", {}).get("motion_scale", 0.10)) * float(np.mean(ref_lengths))

    target_traj = np.repeat(neutral[None, :, :], nframes, axis=0)
    u = times / max(duration, 1e-6)
    env = _smooth_envelope(u)
    phase = 2.0 * np.pi * u
    phase_offsets = np.asarray([0.0, np.pi, np.pi, 0.0], dtype=float)
    side_sign = np.asarray([+1.0, -1.0, +1.0, -1.0], dtype=float)
    fore_sign = np.asarray([+1.0, +1.0, -1.0, -1.0], dtype=float)

    amp_x = 0.55 * base_amp
    amp_y = 0.18 * base_amp
    amp_z = 0.85 * base_amp

    for eff_idx in range(robot.num_effectors):
        leg_phase = phase + phase_offsets[eff_idx]
        lift = np.maximum(0.0, np.sin(leg_phase))
        dx = amp_x * np.sin(leg_phase)
        dy = amp_y * side_sign[eff_idx] * np.sin(leg_phase + 0.35)
        dz = amp_z * lift
        dx *= env
        dy *= env
        dz *= env
        # Back feet move slightly less aggressively than front feet.
        dx *= (0.92 if fore_sign[eff_idx] < 0 else 1.0)
        dz *= (0.92 if fore_sign[eff_idx] < 0 else 1.0)
        disp = np.stack([dx, dy, dz], axis=1)
        target_traj[:, eff_idx, :] = neutral[eff_idx][None, :] + disp

    return MotionTargets(times=times, target_traj=target_traj, neutral_targets=neutral, effector_names=robot.effector_names)



def build_scripted_targets(robot: KinematicRobot, duration: float, fps: int) -> MotionTargets:
    task_type = str(robot.config.get("task", {}).get("type", "bimanual_reach"))
    if task_type == "bimanual_reach":
        if robot.num_effectors != 2:
            raise ValueError(f"bimanual_reach expects exactly 2 effectors, got {robot.num_effectors}")
        return _build_bimanual_targets(robot, duration=duration, fps=fps)
    if task_type == "quadruped_trot":
        if robot.num_effectors != 4:
            raise ValueError(f"quadruped_trot expects exactly 4 effectors, got {robot.num_effectors}")
        return _build_quadruped_targets(robot, duration=duration, fps=fps)
    raise KeyError(f"Unsupported task type: {task_type}")
