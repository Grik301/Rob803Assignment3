from __future__ import annotations

from dataclasses import dataclass
from typing import List
import time

import jax.numpy as jnp
import numpy as np

from .core import KinematicRobot
from .motion import MotionTargets


@dataclass
class SolveResult:
    backend: str
    q_traj: np.ndarray
    effector_traj: np.ndarray  # shape (T, E, 3)
    frame_errors: np.ndarray
    solve_times_ms: np.ndarray
    iterations_per_frame: np.ndarray


@dataclass
class SingleFrameSolveResult:
    backend: str
    q: np.ndarray
    effector_positions: np.ndarray  # shape (E, 3)
    rms_task_error: float
    solve_time_ms: float
    iterations: int



def _solve_single_target_core(
    robot: KinematicRobot,
    target_positions: np.ndarray,
    q_init: np.ndarray | jnp.ndarray,
    q_prev: np.ndarray | jnp.ndarray | None = None,
    *,
    max_iters: int = 28,
    tol: float = 2e-4,
    damping: float = 5e-3,
    posture_weight: float = 2e-2,
    smooth_weight: float = 6e-2,
    max_step: float = 0.28,
) -> SingleFrameSolveResult:
    robot.warmup_jax()

    q_init_np = np.asarray(q_init, dtype=float)
    target = jnp.asarray(np.asarray(target_positions, dtype=float).reshape(-1), dtype=jnp.float32)
    q = jnp.asarray(q_init_np, dtype=jnp.float32)
    q_prev_jnp = q if q_prev is None else jnp.asarray(q_prev, dtype=jnp.float32)
    q_nom = robot.nominal_q_jnp
    eye_n = jnp.eye(len(robot.control_joints), dtype=jnp.float32)

    iters_used = 0
    tic = time.perf_counter()
    for iter_idx in range(max_iters):
        current = robot._stacked_effectors_jit(q)
        err = target - current
        err_norm = float(jnp.linalg.norm(err))
        iters_used = iter_idx + 1
        if err_norm < tol:
            break

        jac = robot._stacked_jacobian_jit(q)
        hessian = jac.T @ jac + (damping + posture_weight + smooth_weight) * eye_n
        rhs = jac.T @ err + posture_weight * (q_nom - q) + smooth_weight * (q_prev_jnp - q)
        dq = jnp.linalg.solve(hessian, rhs)
        if not bool(jnp.all(jnp.isfinite(dq))):
            break
        dq = jnp.clip(dq, -max_step, max_step)
        q_candidate = robot.clip_q_jax(q + dq)
        if not bool(jnp.all(jnp.isfinite(q_candidate))):
            break
        q = q_candidate
    toc = time.perf_counter()

    current = robot._stacked_effectors_jit(q)
    q_np = np.asarray(q, dtype=float)
    current_np = np.asarray(current, dtype=float).reshape(robot.num_effectors, 3)
    if not np.all(np.isfinite(q_np)) or not np.all(np.isfinite(current_np)):
        q_np = q_init_np.copy()
        current_np = robot.effector_positions(q_np)
    per_eff_err = np.linalg.norm(np.asarray(target_positions, dtype=float) - current_np, axis=1)
    rms_eff_err = float(np.sqrt(np.mean(per_eff_err ** 2)))

    return SingleFrameSolveResult(
        backend="jax_gauss_newton",
        q=q_np,
        effector_positions=current_np,
        rms_task_error=rms_eff_err,
        solve_time_ms=1000.0 * (toc - tic),
        iterations=iters_used,
    )



def solve_single_target_jax(
    robot: KinematicRobot,
    target_positions: np.ndarray,
    q_init: np.ndarray | jnp.ndarray,
    q_prev: np.ndarray | jnp.ndarray | None = None,
    *,
    max_iters: int = 24,
    tol: float = 2e-4,
    damping: float = 5e-3,
    posture_weight: float = 2e-2,
    smooth_weight: float = 4e-2,
    max_step: float = 0.22,
) -> SingleFrameSolveResult:
    return _solve_single_target_core(
        robot=robot,
        target_positions=target_positions,
        q_init=q_init,
        q_prev=q_prev,
        max_iters=max_iters,
        tol=tol,
        damping=damping,
        posture_weight=posture_weight,
        smooth_weight=smooth_weight,
        max_step=max_step,
    )



def solve_sequence_jax(
    robot: KinematicRobot,
    motion: MotionTargets,
    max_iters: int = 28,
    tol: float = 2e-4,
    damping: float = 5e-3,
    posture_weight: float = 2e-2,
    smooth_weight: float = 6e-2,
    max_step: float = 0.28,
) -> SolveResult:
    q = robot.nominal_q.copy()
    q_prev_frame = q.copy()

    q_traj: List[np.ndarray] = []
    effector_traj: List[np.ndarray] = []
    frame_errors: List[float] = []
    solve_times_ms: List[float] = []
    iterations_per_frame: List[int] = []

    for target_positions_np in motion.target_traj:
        step_result = _solve_single_target_core(
            robot=robot,
            target_positions=target_positions_np,
            q_init=q,
            q_prev=q_prev_frame,
            max_iters=max_iters,
            tol=tol,
            damping=damping,
            posture_weight=posture_weight,
            smooth_weight=smooth_weight,
            max_step=max_step,
        )
        q_prev_frame = q.copy()
        q = step_result.q.copy()

        q_traj.append(step_result.q)
        effector_traj.append(step_result.effector_positions)
        frame_errors.append(step_result.rms_task_error)
        solve_times_ms.append(step_result.solve_time_ms)
        iterations_per_frame.append(step_result.iterations)

    return SolveResult(
        backend="jax_gauss_newton",
        q_traj=np.stack(q_traj, axis=0),
        effector_traj=np.stack(effector_traj, axis=0),
        frame_errors=np.asarray(frame_errors, dtype=float),
        solve_times_ms=np.asarray(solve_times_ms, dtype=float),
        iterations_per_frame=np.asarray(iterations_per_frame, dtype=int),
    )



def solve_sequence(robot: KinematicRobot, motion: MotionTargets) -> SolveResult:
    return solve_sequence_jax(robot=robot, motion=motion)
