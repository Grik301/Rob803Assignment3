from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np

from .core import KinematicRobot
from .motion import MotionTargets
from .solver import SolveResult


GROUND_COLOR = (220, 220, 225)
TEXT_COLOR = (30, 30, 30)
TARGET_COLOR = (55, 195, 70)
TARGET_LINK_COLOR = (120, 170, 120)
CENTER_COLOR = (115, 115, 115)
COLLISION_COLOR = (95, 225, 120)
COLOR_MAP = {
    "left": (75, 120, 230),
    "right": (235, 105, 75),
    "fl": (75, 170, 230),
    "fr": (230, 140, 75),
    "rl": (90, 180, 110),
    "rr": (180, 90, 190),
}



def _open_cv_writer(path: Path, fps: int, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    return writer



def _camera_vectors(azimuth_deg: float, elevation_deg: float, distance: float, lookat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    az = np.deg2rad(float(azimuth_deg))
    el = np.deg2rad(float(elevation_deg))
    cam_pos = lookat + distance * np.asarray(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=float
    )
    forward = lookat - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.asarray([0.0, 0.0, 1.0], dtype=float)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.asarray([1.0, 0.0, 0.0], dtype=float)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)
    return cam_pos, forward, right, up



def _focal_px(width: int) -> float:
    return 860.0 * (float(width) / 1280.0)



def _project_points(points: np.ndarray, width: int, height: int, cam_cfg: Dict) -> np.ndarray:
    lookat = np.asarray(cam_cfg["lookat"], dtype=float)
    cam_pos, forward, right, up = _camera_vectors(
        azimuth_deg=cam_cfg["azimuth_deg"],
        elevation_deg=cam_cfg["elevation_deg"],
        distance=cam_cfg["distance"],
        lookat=lookat,
    )
    rel = points - cam_pos[None, :]
    x_cam = rel @ right
    y_cam = rel @ up
    z_cam = rel @ forward
    z_cam = np.maximum(z_cam, 0.1)
    focal = _focal_px(width)
    cx, cy = width * 0.53, height * 0.60
    x_img = cx + focal * x_cam / z_cam
    y_img = cy - focal * y_cam / z_cam
    return np.stack([x_img, y_img, z_cam], axis=1)



def _radius_px(radius_world: float, z_depth: float, width: int) -> int:
    focal = _focal_px(width)
    px = focal * float(radius_world) / max(float(z_depth), 0.1)
    return max(2, int(round(px)))



def _color_for_label(label: str) -> Tuple[int, int, int]:
    lower = label.lower()
    if "left" in lower:
        return COLOR_MAP["left"]
    if "right" in lower:
        return COLOR_MAP["right"]
    if lower.startswith("fl") or "_fl" in lower:
        return COLOR_MAP["fl"]
    if lower.startswith("fr") or "_fr" in lower:
        return COLOR_MAP["fr"]
    if lower.startswith("rl") or "_rl" in lower:
        return COLOR_MAP["rl"]
    if lower.startswith("rr") or "_rr" in lower:
        return COLOR_MAP["rr"]
    return CENTER_COLOR



def _draw_capsule(layer: np.ndarray, p0: np.ndarray, p1: np.ndarray, radius_px: int, color: Tuple[int, int, int]) -> None:
    p0_xy = (int(round(p0[0])), int(round(p0[1])))
    p1_xy = (int(round(p1[0])), int(round(p1[1])))
    thickness = max(2, int(round(2.0 * radius_px)))
    cv2.line(layer, p0_xy, p1_xy, color, thickness, cv2.LINE_AA)
    cv2.circle(layer, p0_xy, radius_px, color, -1, cv2.LINE_AA)
    cv2.circle(layer, p1_xy, radius_px, color, -1, cv2.LINE_AA)



def render_fallback_video(
    robot: KinematicRobot,
    motion: MotionTargets,
    result: SolveResult,
    output_path: Path,
    preview_path: Optional[Path] = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
) -> None:
    edges = robot.skeleton_edges()
    writer = _open_cv_writer(output_path, fps=fps, width=width, height=height)

    preview_frame = None
    frame_count = result.q_traj.shape[0]
    body_specs = robot.source.bodies

    for frame_idx, q in enumerate(result.q_traj):
        poses = robot.forward_kinematics(q)
        body_names = list(poses.keys())
        points_world = np.stack([poses[name].origin_world for name in body_names], axis=0)
        proj = _project_points(points_world, width, height, robot.config["camera"])
        body_to_proj = {body_names[i]: proj[i] for i in range(len(body_names))}

        canvas = np.full((height, width, 3), 248, dtype=np.uint8)
        ground_y = int(height * 0.84)
        cv2.line(canvas, (0, ground_y), (width, ground_y), GROUND_COLOR, 2, cv2.LINE_AA)

        # Collision geometry layer: PyRoKi-style approximate capsules around links.
        collision_layer = canvas.copy()
        sorted_edges = []
        for parent, child in edges:
            p = body_to_proj[parent]
            c = body_to_proj[child]
            depth = float(0.5 * (p[2] + c[2]))
            sorted_edges.append((depth, parent, child, p, c))
        sorted_edges.sort(reverse=True, key=lambda item: item[0])

        for _, parent, child, p, c in sorted_edges:
            body = body_specs[child]
            radius_world = float(np.clip(body.local_radius * 1.15, 0.015, 0.055))
            radius_px = _radius_px(radius_world, 0.5 * (p[2] + c[2]), width)
            _draw_capsule(collision_layer, p, c, radius_px, COLLISION_COLOR)

        for body_name, p in body_to_proj.items():
            radius_world = float(np.clip(body_specs[body_name].local_radius, 0.012, 0.045))
            radius_px = _radius_px(radius_world, p[2], width)
            cv2.circle(
                collision_layer,
                (int(round(p[0])), int(round(p[1]))),
                radius_px,
                COLLISION_COLOR,
                -1,
                cv2.LINE_AA,
            )

        canvas = cv2.addWeighted(collision_layer, 0.28, canvas, 0.72, 0.0)

        # Visual geometry layer: colored link capsules and joint markers.
        for _, parent, child, p, c in sorted_edges:
            color = _color_for_label(parent + " " + child)
            radius_world = float(np.clip(body_specs[child].local_radius * 0.75, 0.012, 0.035))
            radius_px = _radius_px(radius_world, 0.5 * (p[2] + c[2]), width)
            _draw_capsule(canvas, p, c, radius_px, color)

        for body_name, p in body_to_proj.items():
            color = _color_for_label(body_name)
            joint_radius = max(3, _radius_px(max(0.008, body_specs[body_name].local_radius * 0.42), p[2], width))
            cv2.circle(canvas, (int(round(p[0])), int(round(p[1]))), joint_radius, color, -1, cv2.LINE_AA)

        target_proj = _project_points(motion.target_traj[frame_idx], width, height, robot.config["camera"])
        eff_proj = _project_points(result.effector_traj[frame_idx], width, height, robot.config["camera"])
        for eff_idx, eff_name in enumerate(robot.effector_names):
            color = _color_for_label(eff_name)
            target_p = target_proj[eff_idx]
            current_p = eff_proj[eff_idx]
            cv2.line(
                canvas,
                (int(round(current_p[0])), int(round(current_p[1]))),
                (int(round(target_p[0])), int(round(target_p[1]))),
                TARGET_LINK_COLOR,
                2,
                cv2.LINE_AA,
            )
            cv2.circle(canvas, (int(round(target_p[0])), int(round(target_p[1]))), 12, TARGET_COLOR, 2, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(current_p[0])), int(round(current_p[1]))), 8, color, -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                eff_name,
                (int(round(current_p[0])) + 10, int(round(current_p[1])) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )

        cv2.putText(canvas, robot.source.display_name, (40, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.05, TEXT_COLOR, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Backend: {result.backend}", (40, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.78, TEXT_COLOR, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"Frame {frame_idx + 1:03d}/{frame_count:03d} | RMS task error {result.frame_errors[frame_idx] * 1000.0:.2f} mm",
            (40, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.73,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Solid colored capsules = link geometry | translucent green capsules = collision geometry",
            (40, 666),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )
        if robot.config.get("robot_category") == "humanoid":
            legend = "Filled dots = hands, green rings = IK targets"
        else:
            legend = "Filled dots = feet, green rings = IK targets"
        cv2.putText(canvas, legend, (40, 698), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TEXT_COLOR, 2, cv2.LINE_AA)

        if frame_idx == frame_count // 2:
            preview_frame = canvas.copy()
        writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    writer.release()
    if preview_path is not None and preview_frame is not None:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(preview_path, preview_frame)



def _tint_collision_geoms(model) -> None:
    if not hasattr(model, "geom_group") or not hasattr(model, "geom_rgba"):
        return
    geom_groups = np.asarray(model.geom_group, dtype=int)
    for geom_id, group in enumerate(geom_groups):
        if group == 3:
            model.geom_rgba[geom_id] = np.asarray([0.15, 0.90, 0.28, 0.30], dtype=float)



def try_render_mujoco_video(
    render_xml_path: Path,
    robot: KinematicRobot,
    result: SolveResult,
    output_path: Path,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
) -> bool:
    try:
        import mujoco  # type: ignore
    except Exception:
        return False

    try:
        model = mujoco.MjModel.from_xml_path(str(render_xml_path))
        data = mujoco.MjData(model)
        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in robot.control_joints]
        if any(jid < 0 for jid in joint_ids):
            return False
        qpos_indices = [int(model.jnt_qposadr[jid]) for jid in joint_ids]

        if model.nkey > 0:
            qpos0 = np.asarray(model.key_qpos[0], dtype=float).copy()
        else:
            qpos0 = np.asarray(model.qpos0, dtype=float).copy()

        if hasattr(model, "geom_rgba"):
            _tint_collision_geoms(model)

        ctx = mujoco.GLContext(width, height)
        ctx.make_current()
        renderer = mujoco.Renderer(model, height=height, width=width)
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, camera)
        camera.azimuth = float(robot.config["camera"]["azimuth_deg"])
        camera.elevation = float(robot.config["camera"]["elevation_deg"])
        camera.distance = float(robot.config["camera"]["distance"])
        camera.lookat[:] = np.asarray(robot.config["camera"]["lookat"], dtype=float)

        writer = _open_cv_writer(output_path, fps=fps, width=width, height=height)
        for q in result.q_traj:
            data.qpos[:] = qpos0
            for idx, qpos_idx in enumerate(qpos_indices):
                data.qpos[qpos_idx] = float(q[idx])
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            pixels = renderer.render()
            writer.write(cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
        writer.release()
        try:
            renderer.close()
        except Exception:
            pass
        try:
            ctx.free()
        except Exception:
            pass
        return True
    except Exception:
        return False
