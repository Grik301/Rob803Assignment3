from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Optional, Sequence

import cv2
import numpy as np

from .core import build_robot_from_config
from .solver import solve_single_target_jax


VISUAL_GROUP = 2
COLLISION_GROUP = 3
VISUAL_GEOM_RGBA = np.asarray([0.18, 0.78, 0.28, 1.0], dtype=float)
COLLISION_GEOM_RGBA = np.asarray([0.15, 0.90, 0.28, 0.32], dtype=float)


@dataclass
class ViewerState:
    target_positions: np.ndarray
    selected_effector: int
    target_step: float
    show_visual: bool = True
    show_collision: bool = False
    show_targets: bool = True
    pending_reset: bool = False
    pending_record_toggle: bool = False


@dataclass
class RecordingConfig:
    enabled_on_launch: bool = False
    output_path: Path | None = None
    fps: int = 20
    width: int = 640
    height: int = 360


def _safe_chr(keycode: int) -> Optional[str]:
    try:
        if 0 <= int(keycode) <= 255:
            return chr(int(keycode)).lower()
    except Exception:
        return None
    return None



def _effector_rgba(eff_name: str, selected: bool) -> np.ndarray:
    lower = eff_name.lower()
    if "left" in lower:
        rgba = np.array([0.25, 0.45, 0.95, 0.90], dtype=float)
    elif "right" in lower:
        rgba = np.array([0.95, 0.45, 0.20, 0.90], dtype=float)
    elif lower.startswith("fl"):
        rgba = np.array([0.25, 0.70, 0.95, 0.90], dtype=float)
    elif lower.startswith("fr"):
        rgba = np.array([0.95, 0.65, 0.25, 0.90], dtype=float)
    elif lower.startswith("rl"):
        rgba = np.array([0.30, 0.80, 0.40, 0.90], dtype=float)
    elif lower.startswith("rr"):
        rgba = np.array([0.75, 0.40, 0.90, 0.90], dtype=float)
    else:
        rgba = np.array([0.80, 0.80, 0.20, 0.90], dtype=float)
    if selected:
        rgba[:3] = np.clip(rgba[:3] * 1.05 + 0.12, 0.0, 1.0)
        rgba[3] = 0.98
    return rgba



def _robot_control_label(robot_category: str) -> str:
    if robot_category == "humanoid":
        return "Humanoid hand-target control"
    return "Go robot foot-target control"



def _select_key_label(num_effectors: int) -> str:
    if num_effectors <= 1:
        return "1"
    return f"1-{num_effectors}"


def _bimanual_hand_indices(effector_names: Sequence[str], robot_category: str) -> tuple[int | None, int | None]:
    if robot_category != "humanoid":
        return None, None
    left_idx = next((idx for idx, name in enumerate(effector_names) if "left" in name.lower()), None)
    right_idx = next((idx for idx, name in enumerate(effector_names) if "right" in name.lower()), None)
    return left_idx, right_idx


def _movement_keymap(effector_names: Sequence[str], robot_category: str) -> dict[str, tuple[int, np.ndarray]]:
    left_idx, right_idx = _bimanual_hand_indices(effector_names, robot_category)
    if left_idx is not None and right_idx is not None:
        return {
            "w": (left_idx, np.asarray([+1.0, 0.0, 0.0], dtype=float)),
            "s": (left_idx, np.asarray([-1.0, 0.0, 0.0], dtype=float)),
            "a": (left_idx, np.asarray([0.0, +1.0, 0.0], dtype=float)),
            "d": (left_idx, np.asarray([0.0, -1.0, 0.0], dtype=float)),
            "r": (left_idx, np.asarray([0.0, 0.0, +1.0], dtype=float)),
            "f": (left_idx, np.asarray([0.0, 0.0, -1.0], dtype=float)),
            "i": (right_idx, np.asarray([+1.0, 0.0, 0.0], dtype=float)),
            "k": (right_idx, np.asarray([-1.0, 0.0, 0.0], dtype=float)),
            "j": (right_idx, np.asarray([0.0, +1.0, 0.0], dtype=float)),
            "l": (right_idx, np.asarray([0.0, -1.0, 0.0], dtype=float)),
            "u": (right_idx, np.asarray([0.0, 0.0, +1.0], dtype=float)),
            "o": (right_idx, np.asarray([0.0, 0.0, -1.0], dtype=float)),
        }
    return {}


def _movement_overlay_labels(effector_names: Sequence[str], robot_category: str) -> tuple[str, str, str]:
    left_idx, right_idx = _bimanual_hand_indices(effector_names, robot_category)
    if left_idx is not None and right_idx is not None:
        return "W/S | I/K", "A/D | J/L", "R/F | U/O"
    return "W / S", "A / D", "R / F"



def _print_controls(effector_names: Sequence[str], robot_category: str) -> None:
    printable = ", ".join(f"{idx + 1}:{name}" for idx, name in enumerate(effector_names))
    select_label = _select_key_label(len(effector_names))
    left_idx, right_idx = _bimanual_hand_indices(effector_names, robot_category)
    print("\nInteractive MuJoCo IK viewer")
    print(f"Mode: {_robot_control_label(robot_category)}")
    print("Effectors:", printable)
    print("Controls:")
    print(f"  {select_label:<4}: select active effector")
    if left_idx is not None and right_idx is not None:
        print(f"  W/S : move {effector_names[left_idx]} target along +X / -X")
        print(f"  A/D : move {effector_names[left_idx]} target along +Y / -Y")
        print(f"  R/F : move {effector_names[left_idx]} target along +Z / -Z")
        print(f"  I/K : move {effector_names[right_idx]} target along +X / -X")
        print(f"  J/L : move {effector_names[right_idx]} target along +Y / -Y")
        print(f"  U/O : move {effector_names[right_idx]} target along +Z / -Z")
    else:
        print("  W/S : move active effector target along +X / -X")
        print("  A/D : move active effector target along +Y / -Y")
        print("  R/F : move active effector target along +Z / -Z")
    print("  [/] : cycle active effector")
    print("  -/= : decrease / increase target step size")
    print("  V   : toggle visual geometry (MuJoCo geom group 2)")
    print("  C   : toggle collision geometry (MuJoCo geom group 3)")
    print("  T   : toggle target markers")
    print("  N   : reset to nominal pose and neutral targets")
    print("  P   : start / stop viewer MP4 recording")
    print()



def _joint_qpos_indices(mujoco, model, joint_names: Sequence[str]) -> list[int]:
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
    if any(jid < 0 for jid in joint_ids):
        missing = [name for name, jid in zip(joint_names, joint_ids) if jid < 0]
        raise KeyError(f"The render model is missing these joints: {missing}")
    return [int(model.jnt_qposadr[jid]) for jid in joint_ids]



def _apply_geom_visibility(model, original_rgba: np.ndarray, *, show_visual: bool, show_collision: bool) -> None:
    model.geom_rgba[:] = original_rgba
    if not hasattr(model, "geom_group"):
        return

    geom_groups = np.asarray(model.geom_group, dtype=int)
    for geom_id, group in enumerate(geom_groups):
        if group == VISUAL_GROUP:
            rgba = VISUAL_GEOM_RGBA.copy()
            rgba[3] = float(original_rgba[geom_id, 3]) if show_visual else 0.0
            model.geom_rgba[geom_id] = rgba
        elif group == COLLISION_GROUP:
            if show_collision:
                model.geom_rgba[geom_id] = COLLISION_GEOM_RGBA
            else:
                rgba = np.asarray(original_rgba[geom_id], dtype=float).copy()
                rgba[3] = 0.0
                model.geom_rgba[geom_id] = rgba



def _draw_target_markers(
    mujoco,
    viewer,
    effector_names: Sequence[str],
    target_positions: np.ndarray,
    current_positions: np.ndarray,
    selected_effector: int,
    show_targets: bool,
) -> None:
    viewer.user_scn.ngeom = 0
    if not show_targets or len(effector_names) == 0:
        return

    eff_idx = int(np.clip(selected_effector, 0, len(effector_names) - 1))
    if eff_idx >= len(target_positions) or eff_idx >= len(current_positions):
        return

    eye3 = np.eye(3, dtype=float).reshape(-1)
    geom_idx = 0
    if len(viewer.user_scn.geoms) < 2:
        return

    eff_name = effector_names[eff_idx]
    current_rgba = np.asarray([1.0, 1.0, 1.0, 0.72], dtype=float)
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[geom_idx],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.asarray([0.015, 0.0, 0.0], dtype=float),
        pos=np.asarray(current_positions[eff_idx], dtype=float),
        mat=eye3,
        rgba=current_rgba,
    )
    geom_idx += 1

    target_rgba = _effector_rgba(eff_name, selected=True)
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[geom_idx],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.asarray([0.030, 0.0, 0.0], dtype=float),
        pos=np.asarray(target_positions[eff_idx], dtype=float),
        mat=eye3,
        rgba=target_rgba,
    )
    geom_idx += 1

    viewer.user_scn.ngeom = geom_idx



def _open_cv_writer(path: Path, fps: int, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    return writer



def _recording_filename_stamp() -> str:
    now = time.time()
    millis = int((now - int(now)) * 1000.0)
    return time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{millis:03d}"



def _draw_text_block(frame_bgr: np.ndarray, lines: Sequence[str], origin: tuple[int, int]) -> None:
    if not lines:
        return

    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.58
    thickness = 2
    line_height = 28
    pad = 12

    widths = []
    for line in lines:
        (w, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
        widths.append(w)
    block_width = max(widths) + 2 * pad if widths else 2 * pad
    block_height = line_height * len(lines) + 2 * pad

    overlay = frame_bgr.copy()
    top_left = (x - pad, y - pad - 18)
    bottom_right = (x - pad + block_width, y - pad - 18 + block_height)
    cv2.rectangle(overlay, top_left, bottom_right, (22, 22, 22), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.64, frame_bgr, 0.36, 0.0, frame_bgr)

    cursor_y = y
    for line in lines:
        cv2.putText(frame_bgr, line, (x, cursor_y), font, font_scale, (244, 244, 244), thickness, cv2.LINE_AA)
        cursor_y += line_height



def _annotate_recorded_frame(
    frame_bgr: np.ndarray,
    *,
    display_name: str,
    robot_category: str,
    effector_names: Sequence[str],
    state: ViewerState,
    rms_task_error_mm: float,
    record_name: str,
    frame_index: int,
) -> None:
    active_name = effector_names[state.selected_effector]
    control_hint = _robot_control_label(robot_category)
    control_shortcuts = _select_key_label(len(effector_names))
    move_x, move_y, move_z = _movement_overlay_labels(effector_names, robot_category)
    lines = [
        f"{display_name} interactive viewer recording",
        f"{control_hint} | active: {active_name} | target step: {state.target_step:.3f} m",
        f"task error: {rms_task_error_mm:.2f} mm | recording: {record_name} | frame: {frame_index:05d}",
        f"keys: {control_shortcuts} select, [ ] cycle, X {move_x}, Y {move_y}, Z {move_z}, V/C/T, N, P",
    ]
    _draw_text_block(frame_bgr, lines, origin=(26, 46))


class ViewerRecorder:
    def __init__(
        self,
        mujoco,
        model,
        *,
        package_root: Path,
        robot_key: str,
        display_name: str,
        config: RecordingConfig,
    ) -> None:
        self._mujoco = mujoco
        self._model = model
        self._package_root = package_root
        self._robot_key = robot_key
        self._display_name = display_name
        self._config = config
        self.output_path: Path | None = None
        self.writer: cv2.VideoWriter | None = None
        self.renderer = None
        self.active = False
        self.frames_written = 0
        self._next_capture_time = 0.0

    def _default_output_path(self) -> Path:
        output_dir = self._package_root / "outputs" / self._robot_key
        filename = f"{self._robot_key}_viewer_recording_{_recording_filename_stamp()}.mp4"
        return output_dir / filename

    def start(self) -> Path:
        if self.active and self.output_path is not None:
            return self.output_path

        self.output_path = self._config.output_path or self._default_output_path()
        self.writer = _open_cv_writer(
            self.output_path,
            fps=self._config.fps,
            width=self._config.width,
            height=self._config.height,
        )
        try:
            self.renderer = self._mujoco.Renderer(
                self._model,
                height=self._config.height,
                width=self._config.width,
            )
        except Exception:
            try:
                self.writer.release()
            except Exception:
                pass
            self.writer = None
            raise

        self.frames_written = 0
        self._next_capture_time = time.perf_counter()
        self.active = True
        return self.output_path

    def stop(self) -> Path | None:
        path = self.output_path
        if self.writer is not None:
            try:
                self.writer.release()
            except Exception:
                pass
        self.writer = None
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
        self.renderer = None
        self.active = False
        self.output_path = None
        self._next_capture_time = 0.0
        return path

    def maybe_record_frame(
        self,
        *,
        data,
        viewer,
        state: ViewerState,
        effector_names: Sequence[str],
        robot_category: str,
        rms_task_error_mm: float,
    ) -> None:
        if not self.active or self.writer is None or self.renderer is None or self.output_path is None:
            return

        now = time.perf_counter()
        if self.frames_written > 0 and now < self._next_capture_time:
            return

        with viewer.lock():
            self.renderer.update_scene(data, camera=viewer.cam, scene_option=viewer.opt)
        pixels_rgb = self.renderer.render()
        frame_bgr = cv2.cvtColor(pixels_rgb, cv2.COLOR_RGB2BGR)
        _annotate_recorded_frame(
            frame_bgr,
            display_name=self._display_name,
            robot_category=robot_category,
            effector_names=effector_names,
            state=state,
            rms_task_error_mm=rms_task_error_mm,
            record_name=self.output_path.name,
            frame_index=self.frames_written + 1,
        )
        self.writer.write(frame_bgr)
        self.frames_written += 1
        self._next_capture_time = now + (1.0 / max(int(self._config.fps), 1))



def _recording_status_text(recorder: ViewerRecorder | None) -> str:
    if recorder is None or not recorder.active or recorder.output_path is None:
        return "off (press P)"
    return f"ON -> {recorder.output_path.name}"



def _update_viewer_text_overlay(
    mujoco,
    viewer,
    *,
    config,
    robot,
    state: ViewerState,
    recorder: ViewerRecorder | None,
    rms_task_error_mm: float,
) -> None:
    if not hasattr(viewer, "set_texts"):
        return

    font = mujoco.mjtFontScale.mjFONTSCALE_150
    active_name = robot.effector_names[state.selected_effector]
    select_label = _select_key_label(robot.num_effectors)
    move_x, move_y, move_z = _movement_overlay_labels(robot.effector_names, config.get("robot_category", "unknown"))
    status_left = "\n".join(
        [
            "Robot",
            "Mode",
            "Active effector",
            "Step size",
            "Task error",
            "Recording",
        ]
    )
    status_right = "\n".join(
        [
            str(config["display_name"]),
            _robot_control_label(config.get("robot_category", "unknown")),
            active_name,
            f"{state.target_step:.3f} m",
            f"{rms_task_error_mm:.2f} mm",
            _recording_status_text(recorder),
        ]
    )
    controls_left = "\n".join(
        [
            "Select",
            "Cycle",
            "Move X",
            "Move Y",
            "Move Z",
            "Step +/-",
            "Display",
            "Reset",
            "Record MP4",
        ]
    )
    controls_right = "\n".join(
        [
            select_label,
            "[ / ]",
            move_x,
            move_y,
            move_z,
            "- / =",
            "V / C / T",
            "N",
            "P",
        ]
    )

    viewer.set_texts(
        [
            (font, mujoco.mjtGridPos.mjGRID_TOPLEFT, status_left, status_right),
            (font, mujoco.mjtGridPos.mjGRID_TOPRIGHT, controls_left, controls_right),
        ]
    )



def launch_interactive_viewer(
    package_root: Path,
    robot_key: str,
    menagerie_root: Path | None = None,
    target_step: float = 0.01,
    *,
    record_viewer: bool = False,
    record_path: Path | None = None,
    record_fps: int = 20,
    record_width: int = 640,
    record_height: int = 360,
) -> None:
    try:
        import mujoco  # type: ignore
        import mujoco.viewer  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError(
            "Interactive viewer mode requires the 'mujoco' Python package and a desktop OpenGL environment."
        ) from exc

    if record_fps <= 0:
        raise RuntimeError("record_fps must be positive.")
    if record_width <= 0 or record_height <= 0:
        raise RuntimeError("record_width and record_height must be positive.")

    config, _, robot, _, render_xml, chosen_root = build_robot_from_config(
        package_root=package_root,
        robot_key=robot_key,
        menagerie_root=menagerie_root,
    )
    model = mujoco.MjModel.from_xml_path(str(render_xml))
    data = mujoco.MjData(model)
    qpos_indices = _joint_qpos_indices(mujoco, model, robot.control_joints)

    if model.nkey > 0:
        qpos_base = np.asarray(model.key_qpos[0], dtype=float).copy()
    else:
        qpos_base = np.asarray(model.qpos0, dtype=float).copy()

    current_q = robot.nominal_q.copy()
    previous_q = current_q.copy()
    neutral_targets = robot.effector_positions(current_q)
    last_valid_targets = neutral_targets.copy()
    state = ViewerState(
        target_positions=neutral_targets.copy(),
        selected_effector=0,
        target_step=float(target_step),
        show_visual=True,
        show_collision=False,
        show_targets=True,
    )
    record_cfg = RecordingConfig(
        enabled_on_launch=bool(record_viewer),
        output_path=record_path,
        fps=int(record_fps),
        width=int(record_width),
        height=int(record_height),
    )
    movement_keymap = _movement_keymap(robot.effector_names, config.get("robot_category", "unknown"))

    print("Warming up JAX IK...")
    robot.warmup_jax()
    print("JAX IK ready.")

    original_rgba = np.asarray(model.geom_rgba, dtype=float).copy()
    recorder: ViewerRecorder | None = None
    state_lock = threading.Lock()

    def _snapshot_state() -> ViewerState:
        with state_lock:
            return ViewerState(
                target_positions=np.asarray(state.target_positions, dtype=float).copy(),
                selected_effector=int(state.selected_effector),
                target_step=float(state.target_step),
                show_visual=bool(state.show_visual),
                show_collision=bool(state.show_collision),
                show_targets=bool(state.show_targets),
                pending_reset=bool(state.pending_reset),
                pending_record_toggle=bool(state.pending_record_toggle),
            )

    def _sync_pose(q: np.ndarray) -> None:
        if not np.all(np.isfinite(q)):
            raise RuntimeError("Refusing to send non-finite joint values to MuJoCo.")
        data.qpos[:] = qpos_base
        for joint_idx, qpos_idx in enumerate(qpos_indices):
            data.qpos[qpos_idx] = float(q[joint_idx])
        mujoco.mj_forward(model, data)

    def _start_recording() -> None:
        nonlocal recorder
        recorder = ViewerRecorder(
            mujoco,
            model,
            package_root=package_root,
            robot_key=robot_key,
            display_name=str(config["display_name"]),
            config=record_cfg,
        )
        out_path = recorder.start()
        print(f"Viewer recording started: {out_path}")

    def _stop_recording() -> None:
        nonlocal recorder
        if recorder is None:
            return
        frames = recorder.frames_written
        out_path = recorder.stop()
        if out_path is not None:
            print(f"Viewer recording saved: {out_path} ({frames} frames)")
        recorder = None

    def key_callback(keycode: int) -> None:
        key = _safe_chr(keycode)
        if key is None:
            return

        target_effector = None
        manual_delta = None
        with state_lock:
            if key.isdigit():
                chosen = int(key) - 1
                if 0 <= chosen < robot.num_effectors:
                    state.selected_effector = chosen
                    print(f"Active effector: {robot.effector_names[state.selected_effector]}")
                return
            if key == "[":
                state.selected_effector = (state.selected_effector - 1) % robot.num_effectors
                print(f"Active effector: {robot.effector_names[state.selected_effector]}")
                return
            if key == "]":
                state.selected_effector = (state.selected_effector + 1) % robot.num_effectors
                print(f"Active effector: {robot.effector_names[state.selected_effector]}")
                return
            if key == "v":
                state.show_visual = not state.show_visual
                print(f"Visual geometry: {'on' if state.show_visual else 'off'}")
                return
            if key == "c":
                state.show_collision = not state.show_collision
                print(f"Collision geometry: {'on' if state.show_collision else 'off'}")
                return
            if key == "t":
                state.show_targets = not state.show_targets
                print(f"Target markers: {'on' if state.show_targets else 'off'}")
                return
            if key == "n":
                state.pending_reset = True
                print("Reset pose and targets.")
                return
            if key == "p":
                state.pending_record_toggle = True
                return
            if key == "-":
                state.target_step = max(0.005, state.target_step - 0.005)
                print(f"Target step size: {state.target_step:.3f} m")
                return
            if key in {"=", "+"}:
                state.target_step = min(0.15, state.target_step + 0.005)
                print(f"Target step size: {state.target_step:.3f} m")
                return

            move = movement_keymap.get(key)
            if move is not None:
                target_effector, manual_delta = move
            elif key == "w":
                target_effector = state.selected_effector
                manual_delta = np.asarray([+1.0, 0.0, 0.0], dtype=float)
            elif key == "s":
                target_effector = state.selected_effector
                manual_delta = np.asarray([-1.0, 0.0, 0.0], dtype=float)
            elif key == "a":
                target_effector = state.selected_effector
                manual_delta = np.asarray([0.0, +1.0, 0.0], dtype=float)
            elif key == "d":
                target_effector = state.selected_effector
                manual_delta = np.asarray([0.0, -1.0, 0.0], dtype=float)
            elif key == "r":
                target_effector = state.selected_effector
                manual_delta = np.asarray([0.0, 0.0, +1.0], dtype=float)
            elif key == "f":
                target_effector = state.selected_effector
                manual_delta = np.asarray([0.0, 0.0, -1.0], dtype=float)

            if manual_delta is not None and target_effector is not None:
                state.selected_effector = int(target_effector)
                state.target_positions[target_effector] += state.target_step * manual_delta
                active_name = robot.effector_names[target_effector]
                pos = state.target_positions[target_effector]
                print(f"{active_name} target -> [{pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f}] m")

    _sync_pose(current_q)
    _print_controls(robot.effector_names, config.get("robot_category", "unknown"))
    print(f"Robot: {config['display_name']}")
    print(f"Resolved menagerie root: {chosen_root}")
    print(f"Render XML: {render_xml}\n")

    with mujoco.viewer.launch_passive(
        model,
        data,
        key_callback=key_callback,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        state_snapshot = _snapshot_state()
        with viewer.lock():
            viewer.cam.azimuth = float(config["camera"]["azimuth_deg"])
            viewer.cam.elevation = float(config["camera"]["elevation_deg"])
            viewer.cam.distance = float(config["camera"]["distance"])
            viewer.cam.lookat[:] = np.asarray(config["camera"]["lookat"], dtype=float)
            _apply_geom_visibility(
                model,
                original_rgba,
                show_visual=state_snapshot.show_visual,
                show_collision=state_snapshot.show_collision,
            )
            if hasattr(viewer.opt, "geomgroup"):
                viewer.opt.geomgroup[VISUAL_GROUP] = int(state_snapshot.show_visual)
                viewer.opt.geomgroup[COLLISION_GROUP] = int(state_snapshot.show_collision)
            _draw_target_markers(
                mujoco,
                viewer,
                robot.effector_names,
                state_snapshot.target_positions,
                neutral_targets,
                state_snapshot.selected_effector,
                state_snapshot.show_targets,
            )
            _update_viewer_text_overlay(
                mujoco,
                viewer,
                config=config,
                robot=robot,
                state=state_snapshot,
                recorder=recorder,
                rms_task_error_mm=0.0,
            )
        viewer.sync(state_only=False)

        if record_cfg.enabled_on_launch:
            try:
                _start_recording()
            except Exception as exc:
                recorder = None
                print(f"Could not start viewer recording: {exc}")

        last_status_print = 0.0
        try:
            while viewer.is_running():
                tic = time.perf_counter()
                state_snapshot = _snapshot_state()
                if state_snapshot.pending_record_toggle:
                    with state_lock:
                        state.pending_record_toggle = False
                    try:
                        if recorder is None or not recorder.active:
                            _start_recording()
                        else:
                            _stop_recording()
                    except Exception as exc:
                        recorder = None
                        print(f"Could not toggle viewer recording: {exc}")

                if state_snapshot.pending_reset:
                    current_q = robot.nominal_q.copy()
                    previous_q = current_q.copy()
                    last_valid_targets[:] = neutral_targets
                    with state_lock:
                        state.pending_reset = False
                        state.target_positions[:] = neutral_targets
                    state_snapshot = _snapshot_state()

                try:
                    solve = solve_single_target_jax(
                        robot=robot,
                        target_positions=state_snapshot.target_positions,
                        q_init=current_q,
                        q_prev=previous_q,
                        max_iters=18,
                        damping=1e-2,
                        posture_weight=2.5e-2,
                        smooth_weight=8e-2,
                        max_step=0.12,
                    )
                    if (
                        not np.all(np.isfinite(solve.q))
                        or not np.all(np.isfinite(solve.effector_positions))
                        or not np.isfinite(solve.rms_task_error)
                    ):
                        raise RuntimeError("IK produced non-finite values.")
                except Exception as exc:
                    with state_lock:
                        state.target_positions[:] = last_valid_targets
                    print(f"Target move rejected: {exc}")
                    time.sleep(0.01)
                    continue

                previous_q = current_q.copy()
                current_q = solve.q.copy()
                _sync_pose(current_q)
                last_valid_targets[:] = state_snapshot.target_positions

                with viewer.lock():
                    _apply_geom_visibility(
                        model,
                        original_rgba,
                        show_visual=state_snapshot.show_visual,
                        show_collision=state_snapshot.show_collision,
                    )
                    if hasattr(viewer.opt, "geomgroup"):
                        viewer.opt.geomgroup[VISUAL_GROUP] = int(state_snapshot.show_visual)
                        viewer.opt.geomgroup[COLLISION_GROUP] = int(state_snapshot.show_collision)
                    _draw_target_markers(
                        mujoco,
                        viewer,
                        robot.effector_names,
                        state_snapshot.target_positions,
                        solve.effector_positions,
                        state_snapshot.selected_effector,
                        state_snapshot.show_targets,
                    )
                    _update_viewer_text_overlay(
                        mujoco,
                        viewer,
                        config=config,
                        robot=robot,
                        state=state_snapshot,
                        recorder=recorder,
                        rms_task_error_mm=float(solve.rms_task_error * 1000.0),
                    )
                viewer.sync(state_only=False)

                if recorder is not None and recorder.active:
                    try:
                        recorder.maybe_record_frame(
                            data=data,
                            viewer=viewer,
                            state=state_snapshot,
                            effector_names=robot.effector_names,
                            robot_category=config.get("robot_category", "unknown"),
                            rms_task_error_mm=float(solve.rms_task_error * 1000.0),
                        )
                    except Exception as exc:
                        print(f"Viewer recording disabled: {exc}")
                        _stop_recording()

                now = time.time()
                if now - last_status_print > 2.0:
                    active_name = robot.effector_names[state_snapshot.selected_effector]
                    print(
                        f"Status | active: {active_name} | error: {solve.rms_task_error * 1000.0:.2f} mm | "
                        f"solve: {solve.solve_time_ms:.1f} ms | iters: {solve.iterations}"
                    )
                    last_status_print = now

                sleep_s = max(0.0, (1.0 / 60.0) - (time.perf_counter() - tic))
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        finally:
            if recorder is not None and recorder.active:
                _stop_recording()
