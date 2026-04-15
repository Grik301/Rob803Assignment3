#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
import warnings

PACKAGE_ROOT = Path(__file__).resolve().parent

def _patch_mujoco_renderer_cleanup() -> None:
    """Work around MuJoCo renderer cleanup on partially initialized objects."""
    try:
        import mujoco  # type: ignore
    except Exception:
        return

    renderer_cls = getattr(mujoco, "Renderer", None)
    if renderer_cls is None or getattr(renderer_cls, "_assignment3_safe_cleanup_patch", False):
        return

    original_close = renderer_cls.close

    def safe_close(self) -> None:
        if not hasattr(self, "_gl_context"):
            self._gl_context = None
        if not hasattr(self, "_mjr_context"):
            self._mjr_context = None
        original_close(self)

    def safe_del(self) -> None:
        try:
            safe_close(self)
        except Exception:
            pass

    renderer_cls.close = safe_close
    renderer_cls.__del__ = safe_del
    renderer_cls._assignment3_safe_cleanup_patch = True


_patch_mujoco_renderer_cleanup()

from src.pipeline import available_robot_keys, run_all, run_single_robot  # noqa: E402
from src.viewer import launch_interactive_viewer  # noqa: E402



def _can_use_default_mujoco_gl() -> bool:
    """Check whether the default GLFW-based MuJoCo path is usable."""
    if os.environ.get("MUJOCO_GL"):
        return True

    try:
        import glfw  # type: ignore
    except Exception:
        return True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ok = bool(glfw.init())
        except Exception:
            return False
    if ok:
        glfw.terminate()
    return ok



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "ROB803 Assignment 03: multi-robot inverse kinematics with MuJoCo Menagerie assets and JAX optimization."
        )
    )
    parser.add_argument(
        "--robot",
        type=str,
        default=None,
        help="Single robot key to run, e.g. g1_29dof, g1_with_hands, h1, go1, go2",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all bundled robots and export a combined showcase video.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the available robot keys and exit.",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Open an interactive MuJoCo viewer for a single robot with keyboard target control.",
    )
    parser.add_argument(
        "--viewer-step",
        type=float,
        default=0.01,
        help="World-space step size in meters for keyboard control in viewer mode.",
    )
    parser.add_argument(
        "--record-viewer",
        action="store_true",
        help="In viewer mode, save an MP4 recording of the interactive session.",
    )
    parser.add_argument(
        "--record-path",
        type=Path,
        default=None,
        help="Optional output path for viewer MP4 recordings.",
    )
    parser.add_argument(
        "--record-fps",
        type=int,
        default=20,
        help="Frames per second for interactive viewer recordings.",
    )
    parser.add_argument(
        "--record-width",
        type=int,
        default=640,
        help="Width in pixels for interactive viewer recordings.",
    )
    parser.add_argument(
        "--record-height",
        type=int,
        default=360,
        help="Height in pixels for interactive viewer recordings.",
    )
    parser.add_argument(
        "--menagerie-root",
        type=Path,
        default=None,
        help=(
            "Path to the local MuJoCo Menagerie root. Example: "
            "/home/mrov/Humanoid_Robots/mujoco_menagerie"
        ),
    )
    parser.add_argument("--duration", type=float, default=4.0, help="Demo duration in seconds.")
    parser.add_argument("--fps", type=int, default=16, help="Output video frames per second.")
    parser.add_argument(
        "--no-mujoco",
        action="store_true",
        help="Skip the optional MuJoCo rendering path and use the packaged fallback renderer only.",
    )
    return parser



def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    robot_keys = available_robot_keys(PACKAGE_ROOT)

    if args.list:
        print("Available robot keys:")
        for key in robot_keys:
            print(f"  - {key}")
        return

    if args.robot is not None and args.robot not in robot_keys:
        raise SystemExit(f"Unknown robot key '{args.robot}'. Use --list to see valid options.")

    uses_recording_args = (
        args.record_viewer
        or args.record_path is not None
        or args.record_fps != 20
        or args.record_width != 640
        or args.record_height != 360
    )
    if uses_recording_args and not args.viewer:
        raise SystemExit("Viewer recording options require --viewer.")
    if args.record_fps <= 0:
        raise SystemExit("--record-fps must be positive.")
    if args.record_width <= 0 or args.record_height <= 0:
        raise SystemExit("--record-width and --record-height must be positive.")

    if args.viewer:
        if args.all:
            raise SystemExit("Viewer mode only supports a single robot. Use --robot <key> --viewer.")
        viewer_robot = args.robot or "h1"
        if viewer_robot not in robot_keys:
            raise SystemExit(f"Unknown robot key '{viewer_robot}'. Use --list to see valid options.")
        try:
            launch_interactive_viewer(
                package_root=PACKAGE_ROOT,
                robot_key=viewer_robot,
                menagerie_root=args.menagerie_root,
                target_step=args.viewer_step,
                record_viewer=args.record_viewer,
                record_path=args.record_path,
                record_fps=args.record_fps,
                record_width=args.record_width,
                record_height=args.record_height,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        return

    prefer_mujoco = not args.no_mujoco
    if prefer_mujoco and not _can_use_default_mujoco_gl():
        prefer_mujoco = False
        print("MuJoCo rendering disabled: no working GLFW display detected, using fallback renderer.")

    if args.all or args.robot is None:
        print(f"Running all robots: {', '.join(robot_keys)}")
        outputs = run_all(
            package_root=PACKAGE_ROOT,
            robot_keys=robot_keys,
            menagerie_root=args.menagerie_root,
            duration=args.duration,
            fps=args.fps,
            prefer_mujoco=prefer_mujoco,
        )
        print(f"Showcase video: {outputs['showcase_path']}")
        print(f"Supplementary video: {outputs['supplementary_path']}")
        print(f"Summary metrics: {outputs['summary_metrics_path']}")
        return

    metrics, demo_path = run_single_robot(
        package_root=PACKAGE_ROOT,
        robot_key=args.robot,
        menagerie_root=args.menagerie_root,
        duration=args.duration,
        fps=args.fps,
        prefer_mujoco=prefer_mujoco,
    )
    print(f"Robot: {metrics['display_name']}")
    print(f"Category: {metrics['robot_category']}")
    print(f"Backend: {metrics['backend']}")
    print(f"Resolved menagerie root: {metrics['resolved_menagerie_root']}")
    print(f"Demo video: {demo_path}")
    print(f"Mean task error: {metrics['mean_task_error_mm']:.3f} mm")
    print(f"Mean solve time: {metrics['mean_solve_time_ms']:.3f} ms/frame")


if __name__ == "__main__":
    main()
