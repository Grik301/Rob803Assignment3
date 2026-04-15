from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import json
import math
import os
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np


DEFAULT_USER_MENAGERIE_ROOT = Path("/home/mrov/Humanoid_Robots/mujoco_menagerie")


# ------------------------------
# Small linear-algebra helpers
# ------------------------------


def parse_floats(text: Optional[str], default: Iterable[float]) -> np.ndarray:
    if text is None:
        return np.asarray(list(default), dtype=float)
    stripped = text.strip()
    if not stripped:
        return np.asarray(list(default), dtype=float)
    return np.asarray([float(x) for x in stripped.split()], dtype=float)



def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(arr))
    if n < eps:
        return arr.copy()
    return arr / n



def quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    q = normalize(np.asarray(quat, dtype=float))
    w, x, y, z = q
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )



def axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    a = normalize(np.asarray(axis, dtype=float))
    x, y, z = a
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    return np.asarray(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ],
        dtype=float,
    )


# ------------------------------
# JAX helpers
# ------------------------------


def _jnp_safe_normalize(v: jnp.ndarray, eps: float = 1e-8) -> jnp.ndarray:
    n = jnp.linalg.norm(v)
    return jnp.where(n < eps, v, v / n)



def axis_angle_to_matrix_jax(axis: jnp.ndarray, angle: jnp.ndarray) -> jnp.ndarray:
    a = _jnp_safe_normalize(axis)
    x, y, z = a
    c = jnp.cos(angle)
    s = jnp.sin(angle)
    C = 1.0 - c
    return jnp.asarray(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ],
        dtype=jnp.float32,
    )


# ------------------------------
# MJCF defaults support
# ------------------------------


@dataclass
class DefaultClassSpec:
    name: str
    parent: Optional[str]
    attrs_by_tag: Dict[str, Dict[str, str]] = field(default_factory=dict)


class MJCFDefaultResolver:
    def __init__(self, classes: Dict[str, DefaultClassSpec]):
        self.classes = classes
        self._cache: Dict[Tuple[str, Optional[str]], Dict[str, str]] = {}

    @classmethod
    def from_root(cls, mjcf_root: ET.Element) -> "MJCFDefaultResolver":
        classes: Dict[str, DefaultClassSpec] = {}
        default_root = mjcf_root.find("default")
        if default_root is None:
            return cls(classes)

        def walk(default_elem: ET.Element, parent_class: Optional[str]) -> None:
            class_name = default_elem.get("class")
            next_parent = parent_class
            if class_name:
                spec = DefaultClassSpec(name=class_name, parent=parent_class)
                for child in default_elem:
                    tag = child.tag
                    if tag == "default":
                        continue
                    spec.attrs_by_tag[tag] = dict(child.attrib)
                classes[class_name] = spec
                next_parent = class_name
            for child_default in default_elem.findall("default"):
                walk(child_default, next_parent)

        walk(default_root, None)
        return cls(classes)

    def resolve(self, tag: str, class_name: Optional[str]) -> Dict[str, str]:
        cache_key = (tag, class_name)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return dict(cached)
        merged: Dict[str, str] = {}
        chain: List[str] = []
        current = class_name
        while current is not None and current in self.classes:
            chain.append(current)
            current = self.classes[current].parent
        for cls_name in reversed(chain):
            merged.update(self.classes[cls_name].attrs_by_tag.get(tag, {}))
        self._cache[cache_key] = dict(merged)
        return merged


# ------------------------------
# Parsed robot tree
# ------------------------------


@dataclass
class JointSpec:
    name: str
    axis: np.ndarray
    range: Tuple[float, float]
    body_name: str


@dataclass
class BodyNode:
    name: str
    pos: np.ndarray
    quat: np.ndarray
    parent: Optional[str]
    joint: Optional[JointSpec] = None
    children: List[str] = field(default_factory=list)
    local_radius: float = 0.02


class MJCFRobotSource:
    """Parse a MuJoCo Menagerie MJCF into a lightweight kinematic tree."""

    def __init__(self, robot_key: str, display_name: str, root_body: str, bodies: Dict[str, BodyNode]):
        self.robot_key = robot_key
        self.display_name = display_name
        self.root_body = root_body
        self.bodies = bodies
        self.joints: Dict[str, JointSpec] = {
            body.joint.name: body.joint
            for body in bodies.values()
            if body.joint is not None
        }

    @classmethod
    def from_xml_file(cls, robot_key: str, display_name: str, root_body: str, xml_path: Path) -> "MJCFRobotSource":
        tree = ET.parse(xml_path)
        mjcf_root = tree.getroot()
        defaults = MJCFDefaultResolver.from_root(mjcf_root)
        worldbody = mjcf_root.find("worldbody")
        if worldbody is None:
            raise ValueError(f"No <worldbody> in {xml_path}")

        body_elements = [b for b in worldbody.findall("body")]
        if not body_elements:
            raise ValueError(f"No root body in {xml_path}")

        bodies: Dict[str, BodyNode] = {}

        def walk(body_elem: ET.Element, parent_name: Optional[str], inherited_childclass: Optional[str]) -> None:
            name = body_elem.get("name")
            if not name:
                raise ValueError("Every body must have a name for this assignment package")
            current_childclass = body_elem.get("childclass") or inherited_childclass
            pos = parse_floats(body_elem.get("pos"), [0.0, 0.0, 0.0])
            quat = parse_floats(body_elem.get("quat"), [1.0, 0.0, 0.0, 0.0])
            node = BodyNode(name=name, pos=pos, quat=quat, parent=parent_name)

            joint_elem = body_elem.find("joint")
            freejoint_elem = body_elem.find("freejoint")
            if joint_elem is not None and joint_elem.get("name") is not None:
                joint_class = joint_elem.get("class") or current_childclass
                effective_joint_attrs = defaults.resolve("joint", joint_class)
                effective_joint_attrs.update(joint_elem.attrib)
                jname = str(effective_joint_attrs.get("name", joint_elem.get("name")))
                axis = parse_floats(effective_joint_attrs.get("axis"), [0.0, 0.0, 1.0])
                range_text = effective_joint_attrs.get("range")
                if range_text:
                    jrange_np = parse_floats(range_text, [-math.pi, math.pi])
                else:
                    jrange_np = np.asarray([-math.pi, math.pi], dtype=float)
                node.joint = JointSpec(
                    name=jname,
                    axis=axis,
                    range=(float(jrange_np[0]), float(jrange_np[1])),
                    body_name=name,
                )
            elif freejoint_elem is not None:
                node.joint = None

            collision_radius = None
            for geom_elem in body_elem.findall("geom"):
                geom_class = geom_elem.get("class") or current_childclass
                effective_geom_attrs = defaults.resolve("geom", geom_class)
                effective_geom_attrs.update(geom_elem.attrib)
                geom_type = effective_geom_attrs.get("type", "")
                size = parse_floats(effective_geom_attrs.get("size"), [])
                group = effective_geom_attrs.get("group", "")
                class_label = geom_class or ""
                is_collision = (group == "3") or ("collision" in class_label.lower()) or ("foot" in class_label.lower())
                if not is_collision and geom_elem.get("name") and geom_elem.get("name") in {"FL", "FR", "RL", "RR"}:
                    is_collision = True
                if not is_collision or size.size == 0:
                    continue
                if geom_type in {"capsule", "cylinder", "sphere"}:
                    collision_radius = float(size[0])
                    break
                if geom_type == "box":
                    collision_radius = float(max(size) * 0.35)
                    break
            if collision_radius is not None:
                node.local_radius = float(np.clip(collision_radius, 0.015, 0.05))

            bodies[name] = node
            if parent_name is not None:
                bodies[parent_name].children.append(name)

            for child_body in body_elem.findall("body"):
                walk(child_body, name, current_childclass)

        for body_elem in body_elements:
            walk(body_elem, None, None)

        if root_body not in bodies:
            raise KeyError(f"Configured root body '{root_body}' not found in {xml_path}")
        return cls(robot_key=robot_key, display_name=display_name, root_body=root_body, bodies=bodies)


@dataclass
class BodyPose:
    origin_world: np.ndarray
    rot_after_joint: np.ndarray


class KinematicRobot:
    def __init__(self, source: MJCFRobotSource, config: Dict):
        self.source = source
        self.config = config
        self.control_joints: List[str] = list(config["control_joints"])
        self.effectors: List[Dict] = list(config["effectors"])
        self.effector_names: List[str] = [str(e["name"]) for e in self.effectors]
        self.num_effectors = len(self.effectors)
        self.joint_limits = np.asarray([source.joints[j].range for j in self.control_joints], dtype=float)
        self.nominal_q = np.zeros(len(self.control_joints), dtype=float)
        nominal_overrides = config.get("nominal_q", {})
        for i, joint_name in enumerate(self.control_joints):
            if joint_name in nominal_overrides:
                self.nominal_q[i] = float(nominal_overrides[joint_name])
        self._build_jax_structures()
        self._jax_warmed = False

    def clip_q_jax(self, q: jnp.ndarray) -> jnp.ndarray:
        return jnp.clip(q, self.joint_limits_jnp[:, 0], self.joint_limits_jnp[:, 1])

    def forward_kinematics(self, q: np.ndarray) -> Dict[str, BodyPose]:
        q_dict = {name: float(q[idx]) for idx, name in enumerate(self.control_joints)}
        poses: Dict[str, BodyPose] = {}

        def walk(body_name: str, parent_rot_after: np.ndarray, parent_origin_world: np.ndarray) -> None:
            node = self.source.bodies[body_name]
            fixed_rot = quat_wxyz_to_matrix(node.quat)
            origin_world = parent_origin_world + parent_rot_after @ node.pos
            rot_before_joint = parent_rot_after @ fixed_rot
            rot_after_joint = rot_before_joint
            if node.joint is not None:
                angle = float(q_dict.get(node.joint.name, 0.0))
                rot_after_joint = rot_before_joint @ axis_angle_to_matrix(node.joint.axis, angle)
            poses[body_name] = BodyPose(
                origin_world=origin_world,
                rot_after_joint=rot_after_joint,
            )
            for child_name in node.children:
                walk(child_name, rot_after_joint, origin_world)

        root = self.source.bodies[self.source.root_body]
        walk(root.name, np.eye(3, dtype=float), np.zeros(3, dtype=float))
        return poses

    def effector_positions_from_poses(self, poses: Dict[str, BodyPose]) -> np.ndarray:
        positions: List[np.ndarray] = []
        for eff in self.effectors:
            body_name = eff["body"]
            offset_local = np.asarray(eff.get("offset", [0.0, 0.0, 0.0]), dtype=float)
            pose = poses[body_name]
            positions.append(pose.origin_world + pose.rot_after_joint @ offset_local)
        return np.stack(positions, axis=0)

    def effector_positions(self, q: np.ndarray) -> np.ndarray:
        poses = self.forward_kinematics(q)
        return self.effector_positions_from_poses(poses)

    def skeleton_edges(self) -> List[Tuple[str, str]]:
        edges: List[Tuple[str, str]] = []
        for body in self.source.bodies.values():
            for child in body.children:
                edges.append((body.name, child))
        return edges

    def estimate_reference_lengths(self) -> np.ndarray:
        reference_bodies = list(self.config.get("task", {}).get("reference_bodies", []))
        if len(reference_bodies) != self.num_effectors:
            reference_bodies = [self.source.root_body] * self.num_effectors
        poses = self.forward_kinematics(self.nominal_q)
        eff_positions = self.effector_positions_from_poses(poses)
        lengths: List[float] = []
        for ref_name, eff_pos in zip(reference_bodies, eff_positions):
            ref_pos = poses[ref_name].origin_world
            lengths.append(float(np.linalg.norm(eff_pos - ref_pos)))
        return np.asarray(lengths, dtype=float)

    # ---------- JAX structures ----------

    def _build_jax_structures(self) -> None:
        self.body_names: List[str] = list(self.source.bodies.keys())
        self.body_index: Dict[str, int] = {name: idx for idx, name in enumerate(self.body_names)}
        nb = len(self.body_names)

        parents: List[int] = []
        local_pos: List[np.ndarray] = []
        fixed_rot: List[np.ndarray] = []
        body_joint_q_idx: List[int] = []
        body_joint_axis: List[np.ndarray] = []

        joint_name_to_qidx = {name: idx for idx, name in enumerate(self.control_joints)}

        for body_name in self.body_names:
            node = self.source.bodies[body_name]
            parents.append(-1 if node.parent is None else self.body_index[node.parent])
            local_pos.append(np.asarray(node.pos, dtype=np.float32))
            fixed_rot.append(quat_wxyz_to_matrix(node.quat).astype(np.float32))
            if node.joint is not None and node.joint.name in joint_name_to_qidx:
                body_joint_q_idx.append(int(joint_name_to_qidx[node.joint.name]))
                body_joint_axis.append(normalize(node.joint.axis).astype(np.float32))
            else:
                body_joint_q_idx.append(-1)
                body_joint_axis.append(np.zeros(3, dtype=np.float32))

        self.num_bodies = nb
        self.parent_index_np = np.asarray(parents, dtype=np.int32)
        self.local_pos_np = np.stack(local_pos, axis=0).astype(np.float32)
        self.fixed_rot_np = np.stack(fixed_rot, axis=0).astype(np.float32)
        self.body_joint_q_idx_np = np.asarray(body_joint_q_idx, dtype=np.int32)
        self.body_joint_axis_np = np.stack(body_joint_axis, axis=0).astype(np.float32)
        self.joint_limits_jnp = jnp.asarray(self.joint_limits, dtype=jnp.float32)
        self.nominal_q_jnp = jnp.asarray(self.nominal_q, dtype=jnp.float32)

        self.parent_index = self.parent_index_np.tolist()
        self.body_joint_q_idx = self.body_joint_q_idx_np.tolist()
        self.fixed_rot_jnp = jnp.asarray(self.fixed_rot_np, dtype=jnp.float32)
        self.local_pos_jnp = jnp.asarray(self.local_pos_np, dtype=jnp.float32)
        self.body_joint_axis_jnp = jnp.asarray(self.body_joint_axis_np, dtype=jnp.float32)
        self.eye3_jnp = jnp.eye(3, dtype=jnp.float32)
        self.zero3_jnp = jnp.zeros(3, dtype=jnp.float32)

        eff_body_idx: List[int] = []
        eff_offsets: List[np.ndarray] = []
        for eff in self.effectors:
            eff_body_idx.append(int(self.body_index[eff["body"]]))
            eff_offsets.append(np.asarray(eff.get("offset", [0.0, 0.0, 0.0]), dtype=np.float32))
        self.effector_body_idx_np = np.asarray(eff_body_idx, dtype=np.int32)
        self.effector_offsets_np = np.stack(eff_offsets, axis=0).astype(np.float32)
        self.effector_body_idx = self.effector_body_idx_np.tolist()
        self.effector_offsets_jnp = jnp.asarray(self.effector_offsets_np, dtype=jnp.float32)

        self._stacked_effectors_jit = jax.jit(self._stacked_effectors_jax)
        self._stacked_jacobian_jit = jax.jit(jax.jacobian(self._stacked_effectors_jax))
        self._all_body_positions_jit = jax.jit(self._all_body_positions_jax)

    def _fk_jax(self, q: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        origins: List[jnp.ndarray] = []
        rot_afters: List[jnp.ndarray] = []

        for body_idx in range(self.num_bodies):
            parent_idx = self.parent_index[body_idx]
            if parent_idx < 0:
                parent_origin = self.zero3_jnp
                parent_rot_after = self.eye3_jnp
            else:
                parent_origin = origins[parent_idx]
                parent_rot_after = rot_afters[parent_idx]

            origin_world = parent_origin + parent_rot_after @ self.local_pos_jnp[body_idx]
            rot_before_joint = parent_rot_after @ self.fixed_rot_jnp[body_idx]

            q_idx = self.body_joint_q_idx[body_idx]
            if q_idx >= 0:
                angle = q[q_idx]
                rot_after_joint = rot_before_joint @ axis_angle_to_matrix_jax(self.body_joint_axis_jnp[body_idx], angle)
            else:
                rot_after_joint = rot_before_joint

            origins.append(origin_world)
            rot_afters.append(rot_after_joint)

        return jnp.stack(origins, axis=0), jnp.stack(rot_afters, axis=0)

    def _stacked_effectors_jax(self, q: jnp.ndarray) -> jnp.ndarray:
        origins, rot_afters = self._fk_jax(q)
        eff_positions: List[jnp.ndarray] = []
        for eff_idx in range(self.num_effectors):
            body_idx = self.effector_body_idx[eff_idx]
            eff_positions.append(origins[body_idx] + rot_afters[body_idx] @ self.effector_offsets_jnp[eff_idx])
        return jnp.concatenate(eff_positions, axis=0)

    def _all_body_positions_jax(self, q: jnp.ndarray) -> jnp.ndarray:
        origins, _ = self._fk_jax(q)
        return origins

    def warmup_jax(self) -> None:
        if self._jax_warmed:
            return
        q0 = self.nominal_q_jnp
        _ = self._stacked_effectors_jit(q0)
        _ = self._stacked_jacobian_jit(q0)
        _ = self._all_body_positions_jit(q0)
        self._jax_warmed = True


# ------------------------------
# Config and path resolution
# ------------------------------


def load_robot_configs(config_path: Path) -> Dict[str, Dict]:
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)



def candidate_menagerie_roots(package_root: Path, menagerie_root: Optional[Path] = None) -> List[Path]:
    candidates: List[Path] = []

    def add(path: Optional[Path]) -> None:
        if path is None:
            return
        try:
            resolved = path.expanduser().resolve()
        except Exception:
            resolved = path.expanduser()
        if resolved not in candidates:
            candidates.append(resolved)

    add(menagerie_root)
    env_root = os.environ.get("MUJOCO_MENAGERIE_ROOT")
    if env_root:
        add(Path(env_root))
    add(DEFAULT_USER_MENAGERIE_ROOT)
    add(package_root / "third_party")
    return candidates



def resolve_robot_asset_paths(package_root: Path, config: Dict, menagerie_root: Optional[Path] = None) -> Tuple[Path, Path, Path]:
    source_rel = Path(config["source_xml_relative"])
    render_rel = Path(config.get("render_xml_relative", config["source_xml_relative"]))
    tried: List[str] = []
    for root in candidate_menagerie_roots(package_root, menagerie_root):
        source_xml = root / source_rel
        render_xml = root / render_rel
        tried.append(str(root))
        if source_xml.exists():
            if not render_xml.exists():
                render_xml = source_xml
            return source_xml, render_xml, root
    raise FileNotFoundError(
        "Could not locate the requested Menagerie assets. Tried roots: " + ", ".join(tried)
    )



def build_robot_from_config(
    package_root: Path,
    robot_key: str,
    menagerie_root: Optional[Path] = None,
) -> Tuple[Dict, MJCFRobotSource, KinematicRobot, Path, Path, Path]:
    config_path = package_root / "configs" / "robots.json"
    all_configs = load_robot_configs(config_path)
    if robot_key not in all_configs:
        raise KeyError(f"Unknown robot key '{robot_key}'. Available: {sorted(all_configs)}")
    config = all_configs[robot_key]
    source_xml_path, render_xml_path, resolved_root = resolve_robot_asset_paths(package_root, config, menagerie_root)
    source = MJCFRobotSource.from_xml_file(
        robot_key=robot_key,
        display_name=config["display_name"],
        root_body=config["root_body"],
        xml_path=source_xml_path,
    )
    robot = KinematicRobot(source, config)
    return config, source, robot, source_xml_path, render_xml_path, resolved_root
