# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import os
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Optional

import isaaclab.sim as sim_utils
import isaacsim.core.utils.prims as prim_utils
import numpy as np
import omni.kit.commands
import omni.usd
from isaaclab.sim import schemas
from isaaclab.sim.utils import bind_visual_material, clone
from isaaclab.utils import configclass
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, Vt

from gr00t.rl.isaac_utils.playground.env_rand.latch_geometry import (
    LATCH_MODEL,
    build_latch_bolt,
    build_strike_pocket,
)

def _get_material_randomization():
    """Lazy import to avoid loading omni.kit.scripting before SimulationApp is ready."""
    from gr00t.rl.isaac_utils.playground.scripts.material_randomization import (
        get_material_randomization_class,
    )

    return get_material_randomization_class()


MR = None  # Will be lazily loaded on first use
REPO_ROOT = Path(__file__).resolve().parents[5]
LOCAL_MATERIALS_ROOT = REPO_ROOT / "materials"
from gr00t.rl.isaac_utils.playground.utils.math_utils import Rotation, set_prim_transform
from gr00t.rl.isaac_utils.playground.utils.usd_utils import (
    add_collider,
    add_mass,
    add_rigid_body,
    create_plane,
    create_prim,
    create_rect_light,
    preload_materials,
    write_custom_data_to_prim,
)


@contextmanager
def _numpy_random_stream(rng: np.random.RandomState):
    """Run legacy NumPy-random code without advancing the physical RNG."""
    physical_state = np.random.get_state()
    np.random.set_state(rng.get_state())
    try:
        yield
    finally:
        rng.set_state(np.random.get_state())
        np.random.set_state(physical_state)


def _call_with_numpy_random_stream(rng, function, *args, **kwargs):
    with _numpy_random_stream(rng):
        return function(*args, **kwargs)


def _episode_seeded_spawn(function):
    def wrapped(prim_path, cfg, *args, **kwargs):
        if cfg.random_seed is None:
            return function(prim_path, cfg, *args, **kwargs)
        rng = np.random.RandomState(int(cfg.random_seed) % (2**32))
        with _numpy_random_stream(rng):
            return function(prim_path, cfg, *args, **kwargs)

    return wrapped


def _source_usd_attribute_value(attribute, value):
    type_name = str(attribute.GetTypeName())
    if isinstance(value, dict) and set(value) == {"real", "imaginary"}:
        imaginary = value["imaginary"]
        if type_name == "quatf":
            return Gf.Quatf(float(value["real"]), Gf.Vec3f(*imaginary))
        return Gf.Quatd(float(value["real"]), Gf.Vec3d(*imaginary))
    if isinstance(value, list):
        if type_name in {"matrix4d", "matrix4f"}:
            matrix = Gf.Matrix4d if type_name == "matrix4d" else Gf.Matrix4f
            return matrix(*[float(item) for row in value for item in row])
        if type_name in {"float2", "texCoord2f"}:
            return Gf.Vec2f(*value)
        if type_name == "double2":
            return Gf.Vec2d(*value)
        if type_name in {
            "float3",
            "color3f",
            "point3f",
            "vector3f",
            "normal3f",
        }:
            return Gf.Vec3f(*value)
        if type_name == "double3":
            return Gf.Vec3d(*value)
        if type_name in {"float3[]", "point3f[]", "vector3f[]"}:
            return Vt.Vec3fArray([Gf.Vec3f(*item) for item in value])
        if type_name == "double3[]":
            return Vt.Vec3dArray([Gf.Vec3d(*item) for item in value])
        if type_name == "token[]":
            return Vt.TokenArray(value)
    return value


def _source_usd_type(value):
    if isinstance(value, bool):
        return Sdf.ValueTypeNames.Bool
    if isinstance(value, int):
        return Sdf.ValueTypeNames.Int
    if isinstance(value, float):
        return Sdf.ValueTypeNames.Double
    if isinstance(value, str):
        return Sdf.ValueTypeNames.Token
    if isinstance(value, dict):
        return Sdf.ValueTypeNames.Quatd
    if isinstance(value, list) and len(value) == 4 and all(
        isinstance(row, list) and len(row) == 4 for row in value
    ):
        return Sdf.ValueTypeNames.Matrix4d
    if isinstance(value, list) and value and isinstance(value[0], list):
        return Sdf.ValueTypeNames.Float3Array
    if isinstance(value, list) and len(value) == 3:
        return Sdf.ValueTypeNames.Double3
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return Sdf.ValueTypeNames.TokenArray
    raise TypeError(f"cannot infer USD type for {value!r}")


def _restore_source_asset_snapshot(stage, prim_path, snapshot, inherited_snapshot=None):
    source_root = str(snapshot["stage_prim_path"])

    def destination_path(source_path, *, preserve_external=False):
        source_path = str(source_path)
        if preserve_external and source_path == source_root.rsplit("/", 1)[0]:
            return prim_path.rsplit("/", 1)[0]
        if not source_path.startswith(source_root):
            if preserve_external:
                return source_path
            raise RuntimeError(f"door snapshot path escapes its root: {source_path}")
        return prim_path + source_path[len(source_root) :]

    expected_by_path = {
        destination_path(item["path"]): item for item in snapshot["prims"]
    }

    def custom_value(value):
        if isinstance(value, dict):
            return {key: custom_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [custom_value(item) for item in value]
        if isinstance(value, str):
            return destination_path(value, preserve_external=True)
        return value
    root_prim = stage.GetPrimAtPath(prim_path)
    actual_paths = {
        str(prim.GetPath())
        for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies())
    }
    inherited_paths = set()
    if inherited_snapshot is not None:
        inherited_root = str(inherited_snapshot["stage_prim_path"])
        inherited_paths = {
            prim_path + str(item["path"])[len(inherited_root) :]
            for item in inherited_snapshot["prims"]
        }
    print(
        f"[door][source-restore] prim={prim_path} "
        f"actual_prims={len(actual_paths)} expected_prims={len(expected_by_path)}",
        flush=True,
    )
    for path in sorted(
        (actual_paths | inherited_paths) - set(expected_by_path), reverse=True
    ):
        # The environment clone may compose env_0 children only after this
        # spawner returns.  Author an inactive override now so those deferred
        # inherited children cannot alter this episode's scene.
        stage.OverridePrim(path).SetActive(False)

    for path, expected in expected_by_path.items():
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid() or not prim.IsActive() or prim.GetTypeName() != expected["type"]:
            prim = stage.DefinePrim(path, expected["type"])
            prim.SetActive(True)
        if isinstance(expected.get("custom_data"), dict):
            prim.SetCustomData(custom_value(expected["custom_data"]))
        for name, value in expected["attributes"].items():
            attribute = prim.GetAttribute(name)
            if not attribute.IsValid():
                attribute = prim.CreateAttribute(name, _source_usd_type(value))
            attribute.Set(_source_usd_attribute_value(attribute, value))
        for name, targets in expected["relationships"].items():
            prim.CreateRelationship(name).SetTargets(
                [
                    destination_path(target, preserve_external=True)
                    for target in targets
                ]
            )


@configclass
class DoorSpawnerCfg(sim_utils.RigidObjectSpawnerCfg):
    random_seed: Optional[int] = None
    visual_random_seed: Optional[int] = None
    source_asset_snapshot: Optional[dict] = None
    source_asset_inherited_snapshot: Optional[dict] = None
    articulation_props: sim_utils.ArticulationRootPropertiesCfg = None
    articulation_root_name: str = "root"
    # Optional measured-opening integration; None preserves training geometry.
    frame_side_width_m: Optional[float] = None
    frame_top_height_m: float = 0.04
    source_frame_geometry: Optional[dict] = None
    native_geometry_binding: Optional[dict] = None
    fitted_handle_local_m: Optional[tuple] = None
    panel_thickness_m: float = 0.04
    fitted_hinge_local_m: Optional[tuple] = None
    hinge_upper_limit_deg: float = 150.0
    fitted_position: Optional[tuple] = None
    fitted_orientation: Optional[tuple] = None
    door_width: tuple[float, float] = (0.8, 1.1)
    door_height: tuple[float, float] = (1.9, 2.2)
    door_handle_tblr: tuple[float, float, float, float] = (1.0, 0.85, 0.08, 0.15)
    door_handle_type: list[Literal["knob", "lever", "pushbar", "handle", "flat"]] = ["lever"]
    door_open_lr: list[Literal["left", "right"]] = ["left", "right"]
    # Current B2Z1 training scope contains push-open doors only.
    door_open_io: list[Literal["in", "out"]] = ["in"]
    door_weight: tuple[float, float] = (80.0, 120.0)
    add_walls: bool = False
    wall_minimum_clearance_fblr: tuple[float, float, float, float] = (3.0, 3.0, 1.0, 1.0)
    wall_maximum_clearance_fblr: tuple[float, float, float, float] = (10.0, 10.0, 10.0, 10.0)
    build_latch: bool = False
    add_floors: bool = False
    add_lights: bool = False
    add_ceiling: bool = False

    randomize_material: bool = False
    door_frame_material_prim_paths: list[str] = []
    door_panel_material_prim_paths: list[str] = []
    handle_material_prim_paths: list[str] = []
    wall_material_prim_paths: list[str] = []
    use_preloaded_materials: bool = False
    preloaded_materials_num_transform: int = 1
    preloaded_materials_num_color: int = 1

    dynamic_material_randomization: bool = False
    dynamic_material_randomization_interval: float = 1.0

    # Passive hinge resistance.  A band is selected by weight, then each
    # parameter is sampled uniformly inside that band.  This keeps easy doors
    # common without collapsing the domain randomization to one narrow range.
    # Entries are: (weight, joint friction, drive damping, max damping torque).
    hinge_resistance_mixture: tuple = (
        (0.70, (0.0002, 0.0012), (0.2, 0.8), (0.06, 0.2)),
        (0.25, (0.0012, 0.0036), (0.8, 2.0), (0.2, 0.5)),
        (0.05, (0.0036, 0.0080), (2.0, 4.0), (0.5, 0.8)),
    )

    # deterministic generation
    rand_door_width: Optional[float] = None
    rand_door_height: Optional[float] = None
    rand_door_handle_height: Optional[float] = None
    rand_door_handle_width: Optional[float] = None
    rand_door_weight: Optional[float] = None
    rand_door_handle_type: Optional[Literal["knob", "lever", "pushbar", "handle", "flat"]] = None
    rand_door_open_lr: Optional[Literal["left", "right"]] = None
    rand_door_open_io: Optional[Literal["in", "out"]] = None
    rand_total_wall_height: Optional[float] = None
    rand_axle_length: Optional[float] = None
    rand_handle_length: Optional[float] = None
    rand_hook_length: Optional[float] = None
    rand_handle_radius: Optional[float] = None
    rand_spawn_hook: Optional[bool] = None
    rand_hinge_joint_friction: Optional[float] = None
    rand_hinge_drive_max_force: Optional[float] = None
    rand_hinge_drive_damping: Optional[float] = None
    # Retained for metadata compatibility.  Passive doors always use zero
    # stiffness so this value cannot create a position-restoring door closer.
    rand_hinge_drive_stiffness: Optional[float] = None
    rand_handle_drive_max_force: Optional[float] = None
    rand_front: Optional[bool] = None
    rand_rear: Optional[bool] = None
    rand_left: Optional[bool] = None
    rand_left_front: Optional[bool] = None
    rand_right_front: Optional[bool] = None
    rand_left_rear: Optional[bool] = None
    rand_right_rear: Optional[bool] = None


def sample_hinge_resistance(cfg: DoorSpawnerCfg) -> tuple[int, float, float, float]:
    """Sample passive hinge friction and damping from a weighted mixture."""
    mixture = cfg.hinge_resistance_mixture
    if not mixture:
        raise ValueError("hinge_resistance_mixture must contain at least one band")

    weights = np.asarray([band[0] for band in mixture], dtype=np.float64)
    if np.any(weights < 0.0) or not np.isfinite(weights).all() or weights.sum() <= 0.0:
        raise ValueError("hinge resistance weights must be finite, non-negative, and non-zero")

    band_index = int(np.random.choice(len(mixture), p=weights / weights.sum()))
    _, friction_range, damping_range, max_force_range = mixture[band_index]
    for name, value_range in (
        ("joint friction", friction_range),
        ("drive damping", damping_range),
        ("max damping torque", max_force_range),
    ):
        if len(value_range) != 2 or value_range[0] < 0.0 or value_range[1] < value_range[0]:
            raise ValueError(f"invalid hinge {name} range: {value_range}")

    joint_friction = float(np.random.uniform(*friction_range))
    drive_damping = float(np.random.uniform(*damping_range))
    drive_max_force = float(np.random.uniform(*max_force_range))
    return band_index, joint_friction, drive_damping, drive_max_force


def _update_joint_transform(stage, joint_path, prim0_path, prim1_path):
    # Get the joint prim
    joint_prim = stage.GetPrimAtPath(joint_path)
    if not joint_prim:
        raise ValueError(f"Joint prim not found at path: {joint_path}")

    # Get the two prims
    prim0 = stage.GetPrimAtPath(prim0_path)
    prim1 = stage.GetPrimAtPath(prim1_path)
    if not prim0 or not prim1:
        raise ValueError(f"One or both prims not found at paths: {prim0_path}, {prim1_path}")

    # The two rigid bodies are siblings, not ancestor/descendant prims.
    # ComputeRelativeTransform() only accepts an ancestor as its second
    # argument; using body0 there bakes the translated environment origin
    # into every downstream joint frame.  Compose the two world transforms
    # explicitly so their common environment transform cancels out.
    xform_cache = UsdGeom.XformCache()
    prim0_to_world = xform_cache.GetLocalToWorldTransform(prim0)
    prim1_to_world = xform_cache.GetLocalToWorldTransform(prim1)
    prim1_to_prim0 = prim1_to_world * prim0_to_world.GetInverse()

    # Get the joint's local position and orientation attributes
    local_pos0_attr = joint_prim.GetAttribute("physics:localPos0")
    local_orient0_attr = joint_prim.GetAttribute("physics:localRot0")
    local_pos1_attr = joint_prim.GetAttribute("physics:localPos1")
    local_orient1_attr = joint_prim.GetAttribute("physics:localRot1")

    prim0_to_joint = Gf.Matrix4d()
    prim0_to_joint = Gf.Matrix4d.SetTransform(
        prim0_to_joint,
        Gf.Rotation(Gf.Quatd(local_orient0_attr.Get())),
        Gf.Vec3d(local_pos0_attr.Get()),
    )

    # Compute the relative transform between prim1 and the joint
    relative_transform = prim0_to_joint * prim1_to_prim0.GetInverse()

    # Set the joint's local position and orientation to match the relative transform
    local_pos1_attr.Set(relative_transform.ExtractTranslation())
    local_orient1_attr.Set(Gf.Quatf(relative_transform.ExtractRotationQuat()))


@clone
@_episode_seeded_spawn
def spawn_door(
    prim_path: str,
    cfg: DoorSpawnerCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    global MR
    # Rendering is optional, so its random draws must not alter door physics.
    if cfg.visual_random_seed is None:
        visual_rng = np.random.RandomState()
        visual_rng.set_state(np.random.get_state())
    else:
        visual_rng = np.random.RandomState(
            int(cfg.visual_random_seed) % (2**32)
        )
    visual_metadata = {"materials": {}, "lights": {}}
    if cfg.visual_random_seed is not None:
        visual_metadata["randomSeed"] = str(int(cfg.visual_random_seed))
    if cfg.randomize_material and cfg.dynamic_material_randomization and MR is None:
        MR = _get_material_randomization()
    stage: Usd.Stage = omni.usd.get_context().get_stage()
    # determine the door width
    door_width = (
        np.random.uniform(cfg.door_width[0], cfg.door_width[1])
        if cfg.rand_door_width is None
        else cfg.rand_door_width
    )
    # determine the door height
    door_height = (
        np.random.uniform(cfg.door_height[0], cfg.door_height[1])
        if cfg.rand_door_height is None
        else cfg.rand_door_height
    )
    # determine the door handle location
    door_handle_height = (
        np.random.uniform(cfg.door_handle_tblr[1], cfg.door_handle_tblr[0])
        if cfg.rand_door_handle_height is None
        else cfg.rand_door_handle_height
    )
    door_handle_width = (
        np.random.uniform(cfg.door_handle_tblr[3], cfg.door_handle_tblr[2])
        if cfg.rand_door_handle_width is None
        else cfg.rand_door_handle_width
    )
    # determine the door weight
    door_weight = (
        np.random.uniform(cfg.door_weight[0], cfg.door_weight[1])
        if cfg.rand_door_weight is None
        else cfg.rand_door_weight
    )
    # determine the door handle type
    door_handle_type = (
        np.random.choice(cfg.door_handle_type)
        if cfg.rand_door_handle_type is None
        else cfg.rand_door_handle_type
    )
    # determine the door open direction
    door_open_lr = (
        np.random.choice(cfg.door_open_lr)
        if cfg.rand_door_open_lr is None
        else cfg.rand_door_open_lr
    )
    if door_open_lr == "left":
        door_open_lr = 1
    elif door_open_lr == "right":
        door_open_lr = -1
    else:
        raise ValueError(f"Invalid door open direction: {door_open_lr}")
    door_open_io = (
        np.random.choice(cfg.door_open_io)
        if cfg.rand_door_open_io is None
        else cfg.rand_door_open_io
    )
    if door_open_io == "in":
        door_open_io = 1
    elif door_open_io == "out":
        door_open_io = -1
    else:
        raise ValueError(f"Invalid door open direction: {door_open_io}")

    if cfg.randomize_material:
        if cfg.use_preloaded_materials:
            (
                door_frame_material_prim_paths,
                door_panel_material_prim_paths,
                handle_material_prim_paths,
            ) = _call_with_numpy_random_stream(
                visual_rng,
                preload_door_materials,
                stage,
                cfg.preloaded_materials_num_transform,
                cfg.preloaded_materials_num_color,
            )
            wall_material_prim_paths = door_frame_material_prim_paths
        else:
            door_frame_material_prim_paths = cfg.door_frame_material_prim_paths
            door_panel_material_prim_paths = cfg.door_panel_material_prim_paths
            handle_material_prim_paths = cfg.handle_material_prim_paths
            wall_material_prim_paths = cfg.wall_material_prim_paths

    # spawn the prims
    create_prim(prim_path, "Xform")
    root_prim_path = os.path.join(prim_path, cfg.articulation_root_name)
    create_prim(root_prim_path, "Xform")
    add_rigid_body(stage, root_prim_path)
    panel_prim_path = os.path.join(prim_path, "door_panel")
    create_prim(panel_prim_path, "Xform")
    add_rigid_body(stage, panel_prim_path)
    handle_prim_path = os.path.join(prim_path, "door_handle")
    create_prim(handle_prim_path, "Xform")
    add_rigid_body(stage, handle_prim_path)
    grasp_target_prim_path = os.path.join(prim_path, "grasp_target")
    create_prim(grasp_target_prim_path, "Xform")
    add_rigid_body(stage, grasp_target_prim_path)
    add_mass(stage, grasp_target_prim_path, mass=0.001)

    total_width = max(cfg.wall_maximum_clearance_fblr[2], cfg.wall_maximum_clearance_fblr[3]) * 2
    if cfg.frame_side_width_m is not None:
        total_width = door_width + 2.0 * float(cfg.frame_side_width_m)
    total_length = max(cfg.wall_maximum_clearance_fblr[0], cfg.wall_maximum_clearance_fblr[1]) * 2
    wall_total_length = (total_width - door_width) / 2
    half_wall_length = wall_total_length / 2
    half_door_width = door_width / 2
    half_door_height = door_height / 2
    total_wall_height = (
        np.random.uniform(2.4, 3.0)
        if cfg.rand_total_wall_height is None
        else cfg.rand_total_wall_height
    )
    if cfg.frame_side_width_m is not None:
        total_wall_height = door_height + float(cfg.frame_top_height_m)
    half_wall_height = total_wall_height / 2
    gap_width = 0.002
    axle_length = (
        np.random.uniform(0.18, 0.21) if cfg.rand_axle_length is None else cfg.rand_axle_length
    )
    handle_length = (
        np.random.uniform(0.11, 0.14) if cfg.rand_handle_length is None else cfg.rand_handle_length
    )
    hook_length = (
        np.random.uniform(0.04, 0.06) if cfg.rand_hook_length is None else cfg.rand_hook_length
    )
    handle_radius = (
        np.random.uniform(0.011, 0.015)
        if cfg.rand_handle_radius is None
        else cfg.rand_handle_radius
    )

    # spawn the door cover
    covers_prim_path = os.path.join(root_prim_path, "covers")
    create_prim(covers_prim_path, "Scope")
    top_cover_prim_path = os.path.join(root_prim_path, "covers/top_cover")
    door_cover_width = np.random.uniform(0.03, 0.05)
    create_prim(top_cover_prim_path, "Cube")
    set_prim_transform(
        stage,
        top_cover_prim_path,
        (-0.02, 0, door_height + door_cover_width / 2),
        (0, 0, 0),
        (0.06, half_door_width + door_cover_width - gap_width, door_cover_width / 2),
    )

    left_cover_prim_path = os.path.join(root_prim_path, "covers/left_cover")
    create_prim(left_cover_prim_path, "Cube")
    set_prim_transform(
        stage,
        left_cover_prim_path,
        (-0.02, half_door_width + door_cover_width / 2 - gap_width, half_door_height),
        (0, 0, 0),
        (0.06, door_cover_width / 2, half_door_height),
    )

    right_cover_prim_path = os.path.join(root_prim_path, "covers/right_cover")
    create_prim(right_cover_prim_path, "Cube")
    set_prim_transform(
        stage,
        right_cover_prim_path,
        (-0.02, -half_door_width - door_cover_width / 2 + gap_width, half_door_height),
        (0, 0, 0),
        (0.06, door_cover_width / 2, half_door_height),
    )

    # spawn the door frame
    left_frame_prim_path = os.path.join(root_prim_path, "left_frame")
    create_prim(left_frame_prim_path, "Cube")
    set_prim_transform(
        stage,
        left_frame_prim_path,
        (-0.02, half_wall_length + half_door_width, half_wall_height),
        (0, 0, 0),
        (0.05, half_wall_length, half_wall_height),
    )
    add_mass(stage, left_frame_prim_path, mass=100.0)
    add_collider(stage, left_frame_prim_path)

    right_frame_prim_path = os.path.join(root_prim_path, "right_frame")
    create_prim(right_frame_prim_path, "Cube")
    set_prim_transform(
        stage,
        right_frame_prim_path,
        (-0.02, -half_wall_length - half_door_width, half_wall_height),
        (0, 0, 0),
        (0.05, half_wall_length, half_wall_height),
    )
    add_mass(stage, right_frame_prim_path, mass=100.0)
    add_collider(stage, right_frame_prim_path)

    top_frame_prim_path = os.path.join(root_prim_path, "top_frame")
    create_prim(top_frame_prim_path, "Cube")
    set_prim_transform(
        stage,
        top_frame_prim_path,
        (-0.02, 0, (total_wall_height - door_height) / 2 + door_height),
        (0, 0, 0),
        (0.05, half_door_width, (total_wall_height - door_height) / 2),
    )
    add_mass(stage, top_frame_prim_path, mass=100.0)
    add_collider(stage, top_frame_prim_path)

    # spawn the door panel
    panel_shape_prim_path = os.path.join(panel_prim_path, "panel")
    create_prim(panel_shape_prim_path, "Cube")
    set_prim_transform(
        stage,
        panel_shape_prim_path,
        (0, 0, half_door_height),
        (0, 0, 0),
        (float(cfg.panel_thickness_m)/2, half_door_width - gap_width, half_door_height - gap_width),
    )
    add_mass(stage, panel_shape_prim_path, mass=door_weight)
    add_collider(stage, panel_shape_prim_path)
    visual_metadata["subpanels"] = build_frame(
        stage, panel_prim_path, panel_shape_prim_path, door_width, door_height, float(cfg.panel_thickness_m)/2, gap_width,
        visual_rng=visual_rng,
    )

    # spawn the door handle
    # first, transform the handle prim to the door handle location
    set_prim_transform(
        stage,
        handle_prim_path,
        cfg.fitted_handle_local_m or (0, (half_door_width - door_handle_width) * door_open_lr, door_handle_height),
        (0, 0, 0),
        (1.0, 1.0, 1.0),
    )
    axle_prim_path = os.path.join(handle_prim_path, "axle")
    # then, create the axle prim
    create_prim(axle_prim_path, "Cylinder")
    set_prim_transform(stage, axle_prim_path, (0, 0, 0), (0, 90, 0), (1.0, 1.0, 1.0))
    axle_geom: UsdGeom.Cylinder = UsdGeom.Cylinder.Define(stage, axle_prim_path)
    axle_geom.GetRadiusAttr().Set(handle_radius)
    axle_geom.GetHeightAttr().Set(axle_length)
    add_mass(stage, axle_prim_path, mass=0.2)
    add_collider(stage, axle_prim_path)

    # then, create the handle lever prim
    handle_shape_inside_prim_path = os.path.join(handle_prim_path, "handle_inside")
    create_prim(handle_shape_inside_prim_path, "Capsule")
    set_prim_transform(
        stage,
        handle_shape_inside_prim_path,
        (-axle_length / 2, (-handle_length / 2) * door_open_lr, 0),
        (90, 0, 0),
        (1.0, 1.0, 1.0),
    )
    handle_shape_inside_geom: UsdGeom.Capsule = UsdGeom.Capsule.Define(
        stage, handle_shape_inside_prim_path
    )
    handle_shape_inside_geom.GetRadiusAttr().Set(handle_radius)
    handle_shape_inside_geom.GetHeightAttr().Set(handle_length)
    add_mass(stage, handle_shape_inside_prim_path, mass=0.1)
    add_collider(stage, handle_shape_inside_prim_path)

    handle_shape_outside_prim_path = os.path.join(handle_prim_path, "handle_outside")
    create_prim(handle_shape_outside_prim_path, "Capsule")
    set_prim_transform(
        stage,
        handle_shape_outside_prim_path,
        (axle_length / 2, (-handle_length / 2) * door_open_lr, 0),
        (90, 0, 0),
        (1.0, 1.0, 1.0),
    )
    handle_shape_outside_geom: UsdGeom.Capsule = UsdGeom.Capsule.Define(
        stage, handle_shape_outside_prim_path
    )
    handle_shape_outside_geom.GetRadiusAttr().Set(handle_radius)
    handle_shape_outside_geom.GetHeightAttr().Set(handle_length)
    add_mass(stage, handle_shape_outside_prim_path, mass=0.1)
    add_collider(stage, handle_shape_outside_prim_path)

    spawn_hook = np.random.rand() < 0.5 if cfg.rand_spawn_hook is None else cfg.rand_spawn_hook
    if spawn_hook:
        # spawn the hook prim
        hook_inside_prim_path = os.path.join(handle_prim_path, "hook_inside")
        create_prim(hook_inside_prim_path, "Cylinder")
        set_prim_transform(
            stage,
            hook_inside_prim_path,
            (-axle_length / 2 + hook_length / 2, -handle_length * door_open_lr, 0),
            (0, 90, 0),
            (1.0, 1.0, 1.0),
        )
        hook_inside_geom: UsdGeom.Cylinder = UsdGeom.Cylinder.Define(stage, hook_inside_prim_path)
        hook_inside_geom.GetRadiusAttr().Set(handle_radius)
        hook_inside_geom.GetHeightAttr().Set(hook_length)
        add_mass(stage, hook_inside_prim_path, mass=0.05)
        add_collider(stage, hook_inside_prim_path)

        hook_outside_prim_path = os.path.join(handle_prim_path, "hook_outside")
        create_prim(hook_outside_prim_path, "Cylinder")
        set_prim_transform(
            stage,
            hook_outside_prim_path,
            (axle_length / 2 - hook_length / 2, -handle_length * door_open_lr, 0),
            (0, 90, 0),
            (1.0, 1.0, 1.0),
        )
        hook_outside_geom: UsdGeom.Cylinder = UsdGeom.Cylinder.Define(stage, hook_outside_prim_path)
        hook_outside_geom.GetRadiusAttr().Set(handle_radius)
        hook_outside_geom.GetHeightAttr().Set(hook_length)
        add_mass(stage, hook_outside_prim_path, mass=0.05)
        add_collider(stage, hook_outside_prim_path)

    # spawn keyhole
    if np.random.rand() < 0.5:
        keyhole_prim_path = os.path.join(panel_prim_path, "keyhole")
        create_prim(keyhole_prim_path, "Cylinder")
        set_prim_transform(
            stage,
            keyhole_prim_path,
            (
                0,
                (half_door_width - door_handle_width) * door_open_lr,
                door_handle_height + np.random.uniform(0.05, 0.1),
            ),
            (0, 90, 0),
            (1.0, 1.0, 1.0),
        )
        keyhole_geom: UsdGeom.Cylinder = UsdGeom.Cylinder.Define(stage, keyhole_prim_path)
        keyhole_geom.GetRadiusAttr().Set(0.02)
        keyhole_geom.GetHeightAttr().Set(0.07)

    # add articulation
    articulation_root_api = UsdPhysics.ArticulationRootAPI.Apply(
        stage.GetPrimAtPath(root_prim_path)
    )
    stage.GetPrimAtPath(root_prim_path).CreateAttribute(
        "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool
    ).Set(cfg.build_latch)

    hinge_joint_prim_path = os.path.join(root_prim_path, "hinge_joint")
    hinge_joint = UsdPhysics.RevoluteJoint.Define(stage, hinge_joint_prim_path)
    hinge_joint.CreateBody0Rel().SetTargets([root_prim_path])
    hinge_joint.CreateBody1Rel().SetTargets([panel_prim_path])
    hinge_joint.GetAxisAttr().Set("Z")
    hinge_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*(cfg.fitted_hinge_local_m or (0.02, -half_door_width * door_open_lr, 0))))
    # ``in`` doors open away from a robot standing on +X (push), while
    # ``out`` doors open toward it (pull).  The previous implementation
    # ignored door_open_io and therefore generated pull doors only.
    hinge_axis_sign = door_open_lr * door_open_io
    if hinge_axis_sign < 0:
        hinge_joint.CreateLocalRot0Attr().Set(Gf.Quatf(real=0.0, imaginary=(Gf.Vec3f(1, 0, 0))))
    hinge_joint.GetLowerLimitAttr().Set(0.0)
    hinge_joint.GetUpperLimitAttr().Set(float(cfg.hinge_upper_limit_deg))
    resistance_band, hinge_joint_friction, hinge_drive_damping, hinge_drive_max_force = (
        sample_hinge_resistance(cfg)
    )
    if cfg.rand_hinge_joint_friction is not None:
        hinge_joint_friction = cfg.rand_hinge_joint_friction
    if cfg.rand_hinge_drive_damping is not None:
        hinge_drive_damping = cfg.rand_hinge_drive_damping
    if cfg.rand_hinge_drive_max_force is not None:
        hinge_drive_max_force = cfg.rand_hinge_drive_max_force

    physx_hinge_joint = PhysxSchema.PhysxJointAPI.Apply(hinge_joint.GetPrim())
    physx_hinge_joint.CreateJointFrictionAttr().Set(hinge_joint_friction)
    hinge_drive = UsdPhysics.DriveAPI.Apply(hinge_joint.GetPrim(), "angular")
    hinge_drive.GetTargetPositionAttr().Set(0.0)
    hinge_drive.GetTargetVelocityAttr().Set(0.0)
    hinge_drive.GetMaxForceAttr().Set(hinge_drive_max_force)
    hinge_drive.GetDampingAttr().Set(hinge_drive_damping)
    hinge_drive.GetStiffnessAttr().Set(0.0)
    _update_joint_transform(stage, hinge_joint_prim_path, root_prim_path, panel_prim_path)

    handle_joint_prim_path = os.path.join(panel_prim_path, "handle_joint")
    handle_joint = UsdPhysics.RevoluteJoint.Define(stage, handle_joint_prim_path)
    handle_joint.CreateBody0Rel().SetTargets([panel_prim_path])
    handle_joint.CreateBody1Rel().SetTargets([handle_prim_path])
    handle_joint.GetAxisAttr().Set("X")
    handle_joint.CreateLocalPos0Attr().Set(
        Gf.Vec3f(*(cfg.fitted_handle_local_m or (0, (half_door_width - door_handle_width) * door_open_lr, door_handle_height)))
    )
    if door_open_lr == -1:
        handle_joint.CreateLocalRot0Attr().Set(Gf.Quatf(real=0.0, imaginary=(Gf.Vec3f(0, 0, 1))))
    handle_joint.GetLowerLimitAttr().Set(0.0)
    handle_joint.GetUpperLimitAttr().Set(45)
    handle_drive = UsdPhysics.DriveAPI.Apply(handle_joint.GetPrim(), "angular")
    handle_drive.GetTargetPositionAttr().Set(-15.0)
    handle_drive.GetMaxForceAttr().Set(
        np.random.uniform(1.0, 2.0)
        if cfg.rand_handle_drive_max_force is None
        else cfg.rand_handle_drive_max_force
    )
    handle_drive.GetDampingAttr().Set(0.5)
    handle_drive.GetStiffnessAttr().Set(50.0)
    _update_joint_transform(stage, handle_joint_prim_path, panel_prim_path, handle_prim_path)

    # build latch
    if cfg.build_latch:
        latch_x = 0.0
        latch_edge_inset = 0.0
        latch_z = door_handle_height
        latch_link_prim_path = os.path.join(prim_path, "latch_link")
        create_prim(latch_link_prim_path, "Xform")
        set_prim_transform(
            stage,
            latch_link_prim_path,
            (latch_x, (half_door_width - latch_edge_inset) * door_open_lr, latch_z),
            (0, 0, 0),
            (1.0, 1.0, 1.0),
        )
        add_rigid_body(stage, latch_link_prim_path)

        latch_geom_prim_path = os.path.join(latch_link_prim_path, "latch_geom")
        build_latch_bolt(stage, latch_geom_prim_path, door_open_lr, door_open_io)
        build_strike_pocket(
            stage,
            left_frame_prim_path if door_open_lr == 1 else right_frame_prim_path,
            half_door_width,
            half_wall_length,
            half_wall_height,
            door_open_lr,
            door_handle_height,
        )

        latch_joint_prim_path = os.path.join(panel_prim_path, "latch_joint")
        latch_joint = UsdPhysics.PrismaticJoint.Define(stage, latch_joint_prim_path)
        latch_joint.CreateBody0Rel().SetTargets([panel_prim_path])
        latch_joint.CreateBody1Rel().SetTargets([latch_link_prim_path])
        latch_joint.GetAxisAttr().Set("Y")
        latch_joint.CreateLocalPos0Attr().Set(
            Gf.Vec3f(
                latch_x,
                (half_door_width - latch_edge_inset) * door_open_lr,
                latch_z,
            )
        )
        if door_open_lr == 1:
            latch_joint.CreateLocalRot0Attr().Set(Gf.Quatf(real=0.0, imaginary=(Gf.Vec3f(0, 0, 1))))
        latch_joint.GetLowerLimitAttr().Set(0.0)
        latch_joint.GetUpperLimitAttr().Set(0.03)
        latch_mimic_joint = PhysxSchema.PhysxMimicJointAPI.Apply(
            latch_joint.GetPrim(), UsdPhysics.Tokens.rotX
        )
        latch_mimic_joint.GetReferenceJointRel().AddTarget(handle_joint_prim_path)
        latch_mimic_joint.GetGearingAttr().Set(-1.0 * 0.03 / 45.0)
        latch_mimic_joint.GetOffsetAttr().Set(0.0)
        _update_joint_transform(stage, latch_joint_prim_path, panel_prim_path, latch_link_prim_path)

    # adjust grasp target
    set_prim_transform(
        stage,
        grasp_target_prim_path,
        (
            -0.15,
            (half_door_width - door_handle_width - handle_length / 2) * door_open_lr,
            door_handle_height + 0.02,
        ),
        (0, 0, 0),
        (1.0, 1.0, 1.0),
    )
    grasp_target_joint_prim_path = os.path.join(handle_prim_path, "grasp_target_joint")
    grasp_target_joint = UsdPhysics.FixedJoint.Define(stage, grasp_target_joint_prim_path)
    grasp_target_joint.CreateBody0Rel().SetTargets([grasp_target_prim_path])
    grasp_target_joint.CreateBody1Rel().SetTargets([handle_prim_path])
    grasp_target_joint.CreateLocalPos1Attr().Set(
        Gf.Vec3f(-0.15, -handle_length / 2 * door_open_lr, 0.02)
    )
    # _update_joint_transform(stage, grasp_target_joint_prim_path, grasp_target_prim_path, handle_prim_path)

    # set material
    if cfg.randomize_material and door_frame_material_prim_paths and handle_material_prim_paths:
        door_frame_material_prim_path = visual_rng.choice(door_frame_material_prim_paths)
        door_panel_material_prim_path = visual_rng.choice(
            door_panel_material_prim_paths if door_panel_material_prim_paths else door_frame_material_prim_paths
        )
        handle_material_prim_path = visual_rng.choice(handle_material_prim_paths)
        bind_visual_material(left_frame_prim_path, door_frame_material_prim_path, stage)
        bind_visual_material(right_frame_prim_path, door_frame_material_prim_path, stage)
        bind_visual_material(top_frame_prim_path, door_frame_material_prim_path, stage)
        bind_visual_material(panel_prim_path, door_panel_material_prim_path, stage)
        bind_visual_material(handle_prim_path, handle_material_prim_path, stage)
        bind_visual_material(covers_prim_path, handle_material_prim_path, stage)
        visual_metadata.setdefault("materials", {}).update(
            {
                "doorFrame": str(door_frame_material_prim_path),
                "doorPanel": str(door_panel_material_prim_path),
                "handle": str(handle_material_prim_path),
            }
        )

        if cfg.dynamic_material_randomization:
            _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                stage,
                left_frame_prim_path,
                cfg.dynamic_material_randomization_interval,
                door_frame_material_prim_paths,
            )
            _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                stage,
                right_frame_prim_path,
                cfg.dynamic_material_randomization_interval,
                door_frame_material_prim_paths,
            )
            _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                stage,
                top_frame_prim_path,
                cfg.dynamic_material_randomization_interval,
                door_frame_material_prim_paths,
            )
            _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                stage,
                panel_prim_path,
                cfg.dynamic_material_randomization_interval,
                door_panel_material_prim_paths,
            )
            _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                stage,
                handle_prim_path,
                cfg.dynamic_material_randomization_interval,
                handle_material_prim_paths,
            )
            _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                stage,
                covers_prim_path,
                cfg.dynamic_material_randomization_interval,
                handle_material_prim_paths,
            )

    if cfg.native_geometry_binding is not None:
        from gr00t.rl.vlnverse_doors.native_install import install_native_cad
        install_native_cad(stage,prim_path,cfg.native_geometry_binding)
        UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(panel_prim_path)).CreateMassAttr(door_weight)
    elif cfg.source_frame_geometry is not None:
        # Retain the source rebate and jamb dimensions. The generated proxy
        # cubes remain only as parents for the functional latch strike pocket.
        for path in (left_frame_prim_path, right_frame_prim_path, top_frame_prim_path):
            UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).CreateCollisionEnabledAttr(False)
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).CreateVisibilityAttr('invisible')
        UsdGeom.Imageable(stage.GetPrimAtPath(covers_prim_path)).CreateVisibilityAttr('invisible')
        from gr00t.rl.vlnverse_doors.dimensions import install_source_frame
        original_frame = install_source_frame(stage, prim_path, cfg.source_frame_geometry)
        # Use measured leaf body meshes, excluding its old handle and hinges.
        # A single thick bounding cube would fill the source leaf's rebates.
        for child in Usd.PrimRange(stage.GetPrimAtPath(panel_prim_path)):
            if child.IsA(UsdGeom.Gprim):
                UsdGeom.Imageable(child).CreateVisibilityAttr('invisible')
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
        install_source_frame(stage, panel_prim_path, cfg.source_frame_geometry, leaf=True)
        UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(panel_prim_path)).CreateMassAttr(door_weight)
        if cfg.randomize_material and door_frame_material_prim_paths:
            bind_visual_material(original_frame, door_frame_material_prim_path, stage)

    if cfg.articulation_props is not None:
        schemas.modify_articulation_root_properties(prim_path, cfg.articulation_props)

    # skip wall spawning logics
    if cfg.add_walls:
        wall_thickness = 0.05
        half_wall_thickness = wall_thickness / 2

        front = (
            np.random.uniform(
                cfg.wall_minimum_clearance_fblr[0], cfg.wall_maximum_clearance_fblr[0]
            )
            if cfg.rand_front is None
            else cfg.rand_front
        )
        rear = (
            np.random.uniform(
                cfg.wall_minimum_clearance_fblr[1], cfg.wall_maximum_clearance_fblr[1]
            )
            if cfg.rand_rear is None
            else cfg.rand_rear
        )
        left_front = (
            np.random.uniform(
                cfg.wall_minimum_clearance_fblr[2], cfg.wall_maximum_clearance_fblr[2]
            )
            if cfg.rand_left_front is None
            else cfg.rand_left_front
        )
        right_front = (
            np.random.uniform(
                cfg.wall_minimum_clearance_fblr[3], cfg.wall_maximum_clearance_fblr[3]
            )
            if cfg.rand_right_front is None
            else cfg.rand_right_front
        )
        left_rear = (
            np.random.uniform(
                cfg.wall_minimum_clearance_fblr[2], cfg.wall_maximum_clearance_fblr[2]
            )
            if cfg.rand_left_rear is None
            else cfg.rand_left_rear
        )
        right_rear = (
            np.random.uniform(
                cfg.wall_minimum_clearance_fblr[3], cfg.wall_maximum_clearance_fblr[3]
            )
            if cfg.rand_right_rear is None
            else cfg.rand_right_rear
        )

        # build front wall
        front_wall_prim_path = os.path.join(root_prim_path, "front_wall")
        create_prim(front_wall_prim_path, "Cube")
        set_prim_transform(
            stage,
            front_wall_prim_path,
            (-front, 0, total_wall_height / 2),
            (0, 0, 0),
            (half_wall_thickness, total_width / 2, total_wall_height / 2),
        )
        add_mass(stage, front_wall_prim_path, mass=100.0)
        add_collider(stage, front_wall_prim_path)

        # build rear wall
        rear_wall_prim_path = os.path.join(root_prim_path, "rear_wall")
        create_prim(rear_wall_prim_path, "Cube")
        set_prim_transform(
            stage,
            rear_wall_prim_path,
            (rear, 0, total_wall_height / 2),
            (0, 0, 0),
            (half_wall_thickness, total_width / 2, total_wall_height / 2),
        )
        add_mass(stage, rear_wall_prim_path, mass=100.0)
        add_collider(stage, rear_wall_prim_path)

        # build left front wall
        left_front_wall_prim_path = os.path.join(root_prim_path, "left_front_wall")
        create_prim(left_front_wall_prim_path, "Cube")
        set_prim_transform(
            stage,
            left_front_wall_prim_path,
            (-total_length / 4, left_front, total_wall_height / 2),
            (0, 0, 0),
            (total_length / 4, half_wall_thickness, total_wall_height / 2),
        )
        add_mass(stage, left_front_wall_prim_path, mass=100.0)
        add_collider(stage, left_front_wall_prim_path)

        # build right front wall
        right_front_wall_prim_path = os.path.join(root_prim_path, "right_front_wall")
        create_prim(right_front_wall_prim_path, "Cube")
        set_prim_transform(
            stage,
            right_front_wall_prim_path,
            (-total_length / 4, -right_front, total_wall_height / 2),
            (0, 0, 0),
            (total_length / 4, half_wall_thickness, total_wall_height / 2),
        )
        add_mass(stage, right_front_wall_prim_path, mass=100.0)
        add_collider(stage, right_front_wall_prim_path)

        # build left rear wall
        left_rear_wall_prim_path = os.path.join(root_prim_path, "left_rear_wall")
        create_prim(left_rear_wall_prim_path, "Cube")
        set_prim_transform(
            stage,
            left_rear_wall_prim_path,
            (total_length / 4, left_rear, total_wall_height / 2),
            (0, 0, 0),
            (total_length / 4, half_wall_thickness, total_wall_height / 2),
        )
        add_mass(stage, left_rear_wall_prim_path, mass=100.0)
        add_collider(stage, left_rear_wall_prim_path)

        # build right rear wall
        right_rear_wall_prim_path = os.path.join(root_prim_path, "right_rear_wall")
        create_prim(right_rear_wall_prim_path, "Cube")
        set_prim_transform(
            stage,
            right_rear_wall_prim_path,
            (total_length / 4, -right_rear, total_wall_height / 2),
            (0, 0, 0),
            (total_length / 4, half_wall_thickness, total_wall_height / 2),
        )
        add_mass(stage, right_rear_wall_prim_path, mass=100.0)
        add_collider(stage, right_rear_wall_prim_path)

        # set material
        if cfg.randomize_material and wall_material_prim_paths:
            bind_visual_material(
                front_wall_prim_path, visual_rng.choice(wall_material_prim_paths), stage
            )
            bind_visual_material(
                rear_wall_prim_path, visual_rng.choice(wall_material_prim_paths), stage
            )
            bind_visual_material(
                left_front_wall_prim_path, visual_rng.choice(wall_material_prim_paths), stage
            )
            bind_visual_material(
                right_front_wall_prim_path, visual_rng.choice(wall_material_prim_paths), stage
            )
            bind_visual_material(
                left_rear_wall_prim_path, visual_rng.choice(wall_material_prim_paths), stage
            )
            bind_visual_material(
                right_rear_wall_prim_path, visual_rng.choice(wall_material_prim_paths), stage
            )

            if cfg.dynamic_material_randomization:
                _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                    stage,
                    front_wall_prim_path,
                    cfg.dynamic_material_randomization_interval,
                    wall_material_prim_paths,
                )
                _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                    stage,
                    rear_wall_prim_path,
                    cfg.dynamic_material_randomization_interval,
                    wall_material_prim_paths,
                )
                _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                    stage,
                    left_front_wall_prim_path,
                    cfg.dynamic_material_randomization_interval,
                    wall_material_prim_paths,
                )
                _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                    stage,
                    right_front_wall_prim_path,
                    cfg.dynamic_material_randomization_interval,
                    wall_material_prim_paths,
                )
                _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                    stage,
                    left_rear_wall_prim_path,
                    cfg.dynamic_material_randomization_interval,
                    wall_material_prim_paths,
                )
                _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                    stage,
                    right_rear_wall_prim_path,
                    cfg.dynamic_material_randomization_interval,
                    wall_material_prim_paths,
                )

    if cfg.add_ceiling:
        # spawn the ceiling
        ceiling_prim_path = os.path.join(root_prim_path, "ceiling")
        create_prim(ceiling_prim_path, "Cube")
        set_prim_transform(
            stage,
            ceiling_prim_path,
            (0, 0, total_wall_height + half_wall_thickness),
            (0, 0, 0),
            (total_length / 2, total_width / 2, half_wall_thickness),
        )
        if cfg.randomize_material and wall_material_prim_paths:
            bind_visual_material(
                ceiling_prim_path, visual_rng.choice(wall_material_prim_paths), stage
            )

    if cfg.add_floors:
        # build floor visual
        front_floor_prim_path = os.path.join(root_prim_path, "front_floor")
        create_plane(stage, front_floor_prim_path, (total_length / 2, total_width))
        set_prim_transform(
            stage, front_floor_prim_path, (-total_length / 4, 0, 0.001), (0, 0, 0), (1.0, 1.0, 1.0)
        )

        rear_floor_prim_path = os.path.join(root_prim_path, "rear_floor")
        create_plane(stage, rear_floor_prim_path, (total_length / 2, total_width))
        set_prim_transform(
            stage, rear_floor_prim_path, (total_length / 4, 0, 0.001), (0, 0, 0), (1.0, 1.0, 1.0)
        )

        if cfg.randomize_material and wall_material_prim_paths:
            front_floor_material = visual_rng.choice(wall_material_prim_paths)
            rear_floor_material = visual_rng.choice(wall_material_prim_paths)
            bind_visual_material(
                front_floor_prim_path, front_floor_material, stage
            )
            bind_visual_material(
                rear_floor_prim_path, rear_floor_material, stage
            )
            visual_metadata.setdefault("materials", {}).update(
                {
                    "frontFloor": str(front_floor_material),
                    "rearFloor": str(rear_floor_material),
                }
            )

            if cfg.dynamic_material_randomization:
                _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                    stage,
                    front_floor_prim_path,
                    cfg.dynamic_material_randomization_interval,
                    wall_material_prim_paths,
                )
                _call_with_numpy_random_stream(visual_rng, MR.add_to_prim,
                    stage,
                    rear_floor_prim_path,
                    cfg.dynamic_material_randomization_interval,
                    wall_material_prim_paths,
                )

    if cfg.add_lights:
        from pxr import UsdLux

        light_rng = np.random.RandomState(
            (int(cfg.visual_random_seed) ^ 0x6C8E9CF5) % (2**32)
            if cfg.visual_random_seed is not None else int(visual_rng.randint(2**32))
        )
        environment_path = prim_path.rsplit("/", 1)[0]

        def link_light(light_path):
            light = UsdLux.LightAPI(stage.GetPrimAtPath(light_path))
            for collection in (light.GetLightLinkCollectionAPI(), light.GetShadowLinkCollectionAPI()):
                collection.CreateIncludeRootAttr(False)
                collection.CreateIncludesRel().SetTargets([environment_path])

        dome_path = os.path.join(root_prim_path, "ambient_light")
        dome = UsdLux.DomeLight.Define(stage, dome_path)
        ambient_intensity = float(light_rng.uniform(300, 1800))
        ambient_temperature = float(light_rng.uniform(3000, 7500))
        dome.CreateIntensityAttr(ambient_intensity)
        dome.CreateEnableColorTemperatureAttr(True)
        dome.CreateColorTemperatureAttr(ambient_temperature)
        link_light(dome_path)
        visual_metadata["lights"]["ambient"] = {
            "primPath": dome_path, "intensity": ambient_intensity,
            "temperatureK": ambient_temperature, "scope": "episode_environment",
        }
        if not cfg.add_walls:
            front = float(
                light_rng.uniform(
                    cfg.wall_minimum_clearance_fblr[0],
                    cfg.wall_maximum_clearance_fblr[0],
                )
            )
            rear = float(
                light_rng.uniform(
                    cfg.wall_minimum_clearance_fblr[1],
                    cfg.wall_maximum_clearance_fblr[1],
                )
            )
            left_front = float(
                light_rng.uniform(
                    cfg.wall_minimum_clearance_fblr[2],
                    cfg.wall_maximum_clearance_fblr[2],
                )
            )
            right_front = float(
                light_rng.uniform(
                    cfg.wall_minimum_clearance_fblr[3],
                    cfg.wall_maximum_clearance_fblr[3],
                )
            )
            left_rear = float(
                light_rng.uniform(
                    cfg.wall_minimum_clearance_fblr[2],
                    cfg.wall_maximum_clearance_fblr[2],
                )
            )
            right_rear = float(
                light_rng.uniform(
                    cfg.wall_minimum_clearance_fblr[3],
                    cfg.wall_maximum_clearance_fblr[3],
                )
            )
        # build lights
        front_light_prim_path = os.path.join(root_prim_path, "front_light")
        front_light_temperature = float(light_rng.uniform(3000, 7500))
        front_light_intensity = float(light_rng.uniform(500, 5000))
        front_light_position = (
            -front * float(light_rng.uniform(0.2, 0.8)),
            light_rng.uniform(-right_front + 0.5, left_front - 0.5) / 2,
            total_wall_height - 0.05,
        )
        create_rect_light(
            stage,
            front_light_prim_path,
            (1.2, 0.6),
            temperature=front_light_temperature,
            intensity=front_light_intensity,
        )
        set_prim_transform(
            stage,
            front_light_prim_path,
            front_light_position,
            (float(light_rng.uniform(-15, 15)), float(light_rng.uniform(-15, 15)), float(light_rng.uniform(-180, 180))),
            (1.0, 1.0, 1.0),
        )
        link_light(front_light_prim_path)
        visual_metadata.setdefault("lights", {})["front"] = {
                "primPath": front_light_prim_path,
                "size": [1.2, 0.6],
                "position": [float(value) for value in front_light_position],
                "temperatureK": front_light_temperature,
                "intensity": front_light_intensity,
            }

        rear_light_prim_path = os.path.join(root_prim_path, "rear_light")
        rear_light_temperature = float(light_rng.uniform(3000, 7500))
        rear_light_intensity = float(light_rng.uniform(500, 5000))
        rear_light_position = (
            rear * float(light_rng.uniform(0.2, 0.8)),
            light_rng.uniform(-right_rear + 0.5, left_rear - 0.5) / 2,
            total_wall_height - 0.05,
        )
        create_rect_light(
            stage,
            rear_light_prim_path,
            (1.2, 0.6),
            temperature=rear_light_temperature,
            intensity=rear_light_intensity,
        )
        set_prim_transform(
            stage,
            rear_light_prim_path,
            rear_light_position,
            (float(light_rng.uniform(-15, 15)), float(light_rng.uniform(-15, 15)), float(light_rng.uniform(-180, 180))),
            (1.0, 1.0, 1.0),
        )
        link_light(rear_light_prim_path)
        visual_metadata.setdefault("lights", {})["rear"] = {
                "primPath": rear_light_prim_path,
                "size": [1.2, 0.6],
                "position": [float(value) for value in rear_light_position],
                "temperatureK": rear_light_temperature,
                "intensity": rear_light_intensity,
            }

    visual_metadata = {
        key: value
        for key, value in visual_metadata.items()
        if value != {}
    }

    # encode some metadata
    metadata_key = "customData"
    metadata_value = {
        "doorWidth": door_width,
        "doorHeight": door_height,
        "doorHandleHeight": door_handle_height,
        "doorHandleWidth": door_handle_width,
        "doorWeight": door_weight,
        "doorHandleType": door_handle_type,
        "doorOpenLR": door_open_lr,
        "doorOpenIO": door_open_io,
        "totalWallHeight": total_wall_height,
        "axleLength": axle_length,
        "handleLength": handle_length,
        "hookLength": hook_length,
        "handleRadius": handle_radius,
        "spawnHook": spawn_hook,
        "hingeResistanceBand": resistance_band,
        "hingeJointFriction": physx_hinge_joint.GetJointFrictionAttr().Get(),
        "hingeDriveMaxForce": hinge_drive.GetMaxForceAttr().Get(),
        "hingeDriveDamping": hinge_drive.GetDampingAttr().Get(),
        "hingeDriveStiffness": hinge_drive.GetStiffnessAttr().Get(),
        "handleDriveMaxForce": handle_drive.GetMaxForceAttr().Get(),
        "latchModel": LATCH_MODEL if cfg.build_latch else "none",
        "visual": visual_metadata,
    }
    if cfg.add_walls:
        metadata_value["front"] = front
        metadata_value["rear"] = rear
        metadata_value["leftFront"] = left_front
        metadata_value["rightFront"] = right_front
        metadata_value["leftRear"] = left_rear
        metadata_value["rightRear"] = right_rear

    write_custom_data_to_prim(stage, prim_path, metadata_value)

    if translation is None:
        translation = cfg.fitted_position or (0.0, 0.0, 0.0)
    if orientation is None:
        orientation = cfg.fitted_orientation or (1.0, 0.0, 0.0, 0.0)
    set_prim_transform(
        stage,
        prim_path,
        translation=translation,
        rotation=Rotation(*orientation).to_euler_xyz(degrees=True),
        scale=(1.0, 1.0, 1.0),
    )
    if cfg.source_asset_snapshot is not None:
        _restore_source_asset_snapshot(
            stage,
            prim_path,
            cfg.source_asset_snapshot,
            cfg.source_asset_inherited_snapshot,
        )

    return prim_utils.get_prim_at_path(root_prim_path)


def preload_door_materials(
    stage: Usd.Stage, random_transform_each_num: int = 1, random_color_each_num: int = 1
):
    def local_material(relative_path: str) -> str:
        path = LOCAL_MATERIALS_ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Door material is missing: {path}")
        return str(path)

    textured_material_list = [
        local_material("Base/Wood/Ash.mdl"),
        local_material("Base/Wood/Ash_Planks.mdl"),
        local_material("Base/Wood/Bamboo.mdl"),
        local_material("Base/Wood/Bamboo_Planks.mdl"),
        local_material("Base/Wood/Beadboard.mdl"),
        local_material("Base/Wood/Birch.mdl"),
        local_material("Base/Wood/Birch_Planks.mdl"),
        local_material("Base/Wood/Cherry.mdl"),
        local_material("Base/Wood/Cherry_Planks.mdl"),
        local_material("Base/Wood/Cork.mdl"),
        local_material("Base/Wood/Mahogany.mdl"),
        local_material("Base/Wood/Mahogany_Planks.mdl"),
        local_material("Base/Wood/Oak.mdl"),
        local_material("Base/Wood/Oak_Planks.mdl"),
        local_material("Base/Wood/Parquet_Floor.mdl"),
        local_material("Base/Wood/Plywood.mdl"),
        local_material("Base/Wood/Timber.mdl"),
        local_material("Base/Wood/Timber_Cladding.mdl"),
        local_material("Base/Wood/Walnut.mdl"),
        local_material("Base/Wood/Walnut_Planks.mdl"),
        local_material("Base/Plastics/Plastic.mdl"),
        local_material("Base/Plastics/Plastic_ABS.mdl"),
        local_material("Base/Plastics/Rubber_Smooth.mdl"),
        local_material("Base/Plastics/Veneer_OU_Walnut.mdl"),
        local_material("Base/Plastics/Veneer_UX_Walnut_Cherry.mdl"),
        local_material("Base/Plastics/Veneer_Z5_Maple.mdl"),
        local_material("Base/Plastics/Vinyl.mdl"),
    ]

    random_color_material_list = [
        local_material("Base/Miscellaneous/Paint_Gloss.mdl"),
        local_material("Base/Miscellaneous/Paint_Gloss_Finish.mdl"),
        local_material("Base/Miscellaneous/Paint_Matte.mdl"),
        local_material("Base/Miscellaneous/Paint_Matte_Finish.mdl"),
        local_material("Base/Miscellaneous/Paint_Satin.mdl"),
        local_material("Base/Miscellaneous/Paint_Satin_Finish.mdl"),
    ]

    metallic_material_list = [
        local_material("Base/Metals/Aluminum_Anodized.mdl"),
        local_material("Base/Metals/Aluminum_Anodized_Black.mdl"),
        local_material("Base/Metals/Aluminum_Anodized_Blue.mdl"),
        local_material("Base/Metals/Aluminum_Anodized_Charcoal.mdl"),
        local_material("Base/Metals/Aluminum_Anodized_Red.mdl"),
        local_material("Base/Metals/Aluminum_Cast.mdl"),
        local_material("Base/Metals/Aluminum_Polished.mdl"),
        local_material("Base/Metals/Brass.mdl"),
        local_material("Base/Metals/Bronze.mdl"),
        local_material("Base/Metals/Brushed_Antique_Copper.mdl"),
        local_material("Base/Metals/Cast_Metal_Silver_Vein.mdl"),
        local_material("Base/Metals/Chrome.mdl"),
        local_material("Base/Metals/Copper.mdl"),
        local_material("Base/Metals/CorrugatedMetal.mdl"),
        local_material("Base/Metals/Gold.mdl"),
        local_material("Base/Metals/Iron.mdl"),
        local_material("Base/Metals/Metal_Door.mdl"),
        local_material("Base/Metals/Metal_Seamed_Roof.mdl"),
        local_material("Base/Metals/RustedMetal.mdl"),
        local_material("Base/Metals/Silver.mdl"),
        local_material("Base/Metals/Steel_Blued.mdl"),
        local_material("Base/Metals/Steel_Carbon.mdl"),
        local_material("Base/Metals/Steel_Cast.mdl"),
        local_material("Base/Metals/Steel_Stainless.mdl"),
    ]

    door_frame_material_prim_paths = preload_materials(
        stage,
        textured_material_list,
        "/World/Looks/DoorFrameMaterials",
        random_transform_each_num=random_transform_each_num,
        random_color_material_list=random_color_material_list,
        random_color_each_num=random_color_each_num,
    )
    door_panel_material_prim_paths = preload_materials(
        stage,
        [local_material(path) for path in (
            "Base/Wood/Oak.mdl", "Base/Wood/Walnut.mdl",
            "Base/Wood/Mahogany.mdl", "Base/Wood/Birch.mdl",
            "Base/Wood/Cherry.mdl", "Base/Wood/Plywood.mdl",
            "Base/Plastics/Veneer_OU_Walnut.mdl",
            "Base/Metals/Metal_Door.mdl",
        )],
        "/World/Looks/DoorPanelMaterials",
        random_transform_each_num=random_transform_each_num,
        random_color_material_list=random_color_material_list,
        random_color_each_num=random_color_each_num,
    )
    handle_material_prim_paths = preload_materials(
        stage,
        metallic_material_list,
        "/World/Looks/HandleMaterials",
        random_transform_each_num=random_transform_each_num,
    )

    return (
        door_frame_material_prim_paths,
        door_panel_material_prim_paths,
        handle_material_prim_paths,
    )


def get_deterministic_door_config(cfg: DoorSpawnerCfg, metadata: dict) -> DoorSpawnerCfg:
    cfg.rand_door_width = metadata["doorWidth"]
    cfg.rand_door_height = metadata["doorHeight"]
    cfg.rand_door_handle_height = metadata["doorHandleHeight"]
    cfg.rand_door_handle_width = metadata["doorHandleWidth"]
    cfg.rand_door_weight = metadata["doorWeight"]
    cfg.rand_door_handle_type = metadata["doorHandleType"]
    cfg.rand_door_open_lr = metadata["doorOpenLR"]
    cfg.rand_door_open_io = metadata["doorOpenIO"]
    cfg.rand_total_wall_height = metadata["totalWallHeight"]
    cfg.rand_axle_length = metadata["axleLength"]
    cfg.rand_handle_length = metadata["handleLength"]
    cfg.rand_hook_length = metadata["hookLength"]
    cfg.rand_handle_radius = metadata["handleRadius"]
    cfg.rand_spawn_hook = metadata["spawnHook"]
    cfg.rand_hinge_joint_friction = metadata.get("hingeJointFriction", 0.0)
    cfg.rand_hinge_drive_max_force = metadata["hingeDriveMaxForce"]
    cfg.rand_hinge_drive_damping = metadata.get("hingeDriveDamping", 50.0)
    cfg.rand_hinge_drive_stiffness = 0.0
    cfg.rand_handle_drive_max_force = metadata["handleDriveMaxForce"]

    if cfg.add_walls:
        cfg.rand_front = metadata["front"]
        cfg.rand_rear = metadata["rear"]
        cfg.rand_left_front = metadata["leftFront"]
        cfg.rand_right_front = metadata["rightFront"]
        cfg.rand_left_rear = metadata["leftRear"]
        cfg.rand_right_rear = metadata["rightRear"]
    return cfg


def build_frame(
    stage: Usd.Stage,
    door_panel_prim_path: str,
    door_panel_geom_prim_path: str,
    width: float,
    height: float,
    thickness: float,
    gap_width: float,
    *,
    visual_rng: np.random.RandomState,
):
    width = width - 2 * gap_width
    height = height - 2 * gap_width
    frame_width = np.random.uniform(0.04, 0.08)
    num_subpanels = np.random.randint(0, 5)
    if num_subpanels <= 2:
        frame_width = np.random.uniform(0.1, 0.15)
    reserve_bottom = np.random.uniform(0.0, 0.15)

    if num_subpanels == 0:
        # Author the visible purpose so replay cannot retain a provisional guide override.
        UsdGeom.Imageable(stage.GetPrimAtPath(door_panel_geom_prim_path)).CreatePurposeAttr().Set(
            UsdGeom.Tokens.default_
        )
        return {"count": 0, "opaque": {}}
    else:
        door_panel_geom: UsdGeom.Cube = UsdGeom.Cube.Define(stage, door_panel_geom_prim_path)
        door_panel_geom.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)

    subpanel_height = (height - reserve_bottom - (num_subpanels + 1) * frame_width) / num_subpanels
    subpanel_width = width - 2 * frame_width

    half_width = width / 2
    half_frame_width = frame_width / 2
    half_thickness = thickness / 2
    half_subpanel_width = subpanel_width / 2
    half_height = height / 2
    opaque = visual_rng.random_sample(num_subpanels) < 0.5

    for i in range(num_subpanels):
        subpanel_top_frame_prim_path = os.path.join(door_panel_prim_path, f"subpanel_{i}_top_frame")
        create_prim(subpanel_top_frame_prim_path, "Cube")
        top_panel_trans_z = height - (subpanel_height + frame_width) * i - half_frame_width
        set_prim_transform(
            stage,
            subpanel_top_frame_prim_path,
            (0, 0, top_panel_trans_z + gap_width),
            (0, 0, 0),
            (half_thickness, half_subpanel_width, half_frame_width),
        )

        # Visual-only infill: the original full-panel collider remains unchanged.
        infill_path = os.path.join(door_panel_prim_path, f"subpanel_{i}_infill")
        create_prim(infill_path, "Cube")
        set_prim_transform(
            stage,
            infill_path,
            (0, 0, top_panel_trans_z - half_frame_width - subpanel_height / 2 + gap_width),
            (0, 0, 0),
            (half_thickness, half_subpanel_width, subpanel_height / 2),
        )
        UsdGeom.Imageable(stage.GetPrimAtPath(infill_path)).CreateVisibilityAttr().Set(
            UsdGeom.Tokens.inherited if opaque[i] else UsdGeom.Tokens.invisible
        )

        if i == num_subpanels - 1:
            subpanel_bottom_frame_prim_path = os.path.join(
                door_panel_prim_path, f"subpanel_{i}_bottom_frame"
            )
            create_prim(subpanel_bottom_frame_prim_path, "Cube")
            bottom_panel_trans_z = (
                height
                - (subpanel_height + frame_width) * i
                - frame_width
                - subpanel_height
                - half_frame_width
            )
            set_prim_transform(
                stage,
                subpanel_bottom_frame_prim_path,
                (0, 0, bottom_panel_trans_z + gap_width),
                (0, 0, 0),
                (half_thickness, half_subpanel_width, half_frame_width),
            )
            reserve_bottom_frame_prim_path = os.path.join(
                door_panel_prim_path, "reserve_bottom_frame"
            )
            create_prim(reserve_bottom_frame_prim_path, "Cube")
            reserve_bottom_frame_trans_z = reserve_bottom / 2 + gap_width
            set_prim_transform(
                stage,
                reserve_bottom_frame_prim_path,
                (0, 0, reserve_bottom_frame_trans_z),
                (0, 0, 0),
                (half_thickness, half_subpanel_width, reserve_bottom / 2),
            )

    left_frame_prim_path = os.path.join(door_panel_prim_path, "left_frame")
    create_prim(left_frame_prim_path, "Cube")
    set_prim_transform(
        stage,
        left_frame_prim_path,
        (0, half_width - half_frame_width, half_height + gap_width),
        (0, 0, 0),
        (half_thickness, half_frame_width, half_height),
    )

    right_frame_prim_path = os.path.join(door_panel_prim_path, "right_frame")
    create_prim(right_frame_prim_path, "Cube")
    set_prim_transform(
        stage,
        right_frame_prim_path,
        (0, -half_width + half_frame_width, half_height + gap_width),
        (0, 0, 0),
        (half_thickness, half_frame_width, half_height),
    )
    return {
        "count": int(num_subpanels),
        "opaque": {f"panel_{i}": bool(value) for i, value in enumerate(opaque)},
    }
