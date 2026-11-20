"""Collision geometry and vectorized geometric metrics for AutoOpen."""

from gr00t.rl.robot_control.geometry import (
    ROBOT_COLLIDER_SPECS,
    _read_collider_points,
    _quat_rotate_np,
    _quat_rotate_inverse_np,
)

import math

import numpy as np
import torch

from gr00t.rl.robot_control.utils import as_numpy as _as_np
from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.utils.batch_invariant_math import (
    fixed_dot,
)

HANDLE_AXLE_MARGIN_MIN_M = 0.020
HANDLE_FREE_MARGIN_MIN_M = 0.010
HANDLE_AXLE_TARGET_MARGIN_M = 0.025
HANDLE_FREE_TARGET_MARGIN_M = 0.015

# Fingertip geometry anchors grasp targets; contact classification needs the
# complete rigid-body collision surface, including the pocket backstop.


def _resolved_door_prim_path(env, env_id):
    """Return the scene-owned door root path for one environment."""
    resolver = getattr(env.door, "prim_path_for_env", None)
    if resolver is not None:
        return str(resolver(int(env_id)))
    return f"/World/envs/env_{int(env_id)}/door"


def _matrix_to_quat_np(matrix):
    m = np.asarray(matrix, dtype=np.float32)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        quat = np.array(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        )
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        quat = np.array(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        )
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        quat = np.array(
            [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        )
    quat = quat.astype(np.float32)
    return quat / max(float(np.linalg.norm(quat)), 1.0e-8)


def _door_gap_angle(hinge_to_free_edge, panel_thickness, clearance):
    """Return the opening angle that leaves ``clearance`` at the free jamb.

    In the horizontal section, the free door corner retreats by
    ``L * (1 - cos(theta))`` while the rotated panel thickness still protrudes
    by ``t * sin(theta)``.  Solve their difference for the requested gap.
    """
    length = float(hinge_to_free_edge)
    thickness = float(panel_thickness)
    requested_gap = float(clearance)
    if length <= 0.0 or thickness <= 0.0 or requested_gap < 0.0:
        raise ValueError(
            "door gap geometry requires positive length/thickness and non-negative clearance"
        )

    lower = 2.0 * math.atan2(thickness, length)
    upper = 0.5 * math.pi
    if length * (1.0 - math.cos(upper)) - thickness * math.sin(upper) < requested_gap:
        raise ValueError("requested door gap is unreachable before 90 degrees")
    for _ in range(64):
        angle = 0.5 * (lower + upper)
        gap = length * (1.0 - math.cos(angle)) - thickness * math.sin(angle)
        if gap < requested_gap:
            lower = angle
        else:
            upper = angle
    return 0.5 * (lower + upper)


def _stage_robot_root(stage, env_id=0):
    env_prefix = f"/World/envs/env_{int(env_id)}/"
    candidates = []
    for prim in stage.Traverse():
        name = prim.GetName().lower()
        if name in {"robot", "b2z1", "b2_description"}:
            path = str(prim.GetPath())
            if path.startswith(env_prefix):
                candidates.append(prim)
    return candidates[0] if candidates else None


def _quat_rotate_points_torch(quaternion_wxyz, points):
    """Rotate one point cloud per quaternion with float32 Isaac semantics."""
    vector = quaternion_wxyz[:, None, 1:]
    scalar = quaternion_wxyz[:, None, :1]
    points = points.expand(quaternion_wxyz.shape[0], -1, -1)
    first_cross = torch.cross(vector, points, dim=-1)
    return points + 2.0 * (scalar * first_cross + torch.cross(vector, first_cross, dim=-1))


def initial_approach_clearance_gpu(state, cache):
    """Measure initial closed jaws and only enlarge the nominal approach."""
    roots = state["root_states"].to(torch.float64)
    bodies = state["robot_body_state_w"].to(torch.float64)
    fixed_pose = bodies[:, cache["fixed_body_idx"], :7]
    moving_pose = bodies[:, cache["moving_body_idx"], :7]
    fixed = (
        _quat_rotate_points_torch(fixed_pose[:, 3:7], cache["fixed_points"].double())
        + fixed_pose[:, None, :3]
    )
    moving = (
        _quat_rotate_points_torch(moving_pose[:, 3:7], cache["moving_points"].double())
        + moving_pose[:, None, :3]
    )
    lower = torch.minimum(fixed[..., 2].amin(1), moving[..., 2].amin(1))
    upper = torch.maximum(fixed[..., 2].amax(1), moving[..., 2].amax(1))
    inverse = roots[:, 3:7].clone()
    inverse[:, 1:] *= -1
    fixed_local = _quat_rotate_points_torch(inverse, fixed - roots[:, None, :3])
    moving_local = _quat_rotate_points_torch(inverse, moving - roots[:, None, :3])
    front = torch.maximum(fixed_local[..., 0].amax(1), moving_local[..., 0].amax(1))
    handle = state["door_body_state_w"][:, cache["handle_body_idx"], :7].double()
    center = (
        handle[:, :3]
        + _quat_rotate_points_torch(handle[:, 3:7], cache["handle_center_local"].double()[:, None])[
            :, 0
        ]
    )
    axis = _quat_rotate_points_torch(handle[:, 3:7], cache["handle_axis_local"].double()[:, None])[
        :, 0
    ]
    half_height = (
        cache["handle_half_length"].double() * axis[:, 2].abs() + cache["handle_radius"].double()
    )
    handle_lower, handle_upper = center[:, 2] - half_height, center[:, 2] + half_height
    gap = torch.maximum(handle_lower - upper, lower - handle_upper).clamp_min(0.0)
    near = gap < 0.02
    distance = torch.where(near, (front + 0.02).clamp_min(0.85), torch.full_like(front, 0.85))
    return dict(
        height_gap_m=gap,
        gripper_front_m=front,
        approach_distance_m=distance,
        height_near=near,
        enlarged=distance > 0.85,
        gripper_lower_z_m=lower,
        gripper_upper_z_m=upper,
        handle_lower_z_m=handle_lower,
        handle_upper_z_m=handle_upper,
    )


def _make_batched_geometry_cache(controllers, device):
    first = controllers[0]
    for controller in controllers[1:]:
        if (
            controller.fixed_finger_body_idx != first.fixed_finger_body_idx
            or controller.moving_finger_body_idx != first.moving_finger_body_idx
            or controller.handle_body_idx != first.handle_body_idx
            or controller.panel_body_idx != first.panel_body_idx
            or controller.hinge_idx != first.hinge_idx
        ):
            raise RuntimeError("batched geometry requires common body indices")
    tcp_idx = next(
        index for index, name in enumerate(first.env.body_names) if name.lower() == "gripper_link"
    )

    def stacked(name, dtype=torch.float32):
        return torch.as_tensor(
            np.stack([np.asarray(getattr(controller, name)) for controller in controllers]),
            dtype=dtype,
            device=device,
        )

    geometry = first.center_geometry
    return {
        "fixed_body_idx": first.fixed_finger_body_idx,
        "moving_body_idx": first.moving_finger_body_idx,
        "handle_body_idx": first.handle_body_idx,
        "panel_body_idx": first.panel_body_idx,
        "hinge_idx": first.hinge_idx,
        "tcp_body_idx": tcp_idx,
        "fixed_convex_parts": tuple(torch.as_tensor(p,device=device) for p in geometry.get('fixed_contact_surfaces',geometry['fixed_finger']).convex_parts_body),
        "moving_convex_parts": tuple(torch.as_tensor(p,device=device) for p in geometry.get('moving_contact_surfaces',geometry['moving_finger']).convex_parts_body),
        "fixed_points": torch.as_tensor(geometry["fixed_finger"].points_body, device=device),
        "moving_points": torch.as_tensor(geometry["moving_finger"].points_body, device=device),
        "handle_center_local": stacked("handle_collider_center_local"),
        "handle_axis_local": stacked("handle_axis_local"),
        "handle_free_axis_local": stacked("handle_free_axis_local"),
        "door_normal": stacked("door_normal"),
        "handle_radius": torch.as_tensor(
            [
                max((controller.handle_upper_z - controller.handle_lower_z) * 0.5, 1.0e-4)
                for controller in controllers
            ],
            dtype=torch.float32,
            device=device,
        ),
        "handle_half_length": torch.as_tensor(
            [controller.handle_half_length for controller in controllers],
            dtype=torch.float32,
            device=device,
        ),
        "panel_half_thickness": torch.as_tensor(
            [controller.panel_half_thickness for controller in controllers],
            dtype=torch.float32,
            device=device,
        ),
        "hinge_axis_sign": torch.as_tensor(
            [controller.hinge_axis_sign for controller in controllers],
            dtype=torch.float32,
            device=device,
        ),
    }


def _batched_panel_finger_clearance_gpu(state, cache, env_ids, *, normal_sign=None, surface_world=None):
    """Compute panel-to-finger clearance for selected rows on the GPU."""
    device = state["robot_body_state_w"].device
    rows = torch.as_tensor(env_ids, dtype=torch.long, device=device)
    if rows.numel() == 0:
        return None
    bodies = state["robot_body_state_w"][rows]
    door_bodies = state["door_body_state_w"][rows]

    def world_points(body_idx, local_points):
        pose = bodies[:, body_idx, :7]
        return _quat_rotate_points_torch(pose[:, 3:7], local_points) + pose[:, None, :3]

    fixed = world_points(cache["fixed_body_idx"], cache["fixed_points"])
    moving = world_points(cache["moving_body_idx"], cache["moving_points"])
    finger_points = torch.cat((fixed, moving), dim=1)
    panel_center = door_bodies[:, cache["panel_body_idx"], :3]
    hinge_angle = (
        state["door_joint_position"][rows, cache["hinge_idx"]] * cache["hinge_axis_sign"][rows]
    )
    c = torch.cos(hinge_angle)
    s = torch.sin(hinge_angle)
    door_normal = cache["door_normal"][rows]
    panel_normal = torch.stack(
        (
            c * door_normal[:, 0] - s * door_normal[:, 1],
            s * door_normal[:, 0] + c * door_normal[:, 1],
            door_normal[:, 2],
        ),
        dim=-1,
    )
    if normal_sign is not None:
        panel_normal = panel_normal * normal_sign[:, None]
    if surface_world is not None:
        return fixed_dot(finger_points - surface_world[:, None], panel_normal[:, None]).amin(1)
    signed_distance = fixed_dot(finger_points - panel_center[:, None, :], panel_normal[:, None, :])
    return signed_distance.min(dim=1).values - cache["panel_half_thickness"][rows]




def _introspect_robot_colliders(self, state):
    """Cache collision geometry from the actual loaded robot USD stage."""
    try:
        import omni.usd
        from pxr import Usd

        stage = omni.usd.get_context().get_stage()
    except Exception as exc:
        raise RuntimeError(
            f"Isaac Sim USD stage is unavailable for collider introspection: {exc}"
        ) from exc
    root = _stage_robot_root(stage, self.env_id)
    if root is None:
        raise RuntimeError("Unable to find robot root in the loaded USD stage")
    found = {}
    for body_name, key, tokens in ROBOT_COLLIDER_SPECS:
        body = None
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.GetName().lower() == body_name.lower() and prim.IsValid():
                body = prim
                break
        if body is None:
            raise RuntimeError(f"robot body {body_name} not found below {root.GetPath()}")
        geom = _read_collider_points(stage, body, tokens)
        if geom is None:
            raise RuntimeError(
                f"required collider geometry not found for {key} under {body.GetPath()}"
            )
        geom.name = key
        found[key] = geom
        lo, hi = geom.bounds()
        print(
            f"[doorman][geometry] {key}: points={len(geom.points_body)} "
            f"bounds={lo.round(4).tolist()}..{hi.round(4).tolist()} "
            f"paths={geom.source_paths[:2]}",
            flush=True,
        )
    self.center_geometry = found
    _initialize_gripper_limits(self, state)


def _initialize_gripper_limits(self, state):
    # Infer the open endpoint from the actual reset joint and the USD
    # limits.  This avoids assuming a sign while preserving the configured
    # joint semantics.  The opposite endpoint is used for grasp closing.
    joint_id = int(self.env.gripper_joint_ids[0].item())
    q_now = float(_as_np(state["dof_pos"])[0, joint_id])
    limits = _as_np(self.env.dof_pos_limits)[joint_id]
    finite = limits[np.isfinite(limits)]
    if len(finite) < 2:
        raise RuntimeError(f"jointGripper has no finite limits: {limits.tolist()}")
    # One physical command vocabulary is shared by capability and data:
    # 0 rad is closed and -pi/3 rad is fully open.
    requested_open = -math.pi / 3
    self.q_open = float(np.clip(requested_open, finite.min(), finite.max()))
    self.q_closed = float(np.clip(0.0, finite.min(), finite.max()))
    print(
        f"[doorman][geometry] jointGripper q_now={q_now:.4f} "
        f"q_open={self.q_open:.4f} q_close_limit={self.q_closed:.4f} "
        f"q_closed={self.q_closed:.4f}",
        flush=True,
    )


def _measure_handle_geometry(self, handle_state, grasp_state):
    """Resolve the robot-facing lever capsule, not the handle body origin."""
    try:
        import omni.usd
        from pxr import Gf, Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        from gr00t.rl.vlnverse_doors.native_measurements import native_handle_measurements
        native=native_handle_measurements(stage,self._door_prim_path(),self.robot_side)
        if native is not None:
            self.handle_axis_local=native['axis_local']
            self.handle_free_axis_local=native['free_axis_local']
            self.handle_half_length=native['half_length']
            return native['center_local'],native['radius'],native['source_mesh_paths'][0]
        collider_name = "handle_outside" if self.robot_side == "positive_x" else "handle_inside"
        path = f"{self._door_prim_path()}/door_handle/{collider_name}"
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid() or not prim.IsA(UsdGeom.Capsule):
            raise RuntimeError(f"missing capsule prim {path}")
        capsule = UsdGeom.Capsule(prim)
        radius = float(capsule.GetRadiusAttr().Get() or 0.0)
        height = float(capsule.GetHeightAttr().Get() or 0.0)
        world_xform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        center_w = np.asarray(world_xform.Transform(Gf.Vec3d(0.0, 0.0, 0.0)), dtype=np.float32)
        axis_name = str(capsule.GetAxisAttr().Get() or "Z").upper()
        axis_index = {"X": 0, "Y": 1, "Z": 2}[axis_name]
        axis_primitive = np.zeros(3, dtype=np.float32)
        axis_primitive[axis_index] = 1.0
        endpoint_w = np.asarray(
            world_xform.Transform(Gf.Vec3d(*[float(v) for v in axis_primitive * (0.5 * height)])),
            dtype=np.float32,
        )
        axis_w = endpoint_w - center_w
        measured_half_length = float(np.linalg.norm(axis_w))
        axis_w /= max(measured_half_length, 1.0e-8)
        center_local = _quat_rotate_inverse_np(handle_state[3:7], center_w - handle_state[:3])
        self.handle_axis_local = _quat_rotate_inverse_np(handle_state[3:7], axis_w)
        free_sign = float(np.sign(np.dot(center_local, self.handle_axis_local)))
        if free_sign == 0.0:
            raise RuntimeError("handle collider center does not identify its free end")
        self.handle_free_axis_local = (free_sign * self.handle_axis_local).astype(np.float32)
        self.handle_half_length = measured_half_length
        if radius <= 0.0 or height <= 0.0:
            raise RuntimeError(f"invalid capsule dimensions radius={radius}, height={height}")
        print(
            f"[doorman] grasp collider={path} center_w={center_w.round(4).tolist()} "
            f"center_in_handle={center_local.round(4).tolist()} "
            f"radius={radius:.4f} height={height:.4f}",
            flush=True,
        )
        return center_local, radius, path
    except Exception as exc:
        raise RuntimeError(f"physical handle_outside collider is unavailable: {exc}") from exc


def _measure_panel_geometry(self):
    """Read the closed panel and hinge geometry from the loaded USD."""
    try:
        import omni.usd
        from pxr import Gf, Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        panel_prim = stage.GetPrimAtPath(f"{self._door_prim_path()}/door_panel")
        panel_corners = None
        if not panel_prim or not panel_prim.IsValid():
            return
        from gr00t.rl.vlnverse_doors.native_measurements import native_mesh_points
        native=native_mesh_points(stage,self._door_prim_path(),'panel_body')
        if native is not None:
            points=np.concatenate(native[0])
            normal=np.asarray(self.door_normal,dtype=float)
            tangent=np.cross([0.,0.,1.],normal)
            basis=np.stack([normal,tangent,np.array([0.,0.,1.])])
            projected=points@basis.T;low=projected.min(0);high=projected.max(0)
            panel_corners=np.asarray([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])@basis
            self.panel_half_thickness=float((high[0]-low[0])/2)
            self.panel_center_world=((low+high)/2@basis).astype(np.float32)
            self.panel_projection_corners_world=panel_corners.astype(np.float32)
        for prim in Usd.PrimRange(panel_prim, Usd.TraverseInstanceProxies()):
            if panel_corners is None and prim.IsA(UsdGeom.Cube):
                cube = UsdGeom.Cube(prim)
                size = 0.5 * float(cube.GetSizeAttr().Get() or 0.0)
                if size > 0.0:
                    xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                        Usd.TimeCode.Default()
                    )
                    corners = np.asarray(
                        [
                            xf.Transform(Gf.Vec3d(x, y, z))
                            for x in (-size, size)
                            for y in (-size, size)
                            for z in (-size, size)
                        ],
                        dtype=np.float32,
                    )
                    center = corners.mean(axis=0)
                    self.panel_half_thickness = float(
                        np.max(np.abs((corners - center) @ self.door_normal))
                    )
                    self.panel_center_world = center
                    self.panel_projection_corners_world = corners
                    panel_corners = corners
                    break
        door_prim = stage.GetPrimAtPath(self._door_prim_path())
        hinge_prims = [
            prim
            for prim in Usd.PrimRange(door_prim, Usd.TraverseInstanceProxies())
            if prim.GetName() == "hinge_joint"
        ]
        if len(hinge_prims) != 1:
            raise RuntimeError(f"expected one door hinge joint, found {len(hinge_prims)}")
        hinge_prim = hinge_prims[0]
        root_targets = hinge_prim.GetRelationship("physics:body0").GetTargets()
        root_prim = stage.GetPrimAtPath(root_targets[0]) if len(root_targets) == 1 else None
        if not hinge_prim or not root_prim or not root_prim.IsValid():
            raise RuntimeError("door hinge or root prim is missing")
        local_pos = hinge_prim.GetAttribute("physics:localPos0").Get()
        local_rot = hinge_prim.GetAttribute("physics:localRot0").Get()
        root_xf = UsdGeom.Xformable(root_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        self.hinge_world = np.asarray(root_xf.Transform(Gf.Vec3d(local_pos)), dtype=np.float32)
        hinge_axis_root = Gf.Rotation(local_rot).TransformDir(Gf.Vec3d(0.0, 0.0, 1.0))
        hinge_axis_world = root_xf.TransformDir(hinge_axis_root)
        self.hinge_axis_sign = 1.0 if float(hinge_axis_world[2]) >= 0.0 else -1.0
        if panel_corners is None:
            raise RuntimeError("door panel collider corners are unavailable")
        hinge_to_center = self.panel_center_world - self.hinge_world
        hinge_to_center[2] = 0.0
        hinge_to_center -= float(np.dot(hinge_to_center, self.door_normal)) * self.door_normal
        self.panel_hinge_to_free_direction = hinge_to_center / max(
            float(np.linalg.norm(hinge_to_center)), 1.0e-8
        )
        self.panel_bottom_z = float(panel_corners[:, 2].min())
        self.panel_top_z = float(panel_corners[:, 2].max())
        self.panel_hinge_to_free_edge = float(
            np.max((panel_corners - self.hinge_world) @ self.panel_hinge_to_free_direction)
        )
        self.turn_gap_angle = _door_gap_angle(
            self.panel_hinge_to_free_edge,
            2.0 * self.panel_half_thickness,
            self.turn_gap_clearance,
        )
        handle_joint_prim = stage.GetPrimAtPath(f"{self._door_prim_path()}/door_panel/handle_joint")
        if not handle_joint_prim or not handle_joint_prim.IsValid():
            raise RuntimeError("door handle joint prim is missing")
        handle_local_rot = handle_joint_prim.GetAttribute("physics:localRot0").Get()
        handle_axis_panel = Gf.Rotation(handle_local_rot).TransformDir(Gf.Vec3d(1.0, 0.0, 0.0))
        self.handle_joint_axis_panel_local = np.asarray(handle_axis_panel, dtype=np.float32)
        self.handle_joint_axis_panel_local /= max(
            float(np.linalg.norm(self.handle_joint_axis_panel_local)), 1.0e-8
        )
        print(
            f"[doorman][geometry] panel_half_thickness={self.panel_half_thickness:.4f} "
            f"panel_center={self.panel_center_world.round(4).tolist()} "
            f"hinge={self.hinge_world.round(4).tolist()} "
            f"panel_z=[{self.panel_bottom_z:.4f},{self.panel_top_z:.4f}] "
            f"hinge_to_free_edge={self.panel_hinge_to_free_edge:.4f} "
            f"turn_gap={self.turn_gap_clearance:.4f} "
            f"turn_gap_angle_deg={math.degrees(self.turn_gap_angle):.4f} "
            f"hinge_axis_sign={self.hinge_axis_sign:+.0f} "
            f"handle_axis_panel={self.handle_joint_axis_panel_local.round(4).tolist()}",
            flush=True,
        )
    except Exception as exc:
        print(f"[doorman][warn] panel collider introspection unavailable: {exc}", flush=True)


def _physical_handle_grasp_position(self, handle_state):
    if self.batched_handle_center is not None:
        return self.batched_handle_center.copy()
    return handle_state[:3] + _quat_rotate_np(handle_state[3:7], self.handle_collider_center_local)


def _initialize_panel_push_tcp(self):
    """Build geometry shared by feedback and open-loop panel pushing."""
    if (
        self.panel_push_world is None
        or self.panel_center_world is None
        or self.final_min_normal_offset is None
    ):
        raise RuntimeError("panel push geometry is incomplete")
    panel_surface = self.panel_push_world.copy()
    surface_projection = (
        float(np.dot(self.panel_center_world, self.door_normal)) + self.panel_half_thickness
    )
    panel_surface += (
        surface_projection - float(np.dot(panel_surface, self.door_normal))
    ) * self.door_normal
    panel_tcp = panel_surface.copy()
    tcp_projection = surface_projection - self.final_min_normal_offset - self.panel_push_preload
    panel_tcp += (tcp_projection - float(np.dot(panel_tcp, self.door_normal))) * self.door_normal
    self.panel_tcp_world = panel_tcp.astype(np.float32)


def _rotate_about_z(point, origin, angle):
    point = np.asarray(point, dtype=np.float32)
    origin = np.asarray(origin, dtype=np.float32)
    c, s = math.cos(float(angle)), math.sin(float(angle))
    delta = point - origin
    return origin + np.array(
        [c * delta[0] - s * delta[1], s * delta[0] + c * delta[1], delta[2]],
        dtype=np.float32,
    )


def _yaw_quat(angle):
    half = 0.5 * float(angle)
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float32)
