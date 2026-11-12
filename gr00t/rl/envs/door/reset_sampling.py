"""Device-local door reset sampling using the deployed whole-robot colliders."""

from __future__ import annotations

import math

import numpy as np
import torch

from gr00t.rl.robot_control.kinematics import _axis_rotation, oriented_boxes_overlap


def reset_uniform(seeds, width, stream, round_index=0):
    """Stateless integer-hash RNG; no CPU generator or per-environment dispatch."""
    columns = torch.arange(width, device=seeds.device, dtype=torch.int64)
    values = (seeds[:, None] + columns * 104729 + stream + round_index * 15485863) & 0xFFFFFFFF
    for _ in range(3):
        values = ((values ^ (values >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return (values ^ (values >> 16)).to(torch.float64).div_(4294967296.0).float()


def camera_candidates(uniform, width, side, offset_xy, height, *, radius=3.0):
    """Uniform radius, polar angle and yaw on the entire current-side half disk."""
    distance = radius * uniform[..., 0]
    angle = math.pi * (uniform[..., 1] - 0.5)
    camera = torch.stack((side * distance * angle.cos(), distance * angle.sin()), -1)
    yaw = 2 * math.pi * uniform[..., 2] - math.pi
    rotation = _axis_rotation(yaw, 2, uniform.dtype)
    offset = uniform.new_tensor((*offset_xy, 0.0))
    root = torch.cat((camera, torch.full_like(camera[..., :1], height)), -1)
    root -= (rotation @ offset[:, None]).squeeze(-1)

    endpoints = torch.stack((torch.zeros_like(width), -width / 2), -1)[:, None]
    delta_a = endpoints - camera
    endpoints = torch.stack((torch.zeros_like(width), width / 2), -1)[:, None]
    delta_b = endpoints - camera
    bearing_a = torch.atan2(delta_a[..., 1], delta_a[..., 0]) - yaw
    bearing_b = torch.atan2(delta_b[..., 1], delta_b[..., 0]) - yaw
    arc = torch.atan2(torch.sin(bearing_b - bearing_a), torch.cos(bearing_b - bearing_a))
    middle = bearing_a + arc / 2
    middle = torch.atan2(middle.sin(), middle.cos())
    visible = middle.abs() <= math.pi / 3 + arc.abs() / 2
    valid = visible & (side * root[..., 0] >= 0)
    return root, yaw, valid


def _rigid_matrix(position, quaternion):
    from pxr import Gf

    matrix = Gf.Matrix4d(1.0)
    matrix.SetRotate(Gf.Quatd(quaternion))
    matrix.SetTranslateOnly(Gf.Vec3d(position))
    return np.asarray(matrix).T.copy()


def collider_boxes(stage, root, *, relative_to=None, omit_floors=False):
    """Read asset metadata once, retaining each collider's own oriented bound."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
    reference = root if relative_to is None else relative_to
    inverse = UsdGeom.Xformable(reference).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    boxes = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        if omit_floors and "floor" in str(prim.GetPath()).lower():
            continue
        # Parametric shape attributes can change without authoring `extent`.
        # BBoxCache then sees the schema's unit-shape extent (a metre-sized
        # handle). Compute the actual primitive dimensions instead.
        analytic_half = None
        if prim.IsA(UsdGeom.Cube):
            analytic_half = np.full(3, float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2)
        elif prim.IsA(UsdGeom.Sphere):
            analytic_half = np.full(3, float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()))
        elif prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Capsule):
            shape = UsdGeom.Capsule(prim) if prim.IsA(UsdGeom.Capsule) else UsdGeom.Cylinder(prim)
            radius = float(shape.GetRadiusAttr().Get())
            analytic_half = np.full(3, radius)
            axis = 'XYZ'.index(str(shape.GetAxisAttr().Get()))
            analytic_half[axis] = float(shape.GetHeightAttr().Get()) / 2 + (radius if prim.IsA(UsdGeom.Capsule) else 0.)
        bounds = (Gf.Range3d(Gf.Vec3d(*(-analytic_half)), Gf.Vec3d(*analytic_half))
                  if analytic_half is not None else cache.ComputeUntransformedBound(prim).ComputeAlignedRange())
        if bounds.IsEmpty():
            raise RuntimeError(f"Empty reset collider: {prim.GetPath()}")
        transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inverse
        matrix = np.asarray(transform).T
        scale = np.linalg.norm(matrix[:3, :3], axis=0)
        axes = matrix[:3, :3] / scale
        if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5):
            raise RuntimeError(f"Sheared reset collider: {prim.GetPath()}")
        center = np.asarray(transform.Transform(Gf.Vec3d(bounds.GetMidpoint())))
        half = np.asarray(bounds.GetSize()) * scale / 2
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        boxes.append((body.GetName() if body else "", center, axes, half))
    return boxes


def pack_door_reset_obstacles(records, device):
    """Upload scene-authoring metadata once, not during candidate planning."""
    count = max(len(parts) for parts, _ in records)
    centers = np.zeros((len(records), count, 3), dtype=np.float32)
    axes = np.broadcast_to(np.eye(3, dtype=np.float32), (len(records), count, 3, 3)).copy()
    half = np.zeros_like(centers)
    widths = []
    for index, (parts, width) in enumerate(records):
        centers[index, :len(parts)] = np.stack([part[1] for part in parts])
        axes[index, :len(parts)] = np.stack([part[2] for part in parts])
        half[index, :len(parts)] = np.stack([part[3] for part in parts])
        widths.append(width)
    return tuple(torch.tensor(value, device=device) for value in (centers, axes, half)), torch.tensor(widths, device=device)


class RobotResetGeometry:
    """Fixed-size asset topology, with all FK and overlap work batched on GPU."""

    def __init__(self, joint_names, device):
        from pxr import Usd, UsdPhysics
        from gr00t.rl.utils.b2z1_asset import ROBOT_USD

        stage = Usd.Stage.Open(str(ROBOT_USD))
        root = stage.GetDefaultPrim()
        bodies = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.names = ["base_link"]
        pending = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
        self.joints = []
        while pending:
            advanced = False
            for prim in pending[:]:
                joint = UsdPhysics.Joint(prim)
                parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
                if not parent or not child or parent[0].name not in self.names:
                    continue
                if child[0].name in self.names:
                    raise RuntimeError("Reset FK requires a tree articulation")
                first = _rigid_matrix(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
                second = np.linalg.inv(_rigid_matrix(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get()))
                index = joint_names.index(prim.GetName()) if prim.GetName() in joint_names else -1
                if prim.IsA(UsdPhysics.RevoluteJoint) and index < 0:
                    raise RuntimeError(f"Missing reset joint: {prim.GetName()}")
                axis = "XYZ".index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()) if index >= 0 else 0
                self.joints.append((self.names.index(parent[0].name), index, axis,
                                    torch.tensor(first, device=device, dtype=torch.float32),
                                    torch.tensor(second, device=device, dtype=torch.float32)))
                self.names.append(child[0].name)
                pending.remove(prim)
                advanced = True
            if not advanced:
                raise RuntimeError(f"Unresolved reset joints: {[p.GetName() for p in pending]}")
        if set(self.names) != {p.GetName() for p in bodies}:
            raise RuntimeError("Reset FK does not cover all robot rigid bodies")
        parts = []
        for body in bodies:
            parts.extend(collider_boxes(stage, body, relative_to=body))
        self.body_indices = torch.tensor([self.names.index(p[0]) for p in parts], device=device)
        self.local_center = torch.tensor(np.stack([p[1] for p in parts]), device=device, dtype=torch.float32)
        self.local_axes = torch.tensor(np.stack([p[2] for p in parts]), device=device, dtype=torch.float32)
        self.half = torch.tensor(np.stack([p[3] for p in parts]), device=device, dtype=torch.float32)
        self.nonfoot = torch.tensor([not p[0].endswith("_foot") for p in parts], device=device)

    def body_transforms(self, positions):
        transforms = [torch.eye(4, device=positions.device).expand(len(positions), 4, 4)]
        for parent, joint_index, axis, first, second in self.joints:
            rotation = torch.eye(4, device=positions.device).repeat(len(positions), 1, 1)
            if joint_index >= 0:
                rotation[:, :3, :3] = _axis_rotation(positions[:, joint_index], axis, positions.dtype)
            transforms.append(transforms[parent] @ first @ rotation @ second)
        return torch.stack(transforms, 1)

    def local_boxes(self, joints):
        transforms = self.body_transforms(joints)[:, self.body_indices]
        center = (transforms[..., :3, :3] @ self.local_center[None, ..., None]).squeeze(-1) + transforms[..., :3, 3]
        axes = transforms[..., :3, :3] @ self.local_axes
        return center, axes

    def collision_free(self, roots, yaw, owners, local_boxes, obstacles):
        """Broad-phase boxes, then bounded exact OBB SAT; never enumerate environments."""
        local_center, local_axes = local_boxes
        obstacle_center, obstacle_axes, obstacle_half = obstacles
        valid = torch.ones(len(roots), device=roots.device, dtype=torch.bool)
        # Bound temporary broad-phase storage, independently of batch size.
        for start in range(0, len(roots), 128):
            stop = start + 128
            rows = owners[start:stop]
            rotation = _axis_rotation(yaw[start:stop], 2, roots.dtype)
            center = (rotation[:, None] @ local_center[rows, ..., None]).squeeze(-1) + roots[start:stop, None]
            axes = rotation[:, None] @ local_axes[rows]
            extent = (axes.abs() @ self.half[None, ..., None]).squeeze(-1)
            obstacle_extent = (obstacle_axes[rows].abs() @ obstacle_half[rows, ..., None]).squeeze(-1)
            mask = ((center[:, :, None] - obstacle_center[rows, None]).abs()
                    <= extent[:, :, None] + obstacle_extent[:, None]).all(-1)
            mask &= (obstacle_half[rows].amin(-1) > 0)[:, None]
            a, b, c = torch.where(mask)
            blocked = torch.zeros(len(rows), device=roots.device, dtype=torch.bool)
            # A narrow-phase call is bounded below 10k box pairs.
            for offset in range(0, len(a), 8192):
                aa, bb, cc = a[offset:offset + 8192], b[offset:offset + 8192], c[offset:offset + 8192]
                hit = oriented_boxes_overlap(center[aa, bb], axes[aa, bb], self.half[bb],
                                             obstacle_center[rows[aa], cc], obstacle_axes[rows[aa], cc],
                                             obstacle_half[rows[aa], cc])
                blocked[aa[hit]] = True
            ground = ((center[..., 2] - extent[..., 2] < 0) & self.nonfoot).any(-1)
            valid[start:stop] = ~(blocked | ground)
        return valid


def sample_door_resets(seeds, joint_positions, geometry, obstacles, widths, side, offset_xy, height,
                       *, pose_transform=None, extra_acceptance=None, max_candidates=512):
    """Reject invalid poses without excluding near-wall valid poses in advance."""
    count = 64
    local_boxes = geometry.local_boxes(joint_positions)
    result = torch.zeros((len(seeds), 4), device=seeds.device)
    pending = torch.arange(len(seeds), device=seeds.device)
    for round_index in range((max_candidates + count - 1) // count):
        uniform = reset_uniform(seeds[pending], count * 3, 524287, round_index).reshape(-1, count, 3)
        roots, yaw, visible = camera_candidates(uniform, widths[pending], side, offset_xy, height)
        if pose_transform is not None:
            roots, yaw = pose_transform(roots, yaw)
        row, candidate = torch.where(visible)
        safe = geometry.collision_free(roots[row, candidate], yaw[row, candidate], pending[row], local_boxes, obstacles)
        if extra_acceptance is not None and bool(safe.any()):
            accepted = torch.where(safe)[0]
            safe[accepted] &= extra_acceptance(
                roots[row[accepted], candidate[accepted]],
                yaw[row[accepted], candidate[accepted]], pending[row[accepted]],
            )
        valid = torch.zeros_like(visible)
        valid[row, candidate] = safe
        found = valid.any(-1)
        first = valid.to(torch.int64).argmax(-1)
        selected = torch.arange(len(pending), device=seeds.device)
        pose = torch.cat((roots[selected, first], yaw[selected, first, None]), -1)
        result[pending[found]] = pose[found]
        pending = pending[~found]
        if not len(pending):
            return result
    raise RuntimeError(f"No collision-free door reset after {max_candidates} candidates for {len(pending)} environments")
