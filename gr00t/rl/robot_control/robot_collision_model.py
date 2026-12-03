"""Deployed robot collider FK and passive asset geometry, shared by tasks."""

import numpy as np
import torch

from gr00t.rl.robot_control.precision import PLANNING_DTYPE, planning_precision

from gr00t.rl.robot_control.kinematics import _axis_rotation, oriented_boxes_overlap


def _rigid_matrix(position, quaternion):
    from pxr import Gf

    matrix = Gf.Matrix4d(1.0)
    matrix.SetRotate(Gf.Quatd(quaternion))
    matrix.SetTranslateOnly(Gf.Vec3d(position))
    return np.asarray(matrix).T.copy()


def collider_boxes(stage, root, *, relative_to=None, omit_floors=False, predicate=None, ground_z=None, include_paths=False):
    """Read asset metadata once, retaining each collider's own oriented bound."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide]
    )
    reference = root if relative_to is None else relative_to
    inverse = (
        UsdGeom.Xformable(reference)
        .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        .GetInverse()
    )
    boxes = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if (
            not prim.HasAPI(UsdPhysics.CollisionAPI)
            or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        ):
            continue
        if omit_floors and "floor" in str(prim.GetPath()).lower():
            continue
        if predicate is not None and not predicate(prim):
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
            axis = "XYZ".index(str(shape.GetAxisAttr().Get()))
            analytic_half[axis] = float(shape.GetHeightAttr().Get()) / 2 + (
                radius if prim.IsA(UsdGeom.Capsule) else 0.0
            )
        bounds = (
            Gf.Range3d(Gf.Vec3d(*(-analytic_half)), Gf.Vec3d(*analytic_half))
            if analytic_half is not None
            else cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        )
        if bounds.IsEmpty():
            raise RuntimeError(f"Empty reset collider: {prim.GetPath()}")
        transform = (
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inverse
        )
        matrix = np.asarray(transform).T
        scale = np.linalg.norm(matrix[:3, :3], axis=0)
        axes = matrix[:3, :3] / scale
        if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5):
            raise RuntimeError(f"Sheared reset collider: {prim.GetPath()}")
        center = np.asarray(transform.Transform(Gf.Vec3d(bounds.GetMidpoint())))
        half = np.asarray(bounds.GetSize()) * scale / 2
        if ground_z is not None:
            # Test the original world geometry, before reference-frame conversion.
            world_matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            signs = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
            local_corners = np.asarray(bounds.GetMidpoint()) + signs*np.asarray(bounds.GetSize())/2
            world_corners = local_corners @ world_matrix[:3,:3] + world_matrix[3,:3]
            from gr00t.rl.scene.collision_grid import above_ground_surface_mask
            if not above_ground_surface_mask(world_corners[None], float(ground_z)+.002)[0]:
                continue
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        box = (body.GetName() if body else "", center, axes, half)
        boxes.append((*box, str(prim.GetPath())) if include_paths else box)
    return boxes


class RobotCollisionModel:
    """Fixed-size asset topology, with all FK and overlap work batched on GPU."""

    def __init__(self, joint_names, device):
        from pxr import Usd, UsdPhysics

        from gr00t.rl.utils.b2z1_asset import ROBOT_USD

        self.num_joints = len(joint_names)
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
                first = _rigid_matrix(
                    joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()
                )
                second = np.linalg.inv(
                    _rigid_matrix(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
                )
                index = joint_names.index(prim.GetName()) if prim.GetName() in joint_names else -1
                if prim.IsA(UsdPhysics.RevoluteJoint) and index < 0:
                    raise RuntimeError(f"Missing reset joint: {prim.GetName()}")
                axis = (
                    "XYZ".index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())
                    if index >= 0
                    else 0
                )
                self.joints.append(
                    (
                        self.names.index(parent[0].name),
                        index,
                        axis,
                        torch.tensor(first, device=device, dtype=PLANNING_DTYPE),
                        torch.tensor(second, device=device, dtype=PLANNING_DTYPE),
                    )
                )
                self.names.append(child[0].name)
                pending.remove(prim)
                advanced = True
            if not advanced:
                raise RuntimeError(f"Unresolved reset joints: {[p.GetName() for p in pending]}")
        if set(self.names) != {p.GetName() for p in bodies}:
            raise RuntimeError("Reset FK does not cover all robot rigid bodies")
        parts = []
        for body in bodies:
            parts.extend(collider_boxes(stage, body, relative_to=body, include_paths=True))
        from gr00t.rl.robot_control.geometry import is_gripper_collider
        self.gripper_parts = torch.tensor([is_gripper_collider(p[4]) for p in parts],
                                          device=device, dtype=torch.bool)
        self.body_indices = torch.tensor([self.names.index(p[0]) for p in parts], device=device)
        self.local_center = torch.tensor(
            np.stack([p[1] for p in parts]), device=device, dtype=PLANNING_DTYPE
        )
        self.local_axes = torch.tensor(
            np.stack([p[2] for p in parts]), device=device, dtype=PLANNING_DTYPE
        )
        self.half = torch.tensor(
            np.stack([p[3] for p in parts]), device=device, dtype=PLANNING_DTYPE
        )
        self.nonfoot = torch.tensor([not p[0].endswith("_foot") for p in parts], device=device)

    @planning_precision
    def body_transforms(self, positions):
        transforms = [torch.eye(4, device=positions.device, dtype=positions.dtype).expand(len(positions), 4, 4)]
        for parent, joint_index, axis, first, second in self.joints:
            rotation = torch.eye(4, device=positions.device, dtype=positions.dtype).repeat(len(positions), 1, 1)
            if joint_index >= 0:
                rotation[:, :3, :3] = _axis_rotation(
                    positions[:, joint_index], axis, positions.dtype
                )
            transforms.append(transforms[parent] @ first.to(positions) @ rotation @ second.to(positions))
        return torch.stack(transforms, 1)

    @property
    def joint_motion_radii(self):
        """Conservative joint-to-descendant collider reach, independent of pose."""
        cached = getattr(self, '_joint_motion_radii', None)
        if cached is not None:
            return cached
        own = np.zeros(len(self.names))
        centers = self.local_center.detach().cpu().numpy()
        halves = self.half.detach().cpu().numpy()
        for body, center, half in zip(self.body_indices.cpu().tolist(), centers, halves):
            own[body] = max(own[body], np.linalg.norm(center)+np.linalg.norm(half))
        radii = np.zeros(self.num_joints)
        for child in range(len(self.joints), 0, -1):
            parent, joint, _, first, second = self.joints[child-1]
            first_length = float(first[:3, 3].norm().cpu())
            second_length = float(second[:3, 3].norm().cpu())
            reach = second_length + own[child]
            if joint >= 0:
                radii[joint] = reach
            own[parent] = max(own[parent], first_length+reach)
        self._joint_motion_radii = self.half.new_tensor(radii)
        return self._joint_motion_radii

    def affected_colliders(self, changed_joints):
        """Map joint changes to their descendant collider masks on device."""
        affected = [torch.zeros(len(changed_joints), device=changed_joints.device, dtype=torch.bool)]
        for parent, joint, _, _, _ in self.joints:
            affected.append(affected[parent] if joint < 0 else affected[parent] | changed_joints[:, joint])
        return torch.stack(affected, 1)[:, self.body_indices]

    def local_boxes(self, joints):
        transforms = self.body_transforms(joints)[:, self.body_indices]
        center = (transforms[..., :3, :3] @ self.local_center.to(transforms)[None, ..., None]).squeeze(
            -1
        ) + transforms[..., :3, 3]
        axes = transforms[..., :3, :3] @ self.local_axes.to(transforms)
        return center, axes

    @planning_precision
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
            center = (rotation[:, None] @ local_center[rows, ..., None]).squeeze(-1) + roots[
                start:stop, None
            ]
            axes = rotation[:, None] @ local_axes[rows]
            extent = (axes.abs() @ self.half[None, ..., None]).squeeze(-1)
            obstacle_extent = (obstacle_axes[rows].abs() @ obstacle_half[rows, ..., None]).squeeze(
                -1
            )
            mask = (
                (center[:, :, None] - obstacle_center[rows, None]).abs()
                <= extent[:, :, None] + obstacle_extent[:, None]
            ).all(-1)
            mask &= (obstacle_half[rows].amin(-1) > 0)[:, None]
            a, b, c = torch.where(mask)
            blocked = torch.zeros(len(rows), device=roots.device, dtype=torch.bool)
            # A narrow-phase call is bounded below 10k box pairs.
            for offset in range(0, len(a), 8192):
                aa, bb, cc = (
                    a[offset : offset + 8192],
                    b[offset : offset + 8192],
                    c[offset : offset + 8192],
                )
                hit = oriented_boxes_overlap(
                    center[aa, bb],
                    axes[aa, bb],
                    self.half[bb],
                    obstacle_center[rows[aa], cc],
                    obstacle_axes[rows[aa], cc],
                    obstacle_half[rows[aa], cc],
                )
                blocked[aa[hit]] = True
            ground = ((center[..., 2] - extent[..., 2] < 0) & self.nonfoot).any(-1)
            valid[start:stop] = ~(blocked | ground)
        return valid


def arm_mask(model, env):
    changes = torch.zeros(1, len(env.dof_names), device=env.device, dtype=torch.bool)
    changes[:, env.arm_joint_ids] = True
    affected = model.affected_colliders(changes)[0]
    # The fixed arm pedestal precedes the first actuated arm joint. It belongs
    # to the arm envelope too; the dog base itself must remain in body queries.
    first_arm = int(env.arm_joint_ids[0])
    parent = next(parent for parent,joint,*_ in model.joints if joint == first_arm)
    if parent != 0:
        affected |= model.body_indices == parent
    return affected
