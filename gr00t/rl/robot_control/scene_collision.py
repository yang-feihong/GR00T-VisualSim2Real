"""Shared passive obstacle adapters for rigid scene meshes and authored OBBs."""

import torch

from gr00t.rl.robot_control.precision import planning_tensor, planning_precision


def paired_scene_clear(scene, rows, corners, margin, *, distance_margin=False):
    """One query protocol, independent of obstacle names and scene ownership.

    Distance mode must be implemented explicitly. Never silently substitute
    axis padding for physical distance at an unrecognized wrapper.
    """
    if distance_margin:
        query = getattr(scene, 'clear_distance_margin', None)
        if query is None:
            raise TypeError(f'{type(scene).__name__} lacks a physical-distance query')
        result = query(rows, corners, margin, return_pairs=True)
    elif hasattr(scene, 'clear_pairs'):
        result = scene.clear_pairs(rows, corners, margin)
    else:
        strict = scene.clear(rows, corners, margin)
        return strict.new_ones((*strict.shape, 0)), strict
    if isinstance(result, tuple):
        return result
    return result, result.new_ones(result.shape[:-1])


def distance_scene_clear(scene, rows, corners, margin):
    """Boolean physical clearance without materializing obstacle identities."""
    query=getattr(scene,'clear_distance_margin',None)
    if query is None:
        raise TypeError(f'{type(scene).__name__} lacks a physical-distance query')
    return query(rows,corners,margin,return_pairs=False)


class DistanceScene:
    """Transparent adapter selecting the common physical-distance protocol."""
    def __init__(self, source):
        self.source = source
        self.geometry_source = source

    def clear_pairs(self, rows, corners, margin):
        return paired_scene_clear(self.source, rows, corners, margin, distance_margin=True)

    def clear(self, rows, corners, margin):
        return distance_scene_clear(self.source,rows,corners,margin)

    def clear_distance_margin(self, rows, corners, margin, *, return_pairs=False):
        if not return_pairs:return self.clear(rows,corners,margin)
        pairs, strict = self.clear_pairs(rows, corners, margin)
        return (pairs, strict) if return_pairs else strict & pairs.all(-1)


def scene_ground_heights(env):
    """Read admitted ground metadata; obstacle policy is identical for all scenes."""
    scene = getattr(env, 'vlnverse_clearance', None)
    if scene is not None:
        return scene.ground_z
    reference=getattr(env,'get_invariant_goal_reference_origin',None)
    return reference()[:,2] if reference is not None else env.scene.env_origins[:,2]


def authored_subtree_collision(stage, roots, origins, *, predicate=None, ground_z=None,
                               mesh_cache=None):
    """Snapshot authored initial obstacles, preserving holes in mesh colliders.

    Intended for pre-motion planning. Meshes use their indexed CAD surfaces;
    analytic shapes retain conservative bounds. Runtime contact remains separate.
    """
    import hashlib
    import numpy as np
    from pxr import UsdGeom
    from gr00t.rl.simulator.isaacsim.collision_mesh import enabled_collision_meshes, indexed_relative_mesh
    from gr00t.rl.robot_control.robot_collision_model import collider_boxes
    from gr00t.rl.robot_control.triangle_collision import TriangleCollision

    transforms = UsdGeom.XformCache()
    geometries, indices, lookup, primitives = [], [], {}, []
    shared = {} if mesh_cache is None else mesh_cache
    mesh_origins = []
    for row, root in enumerate(roots):
        # Keep authored placement separate from immutable geometry. Environment
        # translation cannot affect a BVH key or split identical query batches.
        matrix = np.asarray(transforms.GetLocalToWorldTransform(root))
        mesh_origins.append(matrix[3, :3])
        points, faces, labels, offset = [], [], [], 0
        for prim in enabled_collision_meshes(stage, root=root):
            if predicate is not None and not predicate(prim):
                continue
            vertices, triangles = indexed_relative_mesh(prim, transforms, root)
            vertices = vertices @ matrix[:3, :3]
            if ground_z is not None:
                from gr00t.rl.scene.collision_grid import above_ground_indexed_faces
                triangles = triangles[above_ground_indexed_faces(vertices + matrix[3, :3], triangles, float(ground_z[row])+.002)]
            if not len(triangles):
                continue
            points.append(vertices.astype(np.float32))
            faces.append(triangles + offset)
            labels.append(np.full(len(triangles),len(labels),dtype=np.int32))
            offset += len(vertices)
        if points:
            vertices, triangles = np.concatenate(points), np.concatenate(faces)
            face_groups=np.concatenate(labels)
            # Hash immutable geometry only, not its per-environment position.
            # Keep the existing 0.1um pooling tolerance for source roundoff;
            # stored vertices remain the first original float32 coordinates.
            key = hashlib.sha256(np.round(vertices.astype(np.float64),7).tobytes()
                                 + triangles.tobytes()+face_groups.tobytes()).digest()
            if key not in lookup:
                lookup[key] = len(geometries)
                if key not in shared:
                    shared[key] = TriangleCollision(vertices, origins.device, indices=triangles,
                        face_groups=face_groups,group_count=len(labels))
                geometries.append(shared[key])
            indices.append(lookup[key])
        else:
            indices.append(-1)
        primitives.append(collider_boxes(stage, root, relative_to=stage.GetPseudoRoot(),
                          ground_z=None if ground_z is None else float(ground_z[row]), predicate=lambda prim: (prim.IsA(UsdGeom.Gprim) and not prim.IsA(UsdGeom.Mesh)
                              and (predicate is None or predicate(prim)))))
    parts = []
    if geometries:
        parts.append(MeshSceneCollision(geometries, torch.tensor(indices, device=origins.device),
            torch.tensor(np.stack(mesh_origins), device=origins.device, dtype=torch.float64)))
    count = max(map(len, primitives), default=0)
    if count:
        centers = origins.new_zeros((len(roots), count, 3))
        axes = torch.eye(3, device=origins.device).expand(len(roots), count, 3, 3).clone()
        half = torch.zeros_like(centers)
        for row, boxes in enumerate(primitives):
            if boxes:
                centers[row, :len(boxes)] = origins.new_tensor(np.stack([b[1] for b in boxes]))
                axes[row, :len(boxes)] = origins.new_tensor(np.stack([b[2] for b in boxes]))
                half[row, :len(boxes)] = origins.new_tensor(np.stack([b[3] for b in boxes]))
        parts.append(BoxSceneCollision(centers, axes, half))
    return CompositeSceneCollision(parts)

from gr00t.rl.robot_control.kinematics import oriented_boxes_overlap
from gr00t.rl.robot_control.motion_math import _quat_rotate_inverse


class MeshSceneCollision:
    """Reuse immutable BVHs with per-scene rigid transforms and support heights."""

    def __init__(self, geometries, scene_indices, origins, orientations=None, ground_z=None):
        self.geometries = geometries
        self.scene_indices = scene_indices
        self.origins = planning_tensor(origins)
        self.orientations = planning_tensor(orientations)
        self.ground_z = planning_tensor(ground_z)

    @planning_precision
    def clear(self, rows, corners, margin):
        result = torch.ones(corners.shape[:-2], device=corners.device, dtype=torch.bool)
        for index, geometry in enumerate(self.geometries):
            selected = torch.where(self.scene_indices[rows] == index)[0]
            if not len(selected):
                continue
            owner = rows[selected]
            local = corners[selected] - self.origins[owner, None, None]
            if self.orientations is not None:
                q = self.orientations[owner, None, None].expand(*local.shape[:-1], 4)
                local = _quat_rotate_inverse(q.reshape(-1, 4), local.reshape(-1, 3)).reshape_as(
                    local
                )
            floor = None
            if self.ground_z is not None:
                # Floor support is a scene convention: only horizontal faces at
                # the admitted ground height are ignored, never table surfaces.
                floor = (self.ground_z[owner] - self.origins[owner, 2])[:, None].expand(
                    local.shape[:2]
                )
            result[selected] = geometry.clear(local, margin=margin, ground_z=floor)
        return result

    @planning_precision
    def clear_distance_margin(self, rows, corners, margin, *, return_pairs=False):
        result = torch.ones(corners.shape[:-2],device=corners.device,dtype=torch.bool)
        pairs = None
        if return_pairs:
            count = max((getattr(g, "group_count", 0) for g in self.geometries), default=0)
            pairs = torch.ones((*corners.shape[:-2], count),
                               device=corners.device, dtype=torch.bool)
        for index,geometry in enumerate(self.geometries):
            selected = torch.where(self.scene_indices[rows]==index)[0]
            if not len(selected): continue
            owner = rows[selected]
            local = corners[selected]-self.origins[owner,None,None]
            up = local.new_tensor([0.,0.,1.]).expand(*local.shape[:-2],3)
            if self.orientations is not None:
                q = self.orientations[owner,None,None].expand(*local.shape[:-1],4)
                local = _quat_rotate_inverse(q.reshape(-1,4),local.reshape(-1,3)).reshape_as(local)
                qu = self.orientations[owner,None].expand(*up.shape[:-1],4)
                up = _quat_rotate_inverse(qu.reshape(-1,4),up.reshape(-1,3)).reshape_as(up)
            floor = (None if self.ground_z is None else
                (self.ground_z[owner]-self.origins[owner,2])[:,None].expand(local.shape[:2]))
            size = getattr(geometry, "group_count", 0)
            if return_pairs and size:
                value = geometry.clear_distance_margin(local,margin,ground_z=floor,up=up,return_pairs=True)
                if isinstance(value,tuple):
                    value,required=value;result[selected]&=required
                pairs[selected,:,:size]=value
            else:
                result[selected] = geometry.clear_distance_margin(local,margin,ground_z=floor,up=up)
        return (pairs, result) if return_pairs else result

    @planning_precision
    def clear_pairs(self,rows,corners,margin):
        """Retain authored collider identities inside a shared mesh BVH."""
        count=max((getattr(g,'group_count',0)for g in self.geometries),default=0)
        pairs=torch.ones((*corners.shape[:-2],count),device=corners.device,dtype=torch.bool)
        strict=torch.ones(corners.shape[:-2],device=corners.device,dtype=torch.bool)
        for index,geometry in enumerate(self.geometries):
            selected=torch.where(self.scene_indices[rows]==index)[0]
            if not len(selected):continue
            owner=rows[selected]
            local=corners[selected]-self.origins[owner,None,None]
            if self.orientations is not None:
                q=self.orientations[owner,None,None].expand(*local.shape[:-1],4)
                local=_quat_rotate_inverse(q.reshape(-1,4),local.reshape(-1,3)).reshape_as(local)
            floor=(None if self.ground_z is None else
                (self.ground_z[owner]-self.origins[owner,2])[:,None].expand(local.shape[:2]))
            size=getattr(geometry,'group_count',0)
            if size:
                result=geometry.clear_pairs(local,margin=margin,ground_z=floor)
                if isinstance(result,tuple):
                    result,required=result;strict[selected]&=required
                pairs[selected,:,:size]=result
            else:
                strict[selected]&=geometry.clear(local,margin=margin,ground_z=floor)
        return pairs,strict


class BoxSceneCollision:
    def __init__(self, centers, axes, half):
        self.centers, self.axes, self.half = planning_tensor((centers, axes, half))

    @planning_precision
    def clear(self, rows, corners, margin):
        return self.clear_pairs(rows, corners, margin).all(-1)

    @planning_precision
    def clear_distance_margin(self, rows, corners, margin, *, return_pairs=False):
        """Horizontal Euclidean/vertical clearance, without OBB-axis inflation.

        The clearance envelope is an upright cylinder: radius margin[0] and
        half-height margin[2]. The old box-padding query is only a conservative
        candidate filter here; its overlap is never itself a rejection.
        """
        from gr00t.rl.robot_control.convex_margin import convex_margin_certificate

        padding = torch.as_tensor(margin, device=corners.device, dtype=corners.dtype)
        if padding.shape != (3,) or not torch.equal(padding[:1], padding[1:2]):
            raise ValueError('Distance margin requires equal horizontal radii and one vertical margin')
        if not torch.isfinite(padding).all() or (padding < 0).any():
            raise ValueError('Distance margins must be finite and nonnegative')
        pairs = self.clear_pairs(rows, corners, padding)
        owner, robot, obstacle = torch.where(~pairs)
        if not len(owner):
            return pairs if return_pairs else pairs.all(-1)
        center = corners.mean(-2)
        vectors = torch.stack((corners[:, :, 4]-corners[:, :, 0],
                               corners[:, :, 2]-corners[:, :, 0],
                               corners[:, :, 1]-corners[:, :, 0]), -1)
        length = vectors.norm(dim=-2).clamp_min(1e-12)
        axes = vectors/length[..., None, :]
        for begin in range(0, len(owner), 4096):
            a, b, c = owner[begin:begin+4096], robot[begin:begin+4096], obstacle[begin:begin+4096]
            delta = center[a, b]-self.centers[rows[a], c]
            aa, ab = axes[a, b], self.axes[rows[a], c]
            ha, hb = length[a, b]/2, self.half[rows[a], c]

            def support(ids, direction):
                def box(rotation, half):
                    local = (rotation[ids].transpose(-1, -2) @ direction[..., None]).squeeze(-1)
                    return (rotation[ids] @ (half[ids]*local.sign())[..., None]).squeeze(-1)
                envelope = torch.cat((padding[0]*direction[:, :2]/
                    direction[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-30),
                    padding[2]*direction[:, 2:].sign()), -1)
                return delta[ids]+box(aa, ha)+box(ab, hb)+envelope

            if delta.is_cuda and delta.dtype == torch.float64:
                from gr00t.rl.robot_control.box_distance_certificate import box_distance_certificate
                safe, _ = box_distance_certificate(delta, aa, ab, ha, hb, padding,
                                                   max_iterations=64)
            else:
                safe, _ = convex_margin_certificate(support, delta, 0., max_iterations=64)
            pairs[a, b, c] = safe
        return pairs if return_pairs else pairs.all(-1)

    @planning_precision
    def clear_pairs(self, rows, corners, margin):
        """Keep robot/obstacle identities for initial-contact departure checks."""
        center = corners.mean(-2)
        vectors = torch.stack(
            (
                corners[:, :, 4] - corners[:, :, 0],
                corners[:, :, 2] - corners[:, :, 0],
                corners[:, :, 1] - corners[:, :, 0],
            ),
            -1,
        )
        lengths = vectors.norm(dim=-2).clamp_min(1e-8)
        axes = vectors / lengths[..., None, :]
        half = lengths / 2 + (axes.abs() * margin[None, None, :, None]).sum(-2)
        extent = (axes.abs() @ half[..., None]).squeeze(-1)
        obstacle_extent = (self.axes[rows].abs() @ self.half[rows, ..., None]).squeeze(-1)
        overlap = (
            (center[:, :, None] - self.centers[rows, None]).abs()
            <= extent[:, :, None] + obstacle_extent[:, None]
        ).all(-1)
        overlap &= (self.half[rows].amin(-1) > 0)[:, None]
        result = torch.ones(overlap.shape, device=center.device, dtype=torch.bool)
        a, b, c = torch.where(overlap)
        for begin in range(0, len(a), 8192):
            aa, bb, cc = a[begin : begin + 8192], b[begin : begin + 8192], c[begin : begin + 8192]
            hit = oriented_boxes_overlap(
                center[aa, bb],
                axes[aa, bb],
                half[aa, bb],
                self.centers[rows[aa], cc],
                self.axes[rows[aa], cc],
                self.half[rows[aa], cc],
            )
            result[aa[hit], bb[hit], cc[hit]] = False
        return result


class CompositeSceneCollision:
    def __init__(self, components):
        self.components = tuple(components)
        if not self.components:
            raise ValueError("Collision prediction requires scene obstacles")

    def clear(self, rows, corners, margin):
        result = torch.ones(corners.shape[:-2], device=corners.device, dtype=torch.bool)
        for component in self.components:
            result &= component.clear(rows, corners, margin)
        return result

    def clear_pairs(self, rows, corners, margin, *, distance_margin=False):
        strict = torch.ones(corners.shape[:-2], device=corners.device, dtype=torch.bool)
        parts = []
        for component in self.components:
            pairs, required = paired_scene_clear(component, rows, corners, margin,
                                                  distance_margin=distance_margin)
            parts.append(pairs)
            strict &= required
        return torch.cat(parts, -1), strict

    def clear_distance_margin(self, rows, corners, margin, *, return_pairs=False):
        if not return_pairs:
            result=torch.ones(corners.shape[:-2],device=corners.device,dtype=torch.bool)
            for component in self.components:
                result &= distance_scene_clear(component,rows,corners,margin)
            return result
        pairs, strict = self.clear_pairs(rows, corners, margin, distance_margin=True)
        return (pairs, strict) if return_pairs else strict & pairs.all(-1)


class SelectedScene:
    """Map batched proposal/certificate owners to the original scene batch."""
    def __init__(self, scene, owners):
        self.scene, self.owners = scene, owners

    def contact_obstacle_bounds(self, rows):
        from gr00t.rl.robot_control.contact_regions import authored_obstacle_bounds
        return authored_obstacle_bounds(self.scene,self.owners[rows])

    def contact_obstacle_bodies(self, rows):
        from gr00t.rl.robot_control.contact_regions import authored_obstacle_bodies
        return authored_obstacle_bodies(self.scene,self.owners[rows])

    def clear(self, rows, corners, margin):
        return self.scene.clear(self.owners[rows], corners, margin)

    def clear_pairs(self, rows, corners, margin, *, distance_margin=False):
        return paired_scene_clear(self.scene, self.owners[rows], corners, margin,
                                  distance_margin=distance_margin)

    def clear_distance_margin(self, rows, corners, margin, *, return_pairs=False):
        if not return_pairs:
            return distance_scene_clear(self.scene, self.owners[rows], corners, margin)
        return paired_scene_clear(self.scene, self.owners[rows], corners, margin,
                                  distance_margin=True)
