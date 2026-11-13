"""Replay the original geometry rule for stationary jamb-mounted hardware."""

import numpy as np


def surfaces_intersect(first, second):
    """Triangle/triangle SAT, including coplanar edges; no AABB-only verdict."""
    low, high = second.min(1), second.max(1)
    for triangle in first:
        near = (high >= triangle.min(0) - 1e-10).all(1) & (low <= triangle.max(0) + 1e-10).all(1)
        others = second[near]
        if not len(others):
            continue
        edges = np.roll(triangle, -1, axis=0) - triangle
        other_edges = np.roll(others, -1, axis=1) - others
        normal = np.cross(edges[0], edges[1])
        other_normals = np.cross(other_edges[:, 0], other_edges[:, 1])
        axes = [np.broadcast_to(normal, (len(others), 3))[:, None], other_normals[:, None]]
        axes.append(np.cross(edges[None, :, None, :], other_edges[:, None, :, :]).reshape(-1, 9, 3))
        axes.append(np.broadcast_to(np.cross(normal, edges), (len(others), 3, 3)))
        axes.append(np.cross(other_normals[:, None, :], other_edges))
        axes = np.concatenate(axes, axis=1)
        norms = np.linalg.norm(axes, axis=-1, keepdims=True)
        axes = axes / np.where(norms > 1e-14, norms, 1.)
        a = np.einsum('vi,kai->kav', triangle, axes)
        b = np.einsum('kvi,kai->kav', others, axes)
        separated = (a.max(-1) < b.min(-1) - 1e-10) | (b.max(-1) < a.min(-1) - 1e-10)
        if (~separated.any(1)).any():
            return True
    return False


def restore_mount_ownership(stage, candidate):
    from pxr import Sdf, UsdGeom, UsdPhysics
    from .initial_clearance import collision_triangles
    from .source_geometry import mesh_digest

    cache = UsdGeom.XformCache()
    parts = []
    for row in candidate['assembly']['copied_geometry']:
        if row['body'] not in ('door_panel', 'source_frame'):
            continue
        prim = stage.GetPrimAtPath(row['destination_prim'])
        if prim.IsA(UsdGeom.Mesh):
            triangles = collision_triangles(prim, cache)
            if len(triangles):
                parts.append(dict(row=row, triangles=triangles, points=triangles.reshape(-1, 3)))
    hinge = np.asarray(next(h['world_position_m'] for h in candidate['all_original_hinge_markers']
                            if h['path'] == candidate['source_structure']['hinge_marker']))
    normal = np.r_[candidate['handle_geometry_proposal']['normal_xy'], 0.]
    normal /= np.linalg.norm(normal)
    axis = np.cross(normal, [0., 0., 1.])
    if (np.asarray(candidate['binding']['handle_pivot_world_m']) - hinge) @ axis < 0:
        axis = -axis
    panels = [p for p in parts if p['row']['body'] == 'door_panel']
    leaf = max(panels, key=lambda p: np.ptp(p['points'] @ axis) * np.ptp(p['points'][:, 2]))
    leaf_low = (leaf['points'] @ axis).min()
    fixed = np.concatenate([p['triangles'] for p in parts if p['row']['body'] == 'source_frame'])
    changes = []
    for part in panels:
        if part is leaf:
            continue
        points = part['points']
        width, height, depth = points @ axis, points[:, 2], points @ normal
        if not (np.ptp(width) < .12 and np.ptp(height) < .08 and np.ptp(depth) < .12
                and width.max() < leaf_low - .005
                and np.linalg.norm(points[:, :2] - hinge[:2], axis=1).max() < .12):
            continue
        # Separation on the width axis proves the original >5mm surface
        # distance requirement without an approximate nearest-point query.
        if not surfaces_intersect(part['triangles'], fixed):
            continue
        row = part['row']
        old_path = row['destination_prim']
        original = stage.GetPrimAtPath(old_path)
        digest = mesh_digest(original)
        world = cache.GetLocalToWorldTransform(original)
        path = '/World/NativeDoor/source_frame/' + original.GetName()
        if stage.GetPrimAtPath(path):
            raise ValueError('mount_recovery_destination_exists')
        Sdf.CopySpec(stage.GetRootLayer(), old_path, stage.GetRootLayer(), path)
        target = stage.GetPrimAtPath(path)
        parent = cache.GetLocalToWorldTransform(target.GetParent())
        UsdGeom.Xformable(target).MakeMatrixXform().Set(world * parent.GetInverse())
        UsdPhysics.MeshCollisionAPI(target).CreateApproximationAttr('none')
        if mesh_digest(target) != digest:
            raise ValueError('mount_recovery_changed_surface')
        stage.RemovePrim(old_path)
        row.update(body='source_frame', destination_prim=path)
        candidate['binding']['auxiliary_body_assignments'][row['source_prim']] = 'source_frame'
        changes.append(dict(source_prim=row['source_prim'], old_path=old_path, new_path=path,
                            panel_separation_lower_bound_m=float(leaf_low - width.max()),
                            surface_geometry_unchanged=True))
    return changes
