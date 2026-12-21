"""Append opening-side clearance to the current composition, never recover CAD.

No existing asset or previous clearance algorithm is rewritten. The caller owns
immutable snapshots, scene-wide unions, validation and transactional publication.
All coordinates here are the current composed scene's world metres.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .initial_clearance import subtract_box
from .exclusions import exclusion_for

RULE = 'current_composition_opening_side_50mm_width_full_thickness_v1'
RESERVE_DEG = .5
SCAN_CAP_DEG = 180.
ROUNDTRIP_M = 1e-6


def protected_collider(prim):
    """Every mechanism moving body and every other dynamic body is protected."""
    from pxr import UsdPhysics
    path = str(prim.GetPath())
    if '/InteractiveDoors/' in path:
        # Only the explicitly static native frame may be cut in a mechanism.
        return '/source_frame/' not in path
    owner = prim
    while owner:
        if owner.HasAPI(UsdPhysics.RigidBodyAPI):
            api = UsdPhysics.RigidBodyAPI(owner)
            if api.GetRigidBodyEnabledAttr().Get() is not False:
                return True
        owner = owner.GetParent()
    return False


def envelope(record, triangles, groups, paths):
    """Measure the CURRENT enabled full panel, then extend each requested side."""
    from .exclusions import require_allowed_target
    require_allowed_target(record)
    candidate = json.loads(Path(record['native_candidate_result']).read_text())
    basis = np.asarray(candidate['initial_clearance']['basis'], dtype=float)
    if not np.allclose(basis @ basis.T, np.eye(3), atol=1e-8):
        raise ValueError('Nonorthogonal clearance basis: ' + record['asset_id'])
    prefix = '/Root' + record['scene_mechanism_path'] + '/door_panel/'
    selected = np.array([p.startswith(prefix) for p in paths], bool)[groups]
    points = triangles[selected].reshape(-1, 3) @ basis.T
    if not len(points):
        raise ValueError('Missing current enabled panel: ' + record['asset_id'])
    raw_low, raw_high = points.min(0), points.max(0)
    thickness = float(raw_high[1] - raw_low[1])
    if not .003 < thickness < .35:
        raise ValueError('Unexpected panel thickness: ' + str(thickness))
    radial = np.asarray(record['center']) - np.asarray(record['hinge_position'])
    velocity = record['opening_world_z_sign'] * np.array([-radial[1], radial[0], 0.])
    side = float(velocity @ basis[1])
    if abs(side) <= .01:
        raise ValueError('Ambiguous opening side: ' + record['asset_id'])
    low = raw_low - [thickness, .002, .002]
    high = raw_high + [thickness, .002, .002]
    if side < 0:
        low[1] = raw_low[1] - .05
    else:
        high[1] = raw_high[1] + .05
    return dict(asset_id=record['asset_id'], rule=RULE, basis=basis.tolist(),
                panel_low=raw_low.tolist(), panel_high=raw_high.tolist(),
                cut_low=low.tolist(), cut_high=high.tolist(),
                panel_thickness_m=thickness, opening_side_sign=int(np.sign(side)),
                opening_side_margin_m=.05, width_margin_each_side_m=thickness,
                opposite_side_and_vertical_margin_m=.002)


def subtract_union(triangles, envelopes):
    """Exact successive surface subtraction; no AABB replacement or cap faces."""
    result = np.asarray(triangles, dtype=float)
    edits = []
    for item in envelopes:
        if not len(result):
            break
        basis = np.asarray(item['basis'])
        cut = subtract_box(result @ basis.T, np.asarray(item['cut_low']), np.asarray(item['cut_high']))
        if cut is not None:
            result, area = cut
            result = result @ basis
            edits.append(dict(target=item['asset_id'], removed_surface_area_m2=area))
    return result, edits


def verify_outside(triangles, envelopes, tolerance=ROUNDTRIP_M):
    for item in envelopes:
        if not len(triangles):
            break
        if subtract_box(triangles @ np.asarray(item['basis']).T,
                        np.asarray(item['cut_low']) + tolerance,
                        np.asarray(item['cut_high']) - tolerance) is not None:
            raise ValueError('Serialized static surface remains inside clearance: ' + item['asset_id'])


def write_collision(stage, prim, triangles):
    """Override invisible collision geometry locally; visible CAD stays intact."""
    from pxr import Gf, UsdGeom, UsdPhysics, Vt
    from gr00t.rl.scene.collision_asset_publication import _make_editable, _copy_collision_properties, _collision_owner
    source_path = str(prim.GetPath())
    source = _make_editable(stage, source_path)
    if not len(triangles):
        UsdPhysics.CollisionAPI.Apply(source).CreateCollisionEnabledAttr(False)
        return dict(source=source_path, collision=None, replaced_invisible_geometry=False,
                    maximum_roundtrip_error_m=0.)
    invisible = (source.IsA(UsdGeom.Mesh)
                 and UsdGeom.Imageable(source).ComputeVisibility() == UsdGeom.Tokens.invisible)
    if invisible:
        destination = source_path
        mesh = UsdGeom.Mesh(source)
    else:
        destination = source_path + '/__CollisionSimplified1mm'
        if stage.GetPrimAtPath(destination):
            raise ValueError('Existing collision child needs explicit handling: ' + destination)
        mesh = UsdGeom.Mesh.Define(stage, destination)
        _copy_collision_properties(source, _collision_owner(source), mesh.GetPrim())
        UsdPhysics.CollisionAPI.Apply(source).CreateCollisionEnabledAttr(False)
        mesh.CreateVisibilityAttr('invisible')
        if source.IsA(UsdGeom.Mesh):
            mesh.CreateOrientationAttr(UsdGeom.Mesh(source).GetOrientationAttr().Get())
            mesh.CreateDoubleSidedAttr(UsdGeom.Mesh(source).GetDoubleSidedAttr().Get())
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    inverse = np.linalg.inv(matrix)
    world = np.asarray(triangles).reshape(-1, 3)
    points = (world @ inverse[:3, :3] + inverse[3, :3]).astype(np.float32)
    actual = points.astype(float) @ matrix[:3, :3] + matrix[3, :3]
    error = float(np.linalg.norm(actual - world, axis=1).max(initial=0.))
    if error > ROUNDTRIP_M:
        raise ValueError('Collision float32 roundtrip exceeds 1um: ' + source_path + ': ' + str(error))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(points), dtype=np.int32)))
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([points.min(0), points.max(0)])))
    mesh.CreateSubdivisionSchemeAttr('none')
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')
    return dict(source=source_path, collision=destination,
                replaced_invisible_geometry=invisible, maximum_roundtrip_error_m=error)


def verify_preserved(before, after, edits, *, motion_metadata=False):
    """Audit all original opinions except an explicit, per-prim delta whitelist."""
    from pxr import Usd
    from gr00t.rl.scene.collision_asset_publication import _attribute_digest
    changed = {item['source']: item for item in edits}
    collision_geometry = {'points', 'faceVertexCounts', 'faceVertexIndices', 'extent',
                          'subdivisionScheme', 'physics:approximation'}
    count = prims = 0
    for original in Usd.PrimRange(before.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if original.IsPseudoRoot():
            continue
        path = str(original.GetPath())
        current = after.GetPrimAtPath(path)
        if not current or original.GetTypeName() != current.GetTypeName():
            raise ValueError('Original prim lost or changed type: ' + path)
        whitelist = set()
        if path in changed:
            whitelist.add('physics:collisionEnabled')
            if changed[path]['replaced_invisible_geometry']:
                whitelist |= collision_geometry
        if motion_metadata and original.GetName() == 'hinge_joint':
            whitelist.add('physics:upperLimit')
        for attr in original.GetAttributes():
            if attr.GetName() in whitelist:
                continue
            other = current.GetAttribute(attr.GetName())
            if (not other or attr.GetTimeSamples() != other.GetTimeSamples()
                    or _attribute_digest(attr, attr.Get(), Path(before.GetRootLayer().identifier))
                    != _attribute_digest(other, other.Get(), Path(after.GetRootLayer().identifier))):
                raise ValueError('Unexpected attribute delta: ' + str(attr.GetPath()))
            for sample in attr.GetTimeSamples():
                if (_attribute_digest(attr, attr.Get(sample), Path(before.GetRootLayer().identifier))
                        != _attribute_digest(other, other.Get(sample), Path(after.GetRootLayer().identifier))):
                    raise ValueError('Unexpected animation delta: ' + str(attr.GetPath()))
            count += 1
        for rel in original.GetRelationships():
            other = current.GetRelationship(rel.GetName())
            if not other or rel.GetTargets() != other.GetTargets():
                raise ValueError('Unexpected relationship delta: ' + str(rel.GetPath()))
        old_data, new_data = original.GetCustomData(), current.GetCustomData()
        if motion_metadata:
            # Only these authored motion declarations may differ on door roots.
            for data in (old_data, new_data):
                motion = data.get('scene_mechanism_motion')
                if motion:
                    motion.pop('hinge_upper_limit_deg', None)
                data.pop('opening_clearance_revision', None)
                data.pop('geometric_opening_limit', None)
                data.pop('target_eligibility', None)
                data.pop('scene_reset_obstacles', None)
        if old_data != new_data:
            raise ValueError('Unexpected custom data delta: ' + path)
        prims += 1
    return dict(original_prims_checked=prims, original_attribute_values_checked=count,
                allowed_modified_colliders=len(changed), visible_geometry_materials_other_physics_preserved=True)
