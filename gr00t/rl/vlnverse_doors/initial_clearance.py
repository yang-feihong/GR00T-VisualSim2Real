"""Offline, collision-only subtraction of the accepted closed-door envelope.

The visible CAD, door joints and source scene remain untouched. Outputs are
asset layers referring only to the persistent asset bank and original scenes.
"""

import numpy as np


def collision_triangles(prim, cache):
    """Use exact mesh or box surfaces; never substitute an object's AABB."""
    from pxr import UsdGeom
    from gr00t.rl.scene.collision_grid import mesh_triangles

    if prim.IsA(UsdGeom.Mesh):
        return mesh_triangles(prim, cache)
    if prim.IsA(UsdGeom.Cube):
        half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        points = np.array([[x, y, z] for x in (-half, half)
                           for y in (-half, half) for z in (-half, half)])
        faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
                          [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                          [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        return (points @ matrix[:3, :3] + matrix[3, :3])[faces]
    raise ValueError('unsupported_collision_geometry:' + str(prim.GetPath()))


def clip_polygon(poly, axis, value, above):
    """Clip a convex polygon against one closed half-space."""
    if not len(poly):
        return np.empty((0, 3))
    result = []
    previous = poly[-1]
    previous_inside = previous[axis] >= value if above else previous[axis] <= value
    for current in poly:
        inside = current[axis] >= value if above else current[axis] <= value
        if inside != previous_inside:
            fraction = (value - previous[axis]) / (current[axis] - previous[axis])
            result.append(previous + fraction * (current - previous))
        if inside:
            result.append(current)
        previous, previous_inside = current, inside
    return np.asarray(result, dtype=float).reshape(-1, 3)


def triangulate(poly):
    if len(poly) < 3:
        return np.empty((0, 3, 3))
    return np.asarray([[poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1)])


def subtract_box(triangles, low, high):
    """Retain the exact surface outside a box; return None when no area is cut."""
    triangles = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
    near = (triangles.max(1) >= low).all(1) & (triangles.min(1) <= high).all(1)
    if not near.any():
        return None
    outside = [triangles[~near]]
    removed_area = 0.
    for triangle in triangles[near]:
        polygon = triangle
        for axis in range(3):
            for value, above in ((low[axis], True), (high[axis], False)):
                if not len(polygon):
                    break
                outside.append(triangulate(clip_polygon(polygon, axis, value, not above)))
                polygon = clip_polygon(polygon, axis, value, above)
        inside = triangulate(polygon)
        if len(inside):
            removed_area += float(np.linalg.norm(np.cross(
                inside[:, 1] - inside[:, 0], inside[:, 2] - inside[:, 0]), axis=1).sum() / 2)
    if removed_area < 1e-10:
        return None
    arrays = [p for p in outside if len(p)]
    return (np.concatenate(arrays) if arrays else np.empty((0, 3, 3))), removed_area


def panel_envelope(stage, candidate):
    """Include every enabled panel-body part, not just its largest center pane."""
    from pxr import UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    parts = []
    for row in candidate['assembly']['copied_geometry']:
        if row['body'] != 'door_panel':
            continue
        prim = stage.GetPrimAtPath(row['destination_prim'])
        if (not prim.HasAPI(UsdPhysics.CollisionAPI)
                or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False):
            continue
        triangles = collision_triangles(prim, cache)
        if len(triangles):
            parts.append(triangles)
    if not parts:
        raise ValueError('no_enabled_panel_geometry')
    normal = np.asarray(candidate['handle_geometry_proposal']['normal_xy'], dtype=float)
    normal /= np.linalg.norm(normal)
    tangent = np.array([-normal[1], normal[0]])
    basis = np.array([[*tangent, 0.], [*normal, 0.], [0., 0., 1.]]).T
    points = np.concatenate(parts).reshape(-1, 3) @ basis
    low, high = points.min(0), points.max(0)
    thickness = float(high[1] - low[1])
    if not .003 < thickness < .35:
        raise ValueError('unexpected_panel_thickness:' + str(thickness))
    margin = np.array([thickness / 2, .002, .002])
    return basis, low - margin, high + margin, thickness


def clear_colliders(stage, basis, low, high, *, excluded=None, only_below=None, verify_only=False):
    """Subtract from all overlapping static collider owners, regardless of label."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt
    from .source_geometry import mesh_digest

    cache = UsdGeom.XformCache()
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                             ['default', 'render', 'proxy'], False, True)
    edits = []
    inspected = 0
    # Collect before adding proxies, so derived meshes are never processed twice.
    for owner in list(stage.Traverse()):
        path = str(owner.GetPath())
        if excluded and (path == excluded or path.startswith(excluded + '/')):
            continue
        if only_below and not path.startswith(only_below + '/'):
            continue
        if (not owner.HasAPI(UsdPhysics.CollisionAPI)
                or UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get() is False):
            continue
        inspected += 1
        box = bounds.ComputeWorldBound(owner).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        corners = np.array([[x, y, z] for x in (box.GetMin()[0], box.GetMax()[0])
                            for y in (box.GetMin()[1], box.GetMax()[1])
                            for z in (box.GetMin()[2], box.GetMax()[2])]) @ basis
        if np.any(corners.max(0) < low) or np.any(corners.min(0) > high):
            continue
        meshes = [p for p in Usd.PrimRange(owner) if p.IsA(UsdGeom.Gprim)]
        parts = [collision_triangles(p, cache) for p in meshes]
        parts = [p for p in parts if len(p)]
        if not parts:
            raise ValueError('overlapping_nonmesh_collider:' + path)
        triangles = np.concatenate(parts) @ basis
        cut = subtract_box(triangles, low, high)
        approximation = (UsdPhysics.MeshCollisionAPI(owner).GetApproximationAttr().Get()
                         if owner.HasAPI(UsdPhysics.MeshCollisionAPI) else 'none')
        if cut is None:
            if approximation not in ('convexHull', 'convexDecomposition', 'boundingCube', 'boundingSphere'):
                continue
            cut = triangles, 0.
        outside, area = cut
        if len(outside) and subtract_box(outside, low + 1e-7, high - 1e-7) is not None:
            raise ValueError('clearance_subtraction_left_surface_inside:' + path)
        if verify_only:
            edits.append(dict(owner=path, remaining_surface_area_m2=area))
            continue
        digests = {str(p.GetPath()): mesh_digest(p) for p in meshes}
        for prim in Usd.PrimRange(owner):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        proxy_path = None
        if len(outside):
            proxy_path = path + '_initial_clearance_collision'
            if stage.GetPrimAtPath(proxy_path):
                raise ValueError('clearance_proxy_already_exists:' + proxy_path)
            proxy = UsdGeom.Mesh.Define(stage, proxy_path)
            world_points = (outside @ basis.T).reshape(-1, 3)
            inverse = np.asarray(cache.GetLocalToWorldTransform(owner.GetParent()).GetInverse())
            points = (world_points @ inverse[:3, :3] + inverse[3, :3]).astype(np.float32)
            proxy.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
            proxy.CreateFaceVertexCountsAttr([3] * len(outside))
            proxy.CreateFaceVertexIndicesAttr(list(range(len(points))))
            proxy.CreateExtentAttr([Gf.Vec3f(*points.min(0).tolist()), Gf.Vec3f(*points.max(0).tolist())])
            proxy.CreateSubdivisionSchemeAttr('none')
            proxy.CreateVisibilityAttr('invisible')
            UsdPhysics.CollisionAPI.Apply(proxy.GetPrim()).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(proxy.GetPrim()).CreateApproximationAttr('none')
            actual = collision_triangles(proxy.GetPrim(), UsdGeom.XformCache()) @ basis
            if subtract_box(actual, low + 1e-6, high - 1e-6) is not None:
                raise ValueError('serialized_clearance_proxy_intrudes:' + path)
        if any(mesh_digest(stage.GetPrimAtPath(p)) != digest for p, digest in digests.items()):
            raise ValueError('clearance_changed_visible_geometry:' + path)
        edits.append(dict(owner=path, collision=proxy_path, removed_surface_area_m2=area,
                          visible_meshes_unchanged=True, original_meshes=len(digests)))
    return edits, inspected


def clear_compiled_frames(stage, records, *, scene_root='/Root', verify_only=False):
    """Retain closed-panel clearance after all neighbouring frames are installed.

    Run offline on the unshifted compiled room. Individual candidate clearance
    cannot see colliders introduced by another candidate's measured frame.
    Only frame collision surfaces are cut; panels and visible CAD are retained.
    """
    import json
    from pathlib import Path
    from .final_selection import INITIAL_CLEARANCE_RULE

    root = stage.GetPrimAtPath(scene_root)
    paths = root.GetCustomDataByKey('scene_mechanism_paths') or ()
    owners = {stage.GetPrimAtPath(scene_root + path).GetCustomDataByKey(
        'scene_mechanism_asset_id'): scene_root + path for path in paths}
    if len(owners) != len(paths) or set(owners) != {r['asset_id'] for r in records}:
        raise ValueError('Compiled frame clearance requires every registered door')
    envelopes = []
    for record in records:
        candidate = json.loads(Path(record['native_candidate_result']).read_text())
        clearance = candidate['initial_clearance']
        if (candidate['asset_id'] != record['asset_id']
                or clearance['rule'] != INITIAL_CLEARANCE_RULE
                or not clearance['geometric_verification_passed']):
            raise ValueError('Compiled frame clearance has unverified candidate inputs')
        envelopes.append((record['asset_id'], np.asarray(clearance['basis']),
                          np.asarray(clearance['cut_low']), np.asarray(clearance['cut_high'])))
    reports = []
    for target, basis, low, high in envelopes:
        for neighbour, path in owners.items():
            if neighbour == target:
                continue
            edits, _ = clear_colliders(stage, basis, low, high,
                only_below=path + '/source_frame', verify_only=verify_only)
            if edits:
                reports.append(dict(target=target, frame=neighbour, edits=edits))
    if not verify_only:
        # Recheck the composed result, including all generated collision proxies.
        for target, basis, low, high in envelopes:
            for neighbour, path in owners.items():
                if neighbour == target:
                    continue
                remaining, _ = clear_colliders(stage, basis, low + 1e-6, high - 1e-6,
                    only_below=path + '/source_frame', verify_only=True)
                if remaining:
                    raise ValueError('Compiled neighbouring frame still intrudes: ' + path)
    return reports


def clear_one(task):
    """Write and independently reopen one asset's cleared frame/scene layers."""
    import hashlib
    import json
    from pathlib import Path
    from pxr import Usd, UsdGeom
    from .collision_clearance import _overlay
    from .final_selection import INITIAL_CLEARANCE_RULE
    from .source_geometry import mesh_digest
    from .asset_recovery import recovered_base_candidate

    row, configured, output = task
    scene_id, name = row['asset_id'].split(':')
    source_candidate = recovered_base_candidate(configured, row)
    vertical = Path(configured).parent / 'vertical' / scene_id / (name + '.json')
    if row.get('collision_vertical_clearance') and vertical.is_file():
        saved = json.loads(vertical.read_text())
        if saved.get('vertical_restoration_verified', {}).get('parent_sha256') == hashlib.sha256(source_candidate.read_bytes()).hexdigest():
            source_candidate = vertical
    candidate = json.loads(source_candidate.read_text())
    if row.get('collision_vertical_clearance') and not candidate.get('vertical_restoration_verified'):
        # These accepted assets had additional floor/ceiling edits before the
        # final closed-door cut. Do not replace those edits with an initial-box
        # cut or silently publish source CAD as an equivalent restoration.
        return dict(asset_id=row['asset_id'], status='vertical_restoration_required',
                    source_candidate=str(source_candidate),
                    original_vertical_clearance=row['collision_vertical_clearance'])
    destination = Path(output) / scene_id / (name + '.json')
    if destination.is_file():
        from .asset_recovery import _audit_candidate
        existing = json.loads(destination.read_text())
        receipt = existing.get('initial_clearance', {})
        if (existing.get('asset_id') == row['asset_id']
                and receipt.get('rule') == INITIAL_CLEARANCE_RULE
                and receipt.get('geometric_verification_passed') is True
                and receipt.get('source_candidate_sha256') == hashlib.sha256(source_candidate.read_bytes()).hexdigest()):
            _audit_candidate(existing)
            return dict(asset_id=row['asset_id'], status='clearance_verified',
                        candidate=str(destination), resumed=True,
                        collision_scene_usd=existing['source_structure']['collision_scene_usd'],
                        frame_edits=len(receipt['frame_edits']), scene_edits=len(receipt['scene_edits']),
                        geometric_verification_passed=True)
    native_layer, native = _overlay(candidate['generated_usd'])
    basis, low, high, thickness = panel_envelope(native, candidate)
    frame_path = '/World/NativeDoor/source_frame'
    frame_edits, checked_frame = clear_colliders(native, basis, low, high, only_below=frame_path)
    scene_source = candidate['source_structure'].get('collision_scene_usd', row['source_usd'])
    candidate['source_structure']['source_usd'] = row['source_usd']
    scene_layer, scene = _overlay(scene_source)
    scene_edits, checked_scene = clear_colliders(scene, basis, low, high, excluded=row['source_prim'])
    folder = Path(output) / scene_id
    folder.mkdir(parents=True, exist_ok=True)
    native_path = folder / (name + '.usdc')
    native_layer.Export(str(native_path))
    candidate['generated_usd'] = str(native_path)
    scene_path = Path(scene_source)
    if scene_edits:
        scene_path = folder / (name + '_scene.usda')
        scene_layer.Export(str(scene_path))
    candidate['source_structure']['collision_scene_usd'] = str(scene_path)
    cache = UsdGeom.XformCache()
    for edit in frame_edits:
        if not edit['collision']:
            continue
        prim = native.GetPrimAtPath(edit['collision'])
        owner = next(r for r in candidate['assembly']['copied_geometry']
                     if r['destination_prim'] == edit['owner'])
        candidate['assembly']['copied_geometry'].append(dict(
            owner, destination_prim=edit['collision'], collision_only=True,
            geometry_sha256=mesh_digest(prim),
            source_world_transform=np.asarray(cache.GetLocalToWorldTransform(prim)).tolist()))
    verification = {}
    for kind, path, kwargs in (
        ('frame', native_path, dict(only_below=frame_path)),
        ('scene', scene_path, dict(excluded=row['source_prim'])),
    ):
        stage = Usd.Stage.Open(str(path))
        remaining, inspected = clear_colliders(stage, basis, low + 1e-6, high - 1e-6,
                                              verify_only=True, **kwargs)
        if remaining:
            raise ValueError('saved_' + kind + '_clearance_failed:' + repr(remaining))
        verification[kind] = dict(colliders_checked=inspected, remaining=0)
    receipt = dict(asset_id=row['asset_id'], rule=INITIAL_CLEARANCE_RULE,
                   basis=basis.tolist(), cut_low=low.tolist(), cut_high=high.tolist(),
                   panel_body_thickness_m=thickness, side_clearance_m=thickness / 2,
                   normal_vertical_clearance_m=.002,
                   geometric_verification_passed=True, verification=verification,
                   frame_edits=frame_edits, scene_edits=scene_edits,
                   frame_colliders_checked=checked_frame, scene_colliders_checked=checked_scene,
                   physical_retest_performed=False, source_candidate=str(source_candidate),
                   source_candidate_sha256=hashlib.sha256(source_candidate.read_bytes()).hexdigest())
    candidate['initial_clearance'] = receipt
    # Restoration never promotes historical physics flags into a new retest.
    candidate['physical_validation_complete'] = False
    destination = folder / (name + '.json')
    destination.write_text(json.dumps(candidate, indent=2) + '\n')
    return dict(asset_id=row['asset_id'], status='clearance_verified',
                candidate=str(destination), collision_scene_usd=str(scene_path),
                frame_edits=len(frame_edits), scene_edits=len(scene_edits),
                geometric_verification_passed=True)


def clear_bank(selection_path, configured, output, *, workers=8):
    import json
    from pathlib import Path
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from .asset_bank import load_accepted_roster
    rows = load_accepted_roster(selection_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(clear_one, (r, configured, str(output))): r for r in rows}
        for job in as_completed(jobs):
            try:
                results.append(job.result())
            except Exception as error:
                results.append(dict(asset_id=jobs[job]['asset_id'], status='clearance_error',
                                    error_type=type(error).__name__, error=str(error)))
            progress = dict(target=len(rows), finished=len(results), runtime_published=False,
                            results=results)
            temporary = output / 'clearance_progress.json.tmp'
            temporary.write_text(json.dumps(progress, indent=2) + '\n')
            temporary.replace(output / 'clearance_progress.json')
            print('INITIAL_CLEARANCE', len(results), len(rows), results[-1]['status'], flush=True)
    return results
