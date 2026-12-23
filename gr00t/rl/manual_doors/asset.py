"""Normalize Door232 for collection with the shared handle-driven virtual latch."""
import hashlib
import json
import math
import os
from pathlib import Path

SOURCE_PRIM = '/World/CentralEntrance/Door232'
SCENE_NAME = 'isaacsim-v1.2.4-dressed-soldiers-scene'
VERSION = 'manual_door232_native_latch_v7'
HINGE_JOINT_FRICTION = 0.0002
HINGE_DRIVE_MAX_TORQUE_NM = 0.06


def default_scene():
    return Path(os.environ.get('VLNVERSE_SCENES_ROOT', '/datasets/vlnverse_scenes')) / SCENE_NAME / 'scene.usda'


def prepare_scene(source):
    # Parallel collection ranks may share a derived cache. Publish a complete
    # mechanism and receipt before another rank consumes them.
    import fcntl
    from gr00t.rl.apps.runtime_cache import derived_cache_directory
    identity = hashlib.sha256(str(Path(source).resolve()).encode()).hexdigest()
    lock_path = derived_cache_directory('manual_door232') / (identity + '.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _prepare_scene(source)


def _prepare_scene(source):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    import numpy as np
    from gr00t.rl.apps.runtime_cache import derived_cache_directory
    source = Path(source).resolve()
    if not source.is_file():
        raise FileNotFoundError('Manual Door232 scene missing: ' + str(source))
    original = Usd.Stage.Open(str(source))
    target = original.GetPrimAtPath(SOURCE_PRIM)
    if not target:
        raise ValueError('manual requires the Door232 target: ' + SOURCE_PRIM)
    dependencies = sorted((l.realPath, Path(l.realPath).stat().st_mtime_ns, Path(l.realPath).stat().st_size)
                          for l in original.GetUsedLayers() if l.realPath)
    hinge_parameters = dict(joint_friction=HINGE_JOINT_FRICTION,
                            drive_max_torque_nm=HINGE_DRIVE_MAX_TORQUE_NM)
    key = hashlib.sha256(json.dumps((VERSION, hinge_parameters, str(source), dependencies)).encode()).hexdigest()
    directory = derived_cache_directory('manual_door232') / key
    receipt = directory / 'record.json'
    if receipt.is_file():
        return json.loads(receipt.read_text())
    directory.mkdir(parents=True, exist_ok=True)
    cache = UsdGeom.XformCache()
    body_paths = {'source_frame': SOURCE_PRIM + '/Door232',
                  'door_panel': SOURCE_PRIM + '/Door232_Prop',
                  'door_handle': SOURCE_PRIM + '/Door232_Handle'}
    originals = {name: original.GetPrimAtPath(path) for name, path in body_paths.items()}
    if not all(originals.values()):
        raise ValueError('Door232 native body hierarchy changed')
    hinges = [p for p in Usd.PrimRange(target) if p.IsA(UsdPhysics.RevoluteJoint)]
    if {p.GetName() for p in hinges} != {'Prop_joint', 'Handle_joint'}:
        raise ValueError('Door232 must retain its original hinge and handle, without an invented latch')
    hinge = next(p for p in hinges if p.GetName() == 'Prop_joint')
    handle = next(p for p in hinges if p.GetName() == 'Handle_joint')
    def pivot(joint):
        j = UsdPhysics.Joint(joint)
        body = original.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0])
        return cache.GetLocalToWorldTransform(body).Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get()))
    hp, lever_pivot = pivot(hinge), pivot(handle)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(originals['door_panel']).ComputeAlignedRange()
    low, high = np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())
    # This fixed south entrance is thin in world Y. Preserve source world pose.
    if not high[1] - low[1] < .2 or not high[0] - low[0] > .5:
        raise ValueError('Door232 no longer matches the measured south entrance frame')
    center = ((low + high) / 2).tolist(); center[2] = 0.
    yaw = -math.pi / 2
    def frame(position):
        matrix = Gf.Matrix4d(1.)
        matrix.SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), -90.))
        matrix.SetTranslateOnly(Gf.Vec3d(*position))
        return matrix
    root_frame = frame(center)
    world = {'source_frame': root_frame, 'door_panel': frame(hp), 'door_handle': frame(lever_pivot)}
    flattened = original.Flatten()
    mechanism = Usd.Stage.CreateNew(str(directory / 'mechanism.usda'))
    root = UsdGeom.Xform.Define(mechanism, '/Door232').GetPrim()
    mechanism.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(mechanism, 'Z'); UsdGeom.SetStageMetersPerUnit(mechanism, 1.)
    UsdGeom.Xformable(root).AddTransformOp().Set(root_frame)
    def transform(prim, matrix):
        xf = UsdGeom.Xformable(prim); xf.ClearXformOpOrder(); xf.AddTransformOp(opSuffix='manual').Set(matrix)
    for name, old in originals.items():
        dest = '/Door232/' + name
        Sdf.CopySpec(flattened, old.GetPath(), mechanism.GetRootLayer(), dest)
        body = mechanism.GetPrimAtPath(dest)
        transform(body, world[name] * root_frame.GetInverse())
        for child in list(body.GetChildren()):
            old_child = original.GetPrimAtPath(str(old.GetPath()) + '/' + child.GetName())
            if child.IsA(UsdPhysics.Joint):
                mechanism.RemovePrim(child.GetPath())
            elif child.IsA(UsdGeom.Xformable):
                transform(child, cache.GetLocalToWorldTransform(old_child) * world[name].GetInverse())
        for p in Usd.PrimRange(body):
            if p.HasAPI(UsdPhysics.ArticulationRootAPI): p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if p.IsA(UsdGeom.Mesh):
                role = 'frame' if name == 'source_frame' else 'panel_body' if name == 'door_panel' else 'handle_attachment'
                # Each original collision piece remains unchanged. Only the
                # elongated lever pieces are used for grasp measurements.
                if name == 'door_handle' and '/Collisions/' in str(p.GetPath()):
                    pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get())
                    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(p) * world[name].GetInverse())
                    values = pts @ matrix[:3, :3] + matrix[3, :3]
                    span = np.ptp(values, axis=0)
                    if span[1] > max(.04, 2 * span[2]): role = 'handle'
                p.SetCustomDataByKey('native_cad_role', role)
    # Keep material bindings within the referenced mechanism namespace.
    for scope in ('Looks', 'Physics'):
        source_scope = Sdf.Path(SOURCE_PRIM + '/' + scope)
        if original.GetPrimAtPath(source_scope):
            Sdf.CopySpec(flattened, source_scope, mechanism.GetRootLayer(), '/Door232/' + scope)
    prefixes = {Sdf.Path(old): Sdf.Path('/Door232/' + name)
                for name, old in body_paths.items()}
    prefixes[Sdf.Path(SOURCE_PRIM)] = Sdf.Path('/Door232')
    def rebase(path):
        for old, new in prefixes.items():
            if path.HasPrefix(old):
                return path.ReplacePrefix(old, new)
        return path
    for prim in mechanism.Traverse():
        for rel in prim.GetRelationships():
            targets = rel.GetTargets()
            if targets:
                rel.SetTargets([rebase(path) for path in targets])
        for attr in prim.GetAttributes():
            connections = attr.GetConnections()
            if connections:
                attr.SetConnections([rebase(path) for path in connections])
    frame_body = mechanism.GetPrimAtPath('/Door232/source_frame')
    UsdPhysics.ArticulationRootAPI.Apply(frame_body)
    fixed = UsdPhysics.FixedJoint.Define(mechanism, '/Door232/source_frame/fixed_joint')
    fixed.CreateBody1Rel().SetTargets([frame_body.GetPath()])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(*center))
    fixed.CreateLocalRot0Attr(Gf.Quatf(root_frame.ExtractRotationQuat()))
    mapping = {str(p.GetPath()): '/Door232/' + name for name, p in originals.items()}
    for source_joint, name, parent in ((hinge, 'hinge_joint', 'source_frame'), (handle, 'handle_joint', 'door_panel')):
        path = '/Door232/' + parent + '/' + name
        Sdf.CopySpec(flattened, source_joint.GetPath(), mechanism.GetRootLayer(), path)
        j = UsdPhysics.RevoluteJoint(mechanism.GetPrimAtPath(path)); old = UsdPhysics.Joint(source_joint)
        flip = j.GetUpperLimitAttr().Get() <= 0. and j.GetLowerLimitAttr().Get() < 0.
        if name == 'handle_joint':
            old_body = original.GetPrimAtPath(old.GetBody0Rel().GetTargets()[0])
            joint_rotation = cache.GetLocalToWorldTransform(old_body).ExtractRotationQuat() * Gf.Quatd(old.GetLocalRot0Attr().Get())
            unit = Gf.Vec3d(*{'X': (1,0,0), 'Y': (0,1,0), 'Z': (0,0,1)}[str(j.GetAxisAttr().Get())])
            axis_world = np.asarray(Gf.Rotation(joint_rotation).TransformDir(unit))
            lever_parts = [p for p in Usd.PrimRange(mechanism.GetPrimAtPath('/Door232/door_handle'))
                           if p.GetCustomDataByKey('native_cad_role') == 'handle']
            if not lever_parts: raise ValueError('Manual handle has no measured lever collider')
            points = []
            for p in lever_parts:
                xf = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(p))
                pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get())
                points.append(pts @ xf[:3,:3] + xf[3,:3])
            lever_delta = np.concatenate(points).mean(0) - np.asarray(lever_pivot)
            flip = np.cross(axis_world, lever_delta)[2] > 0.
        if flip:
            lower, upper = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
            j.GetLowerLimitAttr().Set(-upper); j.GetUpperLimitAttr().Set(-lower)
        axis = j.GetAxisAttr().Get() or 'X'
        inverse_axis = {'X': 'Y', 'Y': 'Z', 'Z': 'X'}[axis]
        reverse = Gf.Rotation(Gf.Vec3d(*{'X': (1,0,0), 'Y': (0,1,0), 'Z': (0,0,1)}[inverse_axis]), 180.).GetQuat()
        for index in (0, 1):
            body_path = getattr(old, f'GetBody{index}Rel')().GetTargets()[0]
            old_world = cache.GetLocalToWorldTransform(original.GetPrimAtPath(body_path))
            new_name = next(k for k, v in body_paths.items() if v == str(body_path))
            local_pos = getattr(old, f'GetLocalPos{index}Attr')().Get()
            local_rot = getattr(old, f'GetLocalRot{index}Attr')().Get()
            global_pos = old_world.Transform(Gf.Vec3d(local_pos))
            new_local = world[new_name].GetInverse().Transform(global_pos)
            rotation = world[new_name].ExtractRotationQuat().GetInverse() * old_world.ExtractRotationQuat() * Gf.Quatd(local_rot)
            if flip: rotation = rotation * reverse
            getattr(j, f'GetBody{index}Rel')().SetTargets([mapping[str(body_path)]])
            getattr(j, f'GetLocalPos{index}Attr')().Set(Gf.Vec3f(new_local))
            getattr(j, f'GetLocalRot{index}Attr')().Set(Gf.Quatf(rotation))
        if flip:
            drive = UsdPhysics.DriveAPI(j, 'angular')
            for attr in (drive.GetTargetPositionAttr(), drive.GetTargetVelocityAttr()):
                value = attr.Get()
                if value is not None: attr.Set(-value)
        if name == 'hinge_joint':
            j.GetLowerLimitAttr().Set(0.); j.GetUpperLimitAttr().Set(90.)
            # Apply collection settings only to new derived mechanisms. Replay
            # restores each canonical episode's captured asset snapshot.
            j.GetPrim().CreateAttribute('physxJoint:jointFriction', Sdf.ValueTypeNames.Float).Set(HINGE_JOINT_FRICTION)
            UsdPhysics.DriveAPI(j, 'angular').CreateMaxForceAttr(HINGE_DRIVE_MAX_TORQUE_NM)
        else:
            # Match DoorMan's handle drive, using the minimum randomized
            # torque. Reset targets the horizontal (zero-angle) handle pose.
            j.GetLowerLimitAttr().Set(0.); j.GetUpperLimitAttr().Set(45.)
            j.GetPrim().CreateAttribute('physxJoint:jointFriction', Sdf.ValueTypeNames.Float).Set(0.)
            drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), 'angular')
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(50.)
            drive.CreateDampingAttr(.5)
            drive.CreateMaxForceAttr(1.)
            drive.CreateTargetPositionAttr(0.)
            drive.CreateTargetVelocityAttr(0.)
    root.SetCustomDataByKey('native_cad_mode', 'complete_source_cad_v1')
    root.SetCustomDataByKey('manual_source_prim', SOURCE_PRIM)
    root.SetCustomDataByKey('manual_native_latch_joint', False)
    width, height = float(high[0] - low[0]), float(high[2] - low[2])
    root.SetCustomDataByKey('doorWidth', width)
    root.SetCustomDataByKey('doorHeight', height)
    from gr00t.rl.envs.door.reset_sampling import collider_boxes
    boxes = collider_boxes(mechanism, root, relative_to=mechanism.GetPseudoRoot(), omit_floors=True)
    root.SetCustomDataByKey('scene_reset_obstacles', json.dumps(boxes,default=lambda v:v.tolist()))
    mechanism.GetRootLayer().Save()
    scene = Usd.Stage.CreateNew(str(directory / 'scene.usda'))
    scene_root = UsdGeom.Xform.Define(scene, '/Root').GetPrim(); scene.SetDefaultPrim(scene_root)
    scene_root.GetReferences().AddReference(str(source), '/World')
    UsdGeom.SetStageUpAxis(scene, 'Z'); UsdGeom.SetStageMetersPerUnit(scene, 1.)
    selected = scene.OverridePrim('/Root/CentralEntrance/Door232')
    selected.GetReferences().SetReferences([Sdf.Reference(str(directory / 'mechanism.usda'), '/Door232')])
    selected.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    transform(selected, root_frame)
    for old_name in ('Door232', 'Door232_Prop', 'Door232_Handle'):
        scene.OverridePrim('/Root/CentralEntrance/Door232/' + old_name).SetActive(False)
    scene.GetRootLayer().Save()
    q = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
    record = dict(id='manual:Door232', asset_id='manual:Door232', scene_id='manual_dressed_soldiers',
        scene_provider='manual', source_usd=str(directory/'scene.usda'), scene_usd_path=str(directory/'scene.usda'),
        collision_scene_usd=str(directory/'scene.usda'), original_scene_usd=str(source),
        source_prim='/Root/CentralEntrance/Door232', scene_mechanism_path='/CentralEntrance/Door232',
        scene_articulation_root='source_frame', center=center, yaw_rad=yaw, normal_xy=[0.,-1.], tangent_xy=[1.,0.],
        hinge_position=list(hp), door_width_m=width, door_height_m=height,
        hinge_side='left' if hp[0]<center[0] else 'right', door_open_io='in',
        opening_world_z_sign=-1., max_open_angle_deg=float(UsdPhysics.RevoluteJoint(mechanism.GetPrimAtPath('/Door232/source_frame/hinge_joint')).GetUpperLimitAttr().Get()),
        # Reset proposals lie within 3m; 5m also covers robot and camera offsets.
        # Only the raster is bounded: physics and triangle planning use the whole scene.
        reset_map_bounds_xy=[[center[0]-5., center[1]-5.], [center[0]+5., center[1]+5.]],
        root_quat=q, native_latch_joint=False, lock_policy='shared_native_handle_latch', manual_binding_version=VERSION,
        hinge_parameters=hinge_parameters)
    receipt.write_text(json.dumps(record, indent=2))
    return record
