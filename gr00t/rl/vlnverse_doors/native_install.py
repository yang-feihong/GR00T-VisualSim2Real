"""Install complete native CAD on the existing Doorman joint/name contract."""
import json
import math
import numpy as np

from .source_geometry import copy_mesh_geometry,mesh_digest


def load_native_binding(record):
    from .exclusions import require_allowed_target
    require_allowed_target(record)
    from pathlib import Path
    repository=Path(__file__).resolve().parents[3]
    def runtime_path(value):
        path=Path(value)
        return path if path.is_absolute() else repository/path
    candidate_path=record.get('native_candidate_result')
    if candidate_path:
        candidate_path=runtime_path(candidate_path)
        import hashlib
        expected=record.get('native_candidate_sha256')
        if expected and hashlib.sha256(candidate_path.read_bytes()).hexdigest()!=expected:
            raise ValueError('final_native_candidate_changed')
        candidate=json.loads(candidate_path.read_text())
        require_allowed_target(candidate)
        if candidate.get('diagnostic_only',False):
            raise ValueError('diagnostic_candidate_cannot_be_installed_in_runtime')
        if (candidate['scene_id']!=record['scene_id'] or candidate['source_prim']!=record['source_prim']
                or candidate['status']!='articulation_candidate_generated'
                or not candidate['assembly'].get('fixed_base')):
            raise ValueError('native_candidate_does_not_match_source_fixed_base_asset')
        checkpoint_path=runtime_path(candidate['source_checkpoint'])
        expected=record.get('runtime_binding_sha256')
        if expected and hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()!=expected:
            raise ValueError('final_native_binding_changed')
        checkpoint=json.loads(checkpoint_path.read_text())
        expected=record.get('runtime_geometry_sha256')
        if expected and hashlib.sha256(runtime_path(candidate['generated_usd']).read_bytes()).hexdigest()!=expected:
            raise ValueError('final_native_geometry_changed')
        checkpoint['adapted_candidate_geometry']=dict(usd=str(runtime_path(candidate['generated_usd'])),
            rows=candidate['assembly']['copied_geometry'],result_path=str(candidate_path))
        checkpoint['hinge_markers']=[h for h in checkpoint['hinge_markers']
            if h['path']==candidate['source_structure']['hinge_marker']]
        if len(checkpoint['hinge_markers'])!=1:raise ValueError('native_candidate_primary_hinge_missing')
        return candidate['binding'],checkpoint
    raise ValueError('VLNVerse runtime requires an adapted native_candidate_result; legacy pilot bindings are unsupported')


def configure_native_asset(asset,record,binding,checkpoint):
    """Fix source mounting coordinates without changing source CAD or opening."""
    from .exclusions import require_allowed_target
    require_allowed_target(record)
    normal=np.asarray(record['normal_xy']);tangent=np.array([-normal[1],normal[0]])
    delta=np.asarray(binding['handle_pivot_world_m'])-np.asarray(record['center'])
    mount=np.array([delta[:2]@normal,delta[:2]@tangent,delta[2]])
    free_sign=1. if record['hinge_side']=='left' else -1.
    if mount[1]*free_sign<=0:raise ValueError('native_handle_not_opposite_source_hinge')
    if record['opening_world_z_sign']!=binding['opening_world_z_sign']:
        raise ValueError('native_opening_direction_does_not_match_fixed_asset_direction')
    asset.fitted_handle_local_m=tuple(mount)
    asset.rand_door_handle_height=float(mount[2])
    asset.rand_door_handle_width=float(record['door_width_m']/2-free_sign*mount[1])
    asset.native_geometry_binding=dict(binding=binding,checkpoint=checkpoint,reference_center=record['center'],
                                       reference_yaw_rad=record['yaw_rad'],body_measurement_prims=record['source_leaf_body_prims'])
    record['native_geometry_binding']=binding
    record['native_geometry_asset_id']=checkpoint['asset_id']


def install_native_cad(stage,path,spec):
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    binding=spec['binding'];record=spec['checkpoint']
    candidate=record.get('adapted_candidate_geometry')
    source=Usd.Stage.Open(candidate['usd'] if candidate else record['geometry_usd']);source_cache=UsdGeom.XformCache()
    reference=Gf.Matrix4d(1.)
    reference.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),math.degrees(spec['reference_yaw_rad'])))
    reference.SetTranslateOnly(Gf.Vec3d(*spec['reference_center']))
    inverse_reference=reference.GetInverse()
    # Generated shapes are nonphysical measurement guides for snapshots.
    # Rendered and colliding shapes use source CAD geometry.
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if prim.IsA(UsdGeom.Gprim):
            UsdGeom.Imageable(prim).CreateVisibilityAttr('invisible')
            if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    handles=set(binding['handle_mesh_source_prims']);measurement=set(spec['body_measurement_prims'])
    rows=[];hinge=np.asarray(record['hinge_markers'][0]['world_position_m']);exempt=[]
    all_rows=(candidate['rows'] if candidate else
        list(record['meshes'])+[dict(r,source_prim=r['path']) for r in record.get('nonmesh_geometry',[])])
    for index,row in enumerate(all_rows):
        source_path=row['source_prim'];original=source.GetPrimAtPath(row['destination_prim'])
        if candidate:
            # Face partitions, authorized mount/side translations and small
            # frame-gap derivatives are already present in this source CAD.
            # Re-inferencing whole source meshes here would undo those edits.
            body=row['body']
            if body=='door_handle':role='handle'
            elif body=='source_frame':role='frame'
            else:role='panel_body' if source_path in measurement else 'panel_attachment'
        elif source_path in handles:body='door_handle';role='handle'
        elif row['role']=='moving_leaf_including_hardware':
            body='door_panel';role='panel_body' if source_path in measurement else 'panel_attachment'
        elif row['role']=='stationary_frame':body='source_frame';role='frame'
        else:
            body=binding.get('auxiliary_body_assignments',{}).get(source_path)
            if body not in ('source_frame','door_panel','door_handle'):raise ValueError('native_auxiliary_binding_missing:'+source_path)
            role='auxiliary'
        parent=path+'/'+body
        UsdGeom.Xform.Define(stage,parent)
        target=stage.DefinePrim(parent+'/native_cad/source_%04d'%index,original.GetTypeName())
        copy_mesh_geometry(original,target)
        destination_cache=UsdGeom.XformCache()
        local_parent=(destination_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))*
                      destination_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).GetInverse())
        original_world=source_cache.GetLocalToWorldTransform(original)
        UsdGeom.Xformable(target).AddTransformOp().Set(original_world*inverse_reference*local_parent.GetInverse())
        UsdGeom.Imageable(target).CreateVisibilityAttr('invisible' if row.get('collision_only') else 'inherited')
        target.SetCustomDataByKey('native_cad_role',role)
        target.SetCustomDataByKey('source_prim',source_path)
        if mesh_digest(original)!=mesh_digest(target):raise ValueError('native_cad_changed:'+source_path)
        collision=UsdPhysics.CollisionAPI.Apply(target)
        original_collision=UsdPhysics.CollisionAPI(original)
        collision.CreateCollisionEnabledAttr(original_collision.GetCollisionEnabledAttr().Get() is not False if candidate else True)
        if original.IsA(UsdGeom.Mesh):
            UsdPhysics.MeshCollisionAPI.Apply(target).CreateApproximationAttr('none' if body=='source_frame' else 'convexDecomposition')
            if body!='source_frame':
                from .native_articulation import configure_native_dynamic_collision
                configure_native_dynamic_collision(target,binding.get('dynamic_collision_backend','convexDecomposition'))
            points=np.asarray(UsdGeom.Mesh(original).GetPointsAttr().Get(),dtype=float)
            xf=np.asarray(original_world);world=points@xf[:3,:3]+xf[3,:3]
            if candidate and original_collision.GetCollisionEnabledAttr().Get() is False:
                exempt.append(source_path)
            elif not candidate and len(points) and np.linalg.norm(world[:,:2]-hinge[:2],axis=1).max()<.025:
                collision.CreateCollisionEnabledAttr(False);exempt.append(source_path)
        rows.append(dict(source_prim=source_path,destination_prim=str(target.GetPath()),geometry_sha256=mesh_digest(original),
                         source_world_transform=np.asarray(original_world).tolist()))
    root=stage.GetPrimAtPath(path)
    root.SetCustomDataByKey('native_cad_mode','complete_source_cad_v1')
    root.SetCustomDataByKey('native_cad_geometry_mapping',json.dumps(rows))
    root.SetCustomDataByKey('native_cad_hinge_contact_exemptions',json.dumps(exempt))
    # The procedural template's handle-axis sign depends on hinge handedness.
    # Native lever geometry instead carries its measured downward press axis.
    # Express that axis in each connected body without moving any geometry.
    handle_joint=UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(path+'/door_panel/handle_joint'))
    if handle_joint:
        yaw=spec['reference_yaw_rad']
        normal=np.array([math.cos(yaw),math.sin(yaw),0.])
        tangent=np.array([-math.sin(yaw),math.cos(yaw),0.])
        axis=np.asarray(binding['handle_axis_world'],dtype=float)
        door_axis=np.array([axis@normal,axis@tangent,axis[2]])
        transforms=UsdGeom.XformCache()
        door_world=transforms.GetLocalToWorldTransform(root)
        for rel,attr in ((handle_joint.GetBody0Rel(),handle_joint.CreateLocalRot0Attr()),
                         (handle_joint.GetBody1Rel(),handle_joint.CreateLocalRot1Attr())):
            body=stage.GetPrimAtPath(rel.GetTargets()[0])
            door_to_body=door_world*transforms.GetLocalToWorldTransform(body).GetInverse()
            local_axis=door_to_body.TransformDir(Gf.Vec3d(*door_axis)).GetNormalized()
            rotation=Gf.Rotation(Gf.Vec3d(1,0,0),local_axis).GetQuat()
            attr.Set(Gf.Quatf(rotation))
        handle_joint.CreateAxisAttr('X')
    UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(path+'/door_handle')).CreateMassAttr(.2)
    latch=stage.GetPrimAtPath(path+'/latch_link')
    if latch:
        mass=UsdPhysics.MassAPI.Apply(latch);mass.CreateMassAttr(.02);mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.00001,.00001,.00001))
    return rows
