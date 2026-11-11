"""Attach native CAD to a Doorman-style hinge/handle without replacing meshes.

Body bindings and the fixed opening sign are explicit asset properties. There is
deliberately no push/pull argument. A geometry-preserving articulation is only
one adapter gate; latch coupling and robot workflow validation remain separate.
"""
import numpy as np

from .source_geometry import copy_mesh_geometry, mesh_digest


def configure_native_dynamic_collision(prim,backend='convexDecomposition'):
    """Keep a convex approximation on the CAD surface, including thin leaves.

    Default voxel hulls need not shrink to the source surface and can bridge
    the millimetre gaps of a door frame. This changes cooking accuracy only;
    source points, faces, transforms and collision enablement are untouched.
    """
    from pxr import Sdf
    if backend=='sdf':
        prim.GetAttribute('physics:approximation').Set('sdf')
        prim.AddAppliedSchema('PhysxSDFMeshCollisionAPI')
        prim.CreateAttribute('physxSDFMeshCollision:sdfResolution',Sdf.ValueTypeNames.Int).Set(256)
        prim.CreateAttribute('physxSDFMeshCollision:sdfTriangleCountReductionFactor',Sdf.ValueTypeNames.Float).Set(1.)
        return
    if backend!='convexDecomposition':raise ValueError('unsupported_native_collision_backend:'+backend)
    prim.AddAppliedSchema('PhysxConvexDecompositionCollisionAPI')
    for name,kind,value in (
        ('shrinkWrap',Sdf.ValueTypeNames.Bool,True),
        ('errorPercentage',Sdf.ValueTypeNames.Float,.1),
        ('voxelResolution',Sdf.ValueTypeNames.Int,1000000),
    ):
        prim.CreateAttribute('physxConvexDecompositionCollision:'+name,kind).Set(value)


def _axis_rotation(axis, schema_axis):
    from pxr import Gf
    rotation=Gf.Rotation(Gf.Vec3d(*schema_axis),Gf.Vec3d(*axis)).GetQuat()
    return Gf.Quatf(float(rotation.GetReal()),Gf.Vec3f(*rotation.GetImaginary()))


def configure_native_fixed_base(stage,path):
    """Root the articulation at the world joint; never alter CAD or joint frames."""
    from pxr import UsdPhysics
    body=stage.GetPrimAtPath(path+'/root')
    fixed=UsdPhysics.FixedJoint(stage.GetPrimAtPath(path+'/root/world_fixed_joint'))
    if (not body or not fixed or fixed.GetBody0Rel().GetTargets() or
            list(map(str,fixed.GetBody1Rel().GetTargets()))!=[str(body.GetPath())]):
        raise ValueError('native_fixed_base_requires_world_to_root_fixed_joint')
    body.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
    return dict(articulation_root=str(fixed.GetPath()),fixed_base=True)


def build_native_articulation(stage,record,binding,path='/World/NativeDoor'):
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    if binding['asset_id']!=record['asset_id']:
        raise ValueError('native_binding_asset_id_mismatch')
    if record['structure']['scope_status']!='single_leaf':
        raise ValueError('native_body_binding_requires_resolved_single_leaf')
    if binding['opening_world_z_sign'] not in (-1,1):
        raise ValueError('opening_direction_must_be_an_intrinsic_asset_property')
    if not binding.get('opening_direction_evidence'):
        raise ValueError('opening_direction_requires_evidence')
    hinge=np.asarray(record['hinge_markers'][0]['world_position_m'],dtype=float)
    pivot=np.asarray(binding['handle_pivot_world_m'],dtype=float)
    axis=np.asarray(binding['handle_axis_world'],dtype=float)
    if abs(np.linalg.norm(axis)-1)>1e-6:raise ValueError('handle_axis_must_be_unit_length')
    handle_sources=set(binding['handle_mesh_source_prims'])
    source_paths={r['source_prim'] for r in record['meshes']}
    if not handle_sources or not handle_sources.issubset(source_paths):
        raise ValueError('handle_binding_must_identify_existing_source_meshes')
    source=Usd.Stage.Open(record['geometry_usd'])
    source_cache=UsdGeom.XformCache()
    width_axis=np.cross([0.,0.,1.],axis)
    if np.linalg.norm(width_axis)<1e-6:
        raise ValueError('source_handle_axis_does_not_define_a_vertical_leaf_width')
    width_axis/=np.linalg.norm(width_axis)
    width_coordinates=[]
    for row in record['meshes']:
        if row['role']!='moving_leaf_including_hardware':continue
        prim=source.GetPrimAtPath(row['destination_prim'])
        points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float).reshape(-1,3)
        xf=np.asarray(source_cache.GetLocalToWorldTransform(prim))
        width_coordinates.extend(((points@xf[:3,:3]+xf[3,:3])@width_axis).tolist())
    if not width_coordinates:raise ValueError('missing_source_leaf_width_geometry')
    low,high=min(width_coordinates),max(width_coordinates)
    hinge_coordinate=float(hinge@width_axis);handle_coordinate=float(pivot@width_axis)
    free_coordinate=max((low,high),key=lambda v:abs(v-hinge_coordinate))
    if abs(handle_coordinate-free_coordinate)>=abs(handle_coordinate-hinge_coordinate):
        raise ValueError('handle_must_remain_at_source_free_edge_opposite_hinge')
    root=UsdGeom.Xform.Define(stage,path)
    root.AddTranslateOp().Set(Gf.Vec3d(*hinge))
    bodies={}
    for name,translation in [('root',[0.,0.,0.]),('door_panel',[0.,0.,0.]),('door_handle',pivot-hinge)]:
        body=UsdGeom.Xform.Define(stage,path+'/'+name)
        body.AddTranslateOp().Set(Gf.Vec3d(*translation))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr({'root':.001,'door_panel':binding.get('panel_mass_kg',85.),'door_handle':.2}[name])
        bodies[name]=body.GetPrim()
    fixed=UsdPhysics.FixedJoint.Define(stage,path+'/root/world_fixed_joint')
    fixed.CreateBody1Rel().SetTargets([bodies['root'].GetPath()])
    fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(*hinge))
    # A fixed-base articulation must be rooted at its world joint. Applying
    # this API to the rigid body makes PhysX select a floating articulation;
    # its nominally anchored body can then rotate at the hinge limit.
    configure_native_fixed_base(stage,path)
    hinge_joint=UsdPhysics.RevoluteJoint.Define(stage,path+'/root/hinge_joint')
    hinge_joint.CreateBody0Rel().SetTargets([bodies['root'].GetPath()])
    hinge_joint.CreateBody1Rel().SetTargets([bodies['door_panel'].GetPath()])
    hinge_joint.CreateAxisAttr('Z')
    rotation=_axis_rotation([0.,0.,float(binding['opening_world_z_sign'])],[0.,0.,1.])
    hinge_joint.CreateLocalRot0Attr().Set(rotation);hinge_joint.CreateLocalRot1Attr().Set(rotation)
    hinge_joint.CreateLowerLimitAttr(0.);hinge_joint.CreateUpperLimitAttr(float(binding['probe_joint_limit_deg']))
    hinge_joint.CreateCollisionEnabledAttr(False)
    handle_joint=UsdPhysics.RevoluteJoint.Define(stage,path+'/door_panel/handle_joint')
    handle_joint.CreateBody0Rel().SetTargets([bodies['door_panel'].GetPath()])
    handle_joint.CreateBody1Rel().SetTargets([bodies['door_handle'].GetPath()])
    handle_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*(pivot-hinge)))
    handle_joint.CreateAxisAttr('X')
    rotation=_axis_rotation(axis,[1.,0.,0.])
    handle_joint.CreateLocalRot0Attr().Set(rotation);handle_joint.CreateLocalRot1Attr().Set(rotation)
    handle_joint.CreateLowerLimitAttr(0.);handle_joint.CreateUpperLimitAttr(45.)
    handle_joint.CreateCollisionEnabledAttr(False)
    # Same spring, damping, and press range as the Doorman lever. Geometry,
    # mounting point, and the asset's own opening sign remain source-based.
    drive=UsdPhysics.DriveAPI.Apply(handle_joint.GetPrim(),'angular')
    drive.CreateStiffnessAttr(50.);drive.CreateDampingAttr(.5)
    drive.CreateTargetPositionAttr(-15.);drive.CreateMaxForceAttr(1.5)
    copied=[];hinge_contact_exemptions=[]
    all_rows=list(record['meshes'])+[dict(r,source_prim=r['path']) for r in record.get('nonmesh_geometry',[])]
    expanded=[]
    for row in all_rows:
        partitions=binding.get('mesh_face_partitions',{}).get(row['source_prim'])
        if partitions:
            for part in partitions:expanded.append(dict(row,partition_body=part['body'],source_face_indices=part['face_indices'],partition_side=part['side']))
        else:expanded.append(row)
    for index,row in enumerate(expanded):
        original=source.GetPrimAtPath(row['destination_prim'])
        source_path=row['source_prim']
        role=row['role']
        if 'partition_body' in row:body_name=row['partition_body']
        elif source_path in handle_sources:body_name='door_handle'
        elif role=='moving_leaf_including_hardware':body_name='door_panel'
        elif role=='stationary_frame':body_name='source_frame'
        else:
            body_name=binding.get('auxiliary_body_assignments',{}).get(source_path)
            if body_name not in ('source_frame','door_panel','door_handle'):
                raise ValueError('source_auxiliary_requires_body_binding:'+source_path)
        parent=path+'/'+body_name
        UsdGeom.Xform.Define(stage,parent)
        target=stage.DefinePrim(parent+'/source_%04d'%index,original.GetTypeName())
        partition_info={}
        if 'source_face_indices' in row:
            from .mesh_partition import copy_mesh_face_partition,audit_face_partition
            partition_info=copy_mesh_face_partition(original,target,row['source_face_indices'])
            audit_face_partition(original,target,row['source_face_indices'])
            partition_info.update(source_geometry_usd=record['geometry_usd'],checkpoint_prim=row['destination_prim'],partition_side=row['partition_side'])
        else:copy_mesh_geometry(original,target)
        parent_matrix=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(parent))
        world=source_cache.GetLocalToWorldTransform(original)
        UsdGeom.Xformable(target).AddTransformOp().Set(world*parent_matrix.GetInverse())
        UsdGeom.Imageable(target).CreateVisibilityAttr('inherited')
        target.SetCustomDataByKey('source_prim',source_path)
        if not partition_info and mesh_digest(original)!=mesh_digest(target):raise ValueError('native_geometry_changed:'+source_path)
        collision=UsdPhysics.CollisionAPI.Apply(target)
        collision.CreateCollisionEnabledAttr(True)
        if original.IsA(UsdGeom.Mesh):
            UsdPhysics.MeshCollisionAPI.Apply(target).CreateApproximationAttr('none' if body_name=='source_frame' else 'convexDecomposition')
            if body_name!='source_frame':configure_native_dynamic_collision(target,binding.get('dynamic_collision_backend','convexDecomposition'))
            points=np.asarray(UsdGeom.Mesh(original).GetPointsAttr().Get(),dtype=float).reshape(-1,3)
            original_world=np.asarray(world)
            points=points@original_world[:3,:3]+original_world[3,:3]
            # The pin/barrel mating interface is represented by the revolute
            # joint. Preserve its CAD but exclude only these pin-centred meshes
            # from duplicate contact constraints, with explicit audit entries.
            if len(points) and np.linalg.norm(points[:,:2]-hinge[:2],axis=1).max()<.025:
                collision.CreateCollisionEnabledAttr(False)
                hinge_contact_exemptions.append(source_path)
        copied.append(dict(source_prim=source_path,destination_prim=str(target.GetPath()),body=body_name,
                           geometry_sha256=mesh_digest(target),source_world_transform=np.asarray(world).tolist(),**partition_info))
    audit=audit_native_initial_geometry(stage,copied)
    return dict(asset_id=record['asset_id'],native_root=path,hinge_joint=str(hinge_joint.GetPath()),
        articulation_root=str(fixed.GetPath()),fixed_base=True,
        handle_joint=str(handle_joint.GetPath()),copied_geometry=copied,initial_geometry_audit=audit,
        hinge_contact_exemptions=hinge_contact_exemptions,
        dynamic_collision_policy=('sdf_resolution256_original_triangles_static_frame_triangles' if binding.get('dynamic_collision_backend')=='sdf' else 'surface_conforming_convexDecomposition_shrinkWrap_error0.1_voxels1000000_static_frame_triangles'),
        source_opening_direction_authored=False,opening_direction_evidence=binding['opening_direction_evidence'],
        latch_coupling_status='not_yet_connected',robot_workflow_status='not_yet_validated',
        handle_lateral_placement='original_source_free_edge_opposite_hinge')


def audit_native_initial_geometry(stage,rows):
    from pxr import Usd,UsdGeom
    from .mesh_partition import audit_face_partition
    maximum=0.;cache=UsdGeom.XformCache();source_stages={};partition_coverage={}
    for row in rows:
        prim=stage.GetPrimAtPath(row['destination_prim'])
        if mesh_digest(prim)!=row['geometry_sha256']:
            raise ValueError('native_geometry_hash_mismatch:'+row['source_prim'])
        if 'source_face_indices' in row:
            source_path=row['source_geometry_usd']
            if source_path not in source_stages:source_stages[source_path]=Usd.Stage.Open(source_path)
            original=source_stages[source_path].GetPrimAtPath(row['checkpoint_prim'])
            audit_face_partition(original,prim,row['source_face_indices'])
            key=(source_path,row['checkpoint_prim']);partition_coverage.setdefault(key,[]).extend(row['source_face_indices'])
        actual=np.asarray(cache.GetLocalToWorldTransform(prim));expected=np.asarray(row['source_world_transform'])
        if prim.IsA(UsdGeom.Mesh):
            points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float).reshape(-1,3)
            error=np.max(np.abs((points@actual[:3,:3]+actual[3,:3])-(points@expected[:3,:3]+expected[3,:3]))) if len(points) else 0.
        else:error=np.max(np.abs(actual-expected))
        maximum=max(maximum,float(error))
    for (source_path,prim_path),selected in partition_coverage.items():
        total=len(UsdGeom.Mesh(source_stages[source_path].GetPrimAtPath(prim_path)).GetFaceVertexCountsAttr().Get())
        if sorted(selected)!=list(range(total)):raise ValueError('source_faces_missing_or_duplicated_by_partition')
    if maximum>1e-7:raise ValueError('native_world_geometry_changed')
    return dict(status='passed',geometry_count=len(rows),max_world_vertex_error_m=maximum,partitioned_source_meshes_verified=len(partition_coverage))
