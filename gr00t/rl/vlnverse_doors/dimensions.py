"""Independent source frame and leaf measurements for fitted Doorman assets."""
import math
import numpy as np

POLICY='source_frame_and_leaf_v1'


def activate_descendants(stage,root):
    from pxr import Usd
    changed=[]
    while True:
        inactive=[p for p in Usd.PrimRange(root,Usd.PrimAllPrimsPredicate) if not p.IsActive()]
        if not inactive:break
        for p in inactive:
            changed.append(str(p.GetPath()));p.SetActive(True)
    return changed


def read_source_dimensions(stage,record):
    """Keep frame geometry separate from leaf hardware and decoration."""
    from pxr import Usd,UsdGeom,UsdPhysics
    from .catalog import _points,rectangle
    root=stage.GetPrimAtPath(record['source_prim'])
    if not root:raise ValueError('missing_source_door_for_dimensions')
    changed=activate_descendants(stage,root)
    try:
        groups=[p for p in Usd.PrimRange(root) if p.GetName() in ('group_0000','group_0001')]
        frame=[p for p in groups if p.GetName()=='group_0000']
        leaf=[p for p in groups if p.GetName()=='group_0001']
        if len(frame)!=1 or len(leaf)!=1:raise ValueError('source_frame_and_leaf_not_separately_identified')
        cache=UsdGeom.XformCache();clouds=[];cloud_paths=[]
        for p in Usd.PrimRange(leaf[0]):
            if p.IsA(UsdGeom.Mesh):
                cloud=_points(p,cache)
                if len(cloud):clouds.append(cloud);cloud_paths.append(str(p.GetPath()))
        if not clouds:raise ValueError('missing_source_leaf_body')
        n=np.asarray(record['normal_xy'],dtype=float);t=np.array([-n[1],n[0]])
        basis=np.array([[*n,0.],[*t,0.],[0.,0.,1.]])
        span=np.ptp(np.concatenate(clouds)[:,2])
        core=[p for p in clouds if np.ptp(p[:,2])>=.25*span]
        if not core:raise ValueError('source_leaf_body_not_separable_from_hardware')
        core_depth=np.concatenate(core)[:,:2]@n
        group_width=np.ptp(np.concatenate(clouds)[:,:2]@t)
        selected=[]
        for cloud in clouds:
            depth=cloud[:,:2]@n
            within=depth.min()>=core_depth.min()-.005 and depth.max()<=core_depth.max()+.005
            substantial=np.ptp(cloud[:,2])>=.25*span or np.ptp(cloud[:,:2]@t)>=.25*group_width
            if within and substantial:selected.append(cloud)
        body=np.concatenate(selected);frame_points=_points(frame[0],cache)
        if not len(frame_points):raise ValueError('missing_source_frame_geometry')
        body_local=body@basis.T;frame_local=frame_points@basis.T
        low=body_local.min(0);high=body_local.max(0)
        frame_low=frame_local.min(0);frame_high=frame_local.max(0)
        thickness,width,height=high-low
        if not (0.<thickness<.15 and width>.2 and height>.5):raise ValueError('unverified_source_leaf_dimensions')
        if frame_low[1]>low[1] or frame_high[1]<high[1] or frame_high[2]<high[2]:
            raise ValueError('source_frame_does_not_enclose_leaf_dimensions')
        colliders=0
        for p in Usd.PrimRange(frame[0]):
            if not p.IsA(UsdGeom.Mesh):continue
            owner=p
            while owner and not owner.HasAPI(UsdPhysics.CollisionAPI):owner=owner.GetParent()
            colliders+=int(bool(owner and UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get()))
        center_local=(low+high)/2;center=center_local@basis
        # Generator subtracts 2mm at each leaf edge. Compensate exactly rather
        # than shrinking the measured source panel or including its hardware.
        nominal_w=float(width+.004);nominal_h=float(height+.004)
        center[2]=low[2]-.002
        hinge=np.asarray(record['hinge_position'])
        local_hinge=basis@(hinge-center)
        half_side=(frame_high[1]-frame_low[1]-nominal_w)/2
        head=frame_high[2]-center[2]-nominal_h
        if half_side<=0 or head<=0:raise ValueError('source_frame_has_no_room_for_leaf_with_design_gaps')
        free_sign=1. if record['hinge_side']=='left' else -1.
        return dict(dimension_policy=POLICY,source_frame_prim=str(frame[0].GetPath()),
            source_frame_dimensions_m=(frame_high-frame_low).tolist(),
            source_frame_bounds_door_axes_m=[frame_low.tolist(),frame_high.tolist()],
            source_leaf_dimensions_m=[float(thickness),float(width),float(height)],
            source_leaf_bounds_door_axes_m=[low.tolist(),high.tolist()],
            source_leaf_body_rule='substantial_meshes_in_the_main_leaf_depth_slab',
            source_leaf_collision_approximation='convexHull_per_body_mesh',
            source_leaf_prim=str(leaf[0].GetPath()),
            source_leaf_body_prims=[path for path,cloud in zip(cloud_paths,clouds) if any(cloud is item for item in selected)],
            source_frame_original_collision_mesh_count=colliders,door_width_m=nominal_w,door_height_m=nominal_h,
            leaf_width_m=float(width),leaf_height_m=float(height),panel_thickness_m=float(thickness),
            frame_side_width_m=float(half_side),frame_top_height_m=float(head),
            fitted_hinge_local_m=local_hinge.tolist(),center=center.tolist(),
            panel_corners_xy=rectangle(center[:2],n,t,float(thickness)/2,float(width)/2).tolist())
    finally:
        for path in reversed(changed):stage.GetPrimAtPath(path).SetActive(False)


def enrich_records(records):
    from pxr import Usd
    stages={}
    for r in records:
        if r.get('native_candidate_result') and r.get('dimension_policy')=='native_candidate_frame_and_leaf_v2':continue
        if r.get('dimension_policy')==POLICY:continue
        source=r['source_usd']
        if source not in stages:
            stages[source]=Usd.Stage.Open(source);stages[source].SetEditTarget(stages[source].GetSessionLayer())
        r.update(read_source_dimensions(stages[source],r))
    return records


def install_source_frame(stage,static_root,spec,*,leaf=False):
    """Reuse source frame meshes, their dimensions and collision approximations."""
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    source=Usd.Stage.Open(spec['source_usd']);source.SetEditTarget(source.GetSessionLayer())
    from pxr import Sdf
    # Referenced frame descendants may not compose until inactive parents open.
    group_path=spec['source_leaf_prim'] if leaf else spec['source_frame_prim']
    for prefix in Sdf.Path(group_path).GetPrefixes():
        parent_prim=source.GetPrimAtPath(prefix)
        if parent_prim:parent_prim.SetActive(True)
    original=source.GetPrimAtPath(group_path);activate_descendants(source,original)
    cache=UsdGeom.XformCache();yaw=spec['yaw_rad']
    pose=Gf.Matrix4d(1.);pose.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),math.degrees(yaw)));pose.SetTranslateOnly(Gf.Vec3d(*spec['center']))
    inverse=pose.GetInverse();parent=static_root+('/source_leaf' if leaf else '/source_frame');UsdGeom.Xform.Define(stage,parent)
    count=0
    for prim in Usd.PrimRange(original):
        if not prim.IsA(UsdGeom.Mesh):continue
        if leaf and str(prim.GetPath()) not in spec['source_leaf_body_prims']:continue
        target=parent+f'/mesh_{count:04d}';count+=1
        new=UsdGeom.Mesh.Define(stage,target).GetPrim()
        # Copy mesh geometry without dangling source-scene material references.
        geometry_names={'points','faceVertexCounts','faceVertexIndices','normals','extent',
            'subdivisionScheme','orientation','doubleSided','holeIndices','cornerIndices',
            'cornerSharpnesses','creaseIndices','creaseLengths','creaseSharpnesses',
            'interpolateBoundary','faceVaryingLinearInterpolation','triangleSubdivisionRule'}
        for attribute in prim.GetAttributes():
            name=attribute.GetName()
            if name not in geometry_names and not name.startswith('primvars:'):continue
            value=attribute.Get()
            if value is None:continue
            copied=new.GetAttribute(name) or new.CreateAttribute(name,attribute.GetTypeName())
            copied.Set(value)
            for key in ('interpolation','elementSize'):
                if attribute.HasAuthoredMetadata(key):copied.SetMetadata(key,attribute.GetMetadata(key))
        transform=UsdGeom.Xformable(new);transform.ClearXformOpOrder();transform.AddTransformOp().Set(cache.GetLocalToWorldTransform(prim)*inverse);transform.SetResetXformStack(False)
        owner=prim
        while owner and not owner.HasAPI(UsdPhysics.CollisionAPI):owner=owner.GetParent()
        # Original room exports often disable the entire frame's collision.
        # The replacement uses that measured frame geometry as static collision.
        UsdPhysics.CollisionAPI.Apply(new).CreateCollisionEnabledAttr(True)
        if owner:
            approximation=UsdPhysics.MeshCollisionAPI(owner).GetApproximationAttr().Get() if owner.HasAPI(UsdPhysics.MeshCollisionAPI) else 'none'
        else:
            approximation='none'
        UsdPhysics.MeshCollisionAPI.Apply(new).CreateApproximationAttr('convexHull' if leaf else (approximation or 'none'))
        UsdGeom.Imageable(new).CreateVisibilityAttr('inherited')
        from pxr import UsdShade
        if new.HasAPI(UsdShade.MaterialBindingAPI):UsdShade.MaterialBindingAPI(new).UnbindAllBindings()
        if new.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(new).CreateRigidBodyEnabledAttr(False)
    if not count:raise ValueError('source_frame_has_no_meshes')
    return parent
