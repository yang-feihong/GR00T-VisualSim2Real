"""Compare native pregrasp self OBB rejections with source collider convex hulls.

This is an offline diagnostic, not a replacement for PhysX cooking or a claim
that a finite candidate search is complete. Convex hull separation certifies
source mesh separation; hull intersection alone can overestimate nonconvex CAD.
"""
import argparse
import json
from pathlib import Path


def segment_distance(first,second):
    """Minimum distance, including degenerate and parallel finite segments."""
    import numpy as np
    p,q=np.asarray(first);r,s=np.asarray(second)
    def point_segment(point,start,end):
        direction=end-start
        t=np.clip(np.dot(point-start,direction)/max(np.dot(direction,direction),1e-30),0,1)
        return np.linalg.norm(point-start-t*direction)
    distance=min(point_segment(p,r,s),point_segment(q,r,s),point_segment(r,p,q),point_segment(s,p,q))
    u=q-p;v=s-r;w=p-r
    a,b,c,d,e=np.dot(u,u),np.dot(u,v),np.dot(v,v),np.dot(u,w),np.dot(v,w)
    denominator=a*c-b*b
    if denominator>1e-14*a*c:
        t=(b*e-c*d)/denominator;z=(a*e-b*d)/denominator
        if 0<=t<=1 and 0<=z<=1:distance=min(distance,np.linalg.norm(w+t*u-z*v))
    return float(distance)


def hull_overlap(first,second):
    import numpy as np
    from scipy.optimize import linprog
    equations=np.concatenate([first,second])
    equations=np.unique(np.round(equations,9),axis=0)
    # Largest ball contained in the intersection: a positive radius proves
    # overlap of the two convex envelopes. A negative radius proves separation.
    result=linprog([0.,0.,0.,-1.],A_ub=np.column_stack([equations[:,:3],np.ones(len(equations))]),
                   b_ub=-equations[:,3],bounds=[(None,None)]*4,method='highs')
    if not result.success:raise RuntimeError(result.message)
    return float(result.x[3])


def main():
    import numpy as np
    import torch
    from scipy.spatial import ConvexHull
    from pxr import Usd,UsdGeom,UsdPhysics
    from gr00t.rl.data_collection.auto_open_standard import B2_JOINT_NAMES,ARM_JOINT_NAMES
    from gr00t.rl.envs.door.reset_sampling import RobotResetGeometry
    from gr00t.rl.vlnverse_doors.native_approach import arm_body_clear
    from gr00t.rl.vlnverse_doors.catalog import mesh_triangles
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--candidate',type=int,default=0)
    args=parser.parse_args()
    candidate=json.loads(args.probe.read_text())['seeds'][0]['candidates'][args.candidate]
    phase=np.array(candidate['native_phase_labels'])
    indices=np.flatnonzero(phase<=1)
    positions=torch.tensor(candidate['native_joint_targets_b2_arm_gripper'])[indices]
    positions[:,-1]=-np.pi/3
    geometry=RobotResetGeometry([*B2_JOINT_NAMES,*ARM_JOINT_NAMES,'jointGripper'],'cpu')
    clear,hits,pairs=arm_body_clear(geometry,positions,return_contacts=True)
    transforms=geometry.body_transforms(positions).numpy()
    stage=Usd.Stage.Open(str(ROBOT_USD));cache=UsdGeom.XformCache();meshes={}
    for prim in Usd.PrimRange(stage.GetDefaultPrim(),Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
        body=prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
        if not body or body.GetName() not in ('link03','link04','link06'):continue
        inverse=np.asarray(cache.GetLocalToWorldTransform(body).GetInverse())
        capsule_data=None
        if prim.IsA(UsdGeom.Mesh):
            world=mesh_triangles(prim,cache).reshape(-1,3)
            local=np.unique(world@inverse[:3,:3]+inverse[3,:3],axis=0)
            equations=ConvexHull(local).equations
            method='source mesh convex hull'
        elif prim.IsA(UsdGeom.Capsule):
            capsule=UsdGeom.Capsule(prim)
            matrix=np.asarray(cache.GetLocalToWorldTransform(prim))@inverse
            scale=np.linalg.norm(matrix[:3,:3],axis=1)
            if not np.allclose(scale,scale[0],atol=1e-7):raise ValueError('Nonuniform capsule scale')
            axis='XYZ'.index(capsule.GetAxisAttr().Get())
            center=matrix[3,:3];direction=matrix[axis,:3]/scale[0]
            height=float(capsule.GetHeightAttr().Get())*scale[0]
            radius=float(capsule.GetRadiusAttr().Get())*scale[0]
            capsule_data=dict(endpoints=np.stack([center-direction*height/2,center+direction*height/2]),radius=radius)
            n=512;z=1-2*(np.arange(n)+.5)/n;angle=np.arange(n)*np.pi*(3-np.sqrt(5))
            normals=np.column_stack([np.sqrt(1-z*z)*np.cos(angle),np.sqrt(1-z*z)*np.sin(angle),z])
            normals=np.concatenate([normals,np.eye(3),-np.eye(3)])
            support=normals@center+np.abs(normals@direction)*height/2+radius
            equations=np.column_stack([normals,-support])
            method='analytic capsule support halfspaces, 518 normals, outer bound'
        else:
            children=[mesh_triangles(child,cache).reshape(-1,3) for child in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()) if child.IsA(UsdGeom.Mesh)]
            if not children:raise ValueError('Unsupported source collider: '+str(prim.GetPath()))
            world=np.concatenate(children)
            local=np.unique(world@inverse[:3,:3]+inverse[3,:3],axis=0)
            equations=ConvexHull(local).equations
            method='source compound collider mesh convex hull'
        approximation=UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        meshes[str(prim.GetPath())]=dict(body=body.GetName(),equations=equations,approximation=str(approximation),method=method,capsule=capsule_data)
    body_ids=geometry.body_indices.tolist();results=[]
    # Collider enumeration follows the same enabled source prim traversal as
    # RobotResetGeometry. Match per-body collider ordinals rather than guessing.
    ordinals={};parts={}
    for i,body_id in enumerate(body_ids):
        name=geometry.names[body_id];ordinal=ordinals.get(name,0);ordinals[name]=ordinal+1
        options=[(path,value) for path,value in meshes.items() if value['body']==name]
        if options:parts[i]=options[ordinal]
    for pair_index,(a,b) in enumerate(pairs.T.tolist()):
        if a not in parts or b not in parts:continue
        pair_names=[geometry.names[body_ids[i]] for i in (a,b)]
        if 'link06' not in pair_names:continue
        selected=torch.where(hits[:,pair_index])[0].tolist()
        if not selected:continue
        radius=[];capsule_gaps=[]
        for row in selected:
            clouds=[]
            for part in (a,b):
                body=body_ids[part];matrix=transforms[row,body]
                eq=parts[part][1]['equations'];normals=eq[:,:3]@matrix[:3,:3].T
                clouds.append(np.column_stack([normals,eq[:,3]-normals@matrix[:3,3]]))
            radius.append(hull_overlap(*clouds))
            if all(parts[part][1]['capsule'] is not None for part in (a,b)):
                endpoints=[];radii=[]
                for part in (a,b):
                    capsule=parts[part][1]['capsule'];matrix=transforms[row,body_ids[part]]
                    endpoints.append(capsule['endpoints']@matrix[:3,:3].T+matrix[:3,3]);radii.append(capsule['radius'])
                capsule_gaps.append(float(segment_distance(*endpoints)-sum(radii)))
        results.append(dict(bodies=pair_names,source_colliders=[parts[a][0],parts[b][0]],
            approximations=[parts[a][1]['approximation'],parts[b][1]['approximation']],
            shape_methods=[parts[a][1]['method'],parts[b][1]['method']],
            obb_rejected_sample_indices=indices[selected].tolist(),intersection_ball_radius_m=radius,
            exact_capsule_surface_gap_m=capsule_gaps,
            exact_capsule_separated_samples=sum(g>1e-7 for g in capsule_gaps),
            exact_capsule_penetrating_samples=sum(g < -1e-7 for g in capsule_gaps),
            convex_hulls_separated_samples=sum(r < -1e-7 for r in radius),
            convex_hulls_overlapping_samples=sum(r > 1e-7 for r in radius)))
    output=dict(source_probe=str(args.probe),candidate=args.candidate,checked_phases=[0,1],
        method='source collider outer convex halfspace intersection; no margin; LP maximum inscribed ball',
        caveat='Negative radius proves outer envelopes separate. Positive radius is not exact PhysX cooked contact evidence.',pairs=results)
    args.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
