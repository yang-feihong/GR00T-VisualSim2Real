"""Bounded search and signed collision queries retain the geometric contract."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch


def test_seven_lateral_candidates_only_span_the_small_feasible_interval():
    from gr00t.rl.auto_open.joint_grasp_endpoint import lateral_endpoint_offsets
    tri=torch.tensor([[[.05,-.04,0.],[.10,.04,0.],[.10,-.04,0.]]],dtype=torch.float64)
    model=SimpleNamespace(fixed_triangles=tri,moving_triangles=tri,pivot=torch.zeros(3,dtype=torch.float64))
    q=torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.]],dtype=torch.float64)
    free=torch.tensor([[0.,1.,0.],[0.,1.,0.]],dtype=torch.float64)
    offsets,valid,_=lateral_endpoint_offsets(model,q,free,torch.full((2,),.05,dtype=torch.float64),torch.full((2,),.015,dtype=torch.float64))
    assert offsets.shape==(2,7) and valid.all()
    assert (offsets.amax(-1)-offsets.amin(-1)<=.020).all()
    torch.testing.assert_close(offsets[0],offsets[1])
    assert (offsets+.065-.04>=.020).all()
    assert (.065-.04-offsets>=.010).all()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Signed BVH queries use CUDA')
@pytest.mark.parametrize('cap',[.003,2.0])
def test_fused_handle_queries_match_reference_with_large_world_origins(cap):
    from scipy.spatial import ConvexHull
    from gr00t.rl.auto_open.joint_grasp import MeshDistance,rotate,_quat_conjugate,_axis_angle_quat
    from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
    verts=np.array([[x,y,z] for x in (-.05,.05) for y in (-.05,.05) for z in (-.05,.05)])
    hull=ConvexHull(verts);triangles=verts[hull.simplices].copy()
    flip=(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])*hull.equations[:,:3]).sum(-1)<0
    triangles[flip]=triangles[flip][:,[0,2,1]]
    dtype=torch.float64;device='cuda'
    pivot=torch.tensor([.13,0.,0.],device=device,dtype=dtype)
    model=SimpleNamespace(fixed=MeshDistance(triangles,device),moving=MeshDistance(triangles,device),pivot=pivot,
        moving_pose=lambda a:_axis_angle_quat(a.new_tensor([0.,1.,0.]).expand(len(a),3),a))
    cloud=np.array([[0.,0.,0.],[.018,.013,.011],[-.034,.021,.027],[.19,0.,0.],[.24,.02,.01]])
    lever=LeverSurfaces([cloud,cloud],0,torch.zeros(2,3),torch.tensor([[0.,1.,0.]]*2),torch.ones(2),torch.ones(2),device)
    pose=torch.tensor([[[10000.,-20000.,.5,1.,0.,0.,0.]],[[10050.,-20050.,.5,1.,0.,0.,0.]]],device=device,dtype=dtype)
    lever.update(dict(door_body_state_w=pose));rows=torch.tensor([0,1,0,1],device=device)
    angles=torch.tensor([0.,.2,-.1,.4],device=device,dtype=dtype)
    q=_axis_angle_quat(angles.new_tensor([0.,0.,1.]).expand(4,3),angles)
    p=lever.pose[rows,:3]+torch.tensor([[.001,.002,.003],[.01,-.02,.01],[.3,.2,.1],[-.02,.01,.02]],device=device,dtype=dtype)
    actual=lever.gaps(rows,model,p,q,angles,return_points=True,maximum_distance=cap)
    world=lever.pose[rows,None,:3]+rotate(lever.pose[rows,None,3:7],lever.points[rows])
    local=rotate(_quat_conjugate(q)[:,None],world-p[:,None])
    fixed,_=model.fixed.query(local);mq=model.moving_pose(angles)
    moving,_=model.moving.query(rotate(_quat_conjugate(mq)[:,None],local-model.pivot))
    expected=(fixed.amin(-1).clamp_max(cap),moving.amin(-1).clamp_max(cap))
    torch.testing.assert_close(actual[0],expected[0],atol=2e-6,rtol=0)
    torch.testing.assert_close(actual[1],expected[1],atol=2e-6,rtol=0)
    assert actual[0][0]<-.01  # cap must never turn a deep penetration positive


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Capsule prefilter uses CUDA')
def test_fused_capsule_prefilter_matches_finite_axis_reference():
    from scipy.spatial import ConvexHull
    from gr00t.rl.auto_open.joint_grasp import GripperContactModel,MeshDistance,rotate,_quat_conjugate,_axis_angle_quat
    verts=np.array([[x,y,z] for x in (-.05,.05) for y in (-.05,.05) for z in (-.05,.05)])
    hull=ConvexHull(verts);tri=verts[hull.simplices].copy()
    flip=(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*hull.equations[:,:3]).sum(-1)<0;tri[flip]=tri[flip][:,[0,2,1]]
    device='cuda';dtype=torch.float64
    model=SimpleNamespace(fixed=MeshDistance(tri,device),moving=MeshDistance(tri,device),pivot=torch.tensor([.13,0.,0.],device=device,dtype=dtype),moving_pose=lambda a:_axis_angle_quat(a.new_tensor([0.,1.,0.]).expand(len(a),3),a))
    center=torch.tensor([[.02,.01,.03],[.15,.02,.06],[.08,-.01,.02]],device=device,dtype=dtype)
    axis=center.new_tensor([[0.,1.,0.]]).expand(3,3);half=center.new_full((3,),.03);radius=center.new_full((3,),.01);angle=center.new_tensor([0.,.1,-.3])
    actual=GripperContactModel.distances(model,center,axis,half,radius,angle)
    def reference(mesh,c,v):
        fractions=c.new_tensor([-1.,-.75,-.5,-.25,0.,.25,.5,.75,1.])
        d,_=mesh.query(c[:,None]+v[:,None]*(half[:,None]*fractions)[...,None]);index=d.argmin(-1);coarse=d.amin(-1)
        lo=((index-1).clamp_min(0).to(dtype)/4-1)*half;hi=((index+1).clamp_max(8).to(dtype)/4-1)*half
        for _ in range(16):
            left=(2*lo+hi)/3;right=(lo+2*hi)/3
            distance,_=mesh.query(c[:,None]+v[:,None]*torch.stack((left,right),-1)[...,None]);choose=distance[:,0]<=distance[:,1]
            hi=torch.where(choose,right,hi);lo=torch.where(choose,lo,left)
        d,_=mesh.query(c+v*((lo+hi)/2)[:,None]);return torch.minimum(coarse,d)-radius
    fixed=reference(model.fixed,center,axis);inverse=_quat_conjugate(model.moving_pose(angle))
    moving=reference(model.moving,rotate(inverse,center-model.pivot),rotate(inverse,axis))
    torch.testing.assert_close(actual[0],fixed,atol=2e-6,rtol=0)
    torch.testing.assert_close(actual[1],moving,atol=2e-6,rtol=0)


def test_geometry_mask_reuses_certified_endpoint_padding(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp as planner
    seen=[]
    def chunk(model,scene,rows,p,q,a,center,axis,half,radius,margin,lever):
        seen.append((rows.clone(),p.clone()))
        return torch.ones_like(a,dtype=torch.bool),dict(scene_clear=torch.ones_like(a,dtype=torch.bool),fixed_gap=torch.zeros_like(a),moving_gap=torch.zeros_like(a))
    monkeypatch.setattr(planner,'_trajectory_geometry_chunk',chunk)
    p=torch.arange(30,dtype=torch.float64).reshape(2,5,3);q=torch.zeros(2,5,4);q[...,0]=1;a=torch.zeros(2,5)
    rows=torch.tensor([7,2]);mask=torch.tensor([[True,True,False,False,False],[True,True,True,True,False]])
    good,_=planner.trajectory_geometry(None,None,rows,p,q,a,torch.zeros(2,3),torch.ones(2,3),torch.ones(2),torch.ones(2),query_mask=mask)
    assert good.all() and len(seen)==1
    own,step=torch.where(mask)
    assert torch.equal(seen[0][0],rows[own])
    assert torch.equal(seen[0][1][:,0],p[own,step])
    assert len(seen[0][0])==6


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Signed BVH queries use CUDA')
def test_exterior_rim_points_are_not_classified_as_deep_penetrations():
    from gr00t.rl.auto_open.joint_grasp import MeshDistance
    # The triangle normal points +Z, while all query points lie strictly
    # outside its finite bounds. Nearest-face halfspaces are not solid volume.
    triangle=np.array([[[0.,0.,0.],[.1,0.,0.],[0.,.1,0.]]])
    mesh=MeshDistance(triangle,'cuda')
    points=torch.tensor([[.06,.11,-.01],[-.02,.02,-.03]],device='cuda',dtype=torch.float64)
    full,_=mesh.query(points,maximum_distance=2.)
    near,_=mesh.query(points,maximum_distance=.004)
    expected=torch.tensor([np.sqrt(.07**2+.01**2),np.sqrt(.02**2+.03**2)],device='cuda',dtype=torch.float64)
    # First nearest point is on the sloping edge x+y=.1.
    expected[0]=np.sqrt(.035**2+.035**2+.01**2)
    torch.testing.assert_close(full,expected,atol=2e-6,rtol=0)
    torch.testing.assert_close(near,full.clamp_max(.004),atol=2e-6,rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Signed BVH queries use CUDA')
def test_fused_rim_query_matches_capped_contact_solver():
    from gr00t.rl.auto_open.joint_grasp import MeshDistance
    from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
    triangle=np.array([[[0.,0.,0.],[.1,0.,0.],[0.,.1,0.]]])
    mesh=MeshDistance(triangle,'cuda')
    q=torch.tensor([[1.,0.,0.,0.]],device='cuda',dtype=torch.float64)
    model=SimpleNamespace(fixed=mesh,moving=mesh,pivot=torch.zeros(3,device='cuda',dtype=torch.float64),moving_pose=lambda a:q.expand(len(a),4))
    lever=LeverSurfaces([np.array([[.06,.11,-.01],[-.02,.02,-.03]])],0,torch.zeros(1,3),torch.tensor([[0.,1.,0.]]),torch.ones(1),torch.ones(1),'cuda')
    lever.update(dict(door_body_state_w=torch.tensor([[[10000.,-20000.,.5,1.,0.,0.,0.]]],device='cuda',dtype=torch.float64)))
    p=lever.pose[:,:3];rows=torch.tensor([0],device='cuda');angle=torch.zeros(1,device='cuda',dtype=torch.float64)
    full=lever.gaps(rows,model,p,q,angle,maximum_distance=2.)
    capped=lever.gaps(rows,model,p,q,angle,maximum_distance=.004)
    assert full[0].item()>0 and full[1].item()>0
    torch.testing.assert_close(capped[0],full[0].clamp_max(.004),atol=2e-6,rtol=0)
    torch.testing.assert_close(capped[1],full[1].clamp_max(.004),atol=2e-6,rtol=0)


def test_aperture_solves_at_final_position_without_moving_it():
    from gr00t.rl.auto_open.joint_grasp import _axis_angle_quat
    from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
    dtype=torch.float64
    lever=LeverSurfaces.__new__(LeverSurfaces)
    lever.pose=torch.tensor([[10000.,-20000.,.5,1.,0.,0.,0.]],dtype=dtype)
    lever.points=torch.tensor([[[-.01,0.,.03]]],dtype=dtype)
    lever.mask=torch.ones(1,1,dtype=torch.bool)
    model=SimpleNamespace(pivot=torch.zeros(3,dtype=dtype),
        moving_pose=lambda a:_axis_angle_quat(a.new_tensor([0.,1.,0.]).expand(len(a),3),a),
        moving=SimpleNamespace(query=lambda points,**kw:(points[...,0],torch.zeros_like(points))))
    q=torch.tensor([[1.,0.,0.,0.]],dtype=dtype);rows=torch.tensor([0])
    start=lever.pose[:,:3].clone();final=start.clone();final[:,0]+=.003
    retained=final.clone()
    angle,valid=lever.close_at_pose(rows,model,final,q,torch.tensor([-1.],dtype=dtype),torch.zeros(1,dtype=dtype))
    assert valid.all()
    torch.testing.assert_close(final,retained,atol=0,rtol=0)
    torch.testing.assert_close(angle,torch.tensor([np.arctan2(-.013,.03)],dtype=dtype),atol=.0005,rtol=0)
    old,_=lever.close_at_pose(rows,model,start,q,torch.tensor([-1.],dtype=dtype),torch.zeros(1,dtype=dtype))
    assert abs(float(angle-old))>.05


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Signed BVH queries use CUDA')
def test_overlapping_solids_do_not_hide_deep_penetration_on_an_internal_face():
    from scipy.spatial import ConvexHull
    from gr00t.rl.auto_open.joint_grasp import MeshDistance
    verts=np.array([[x,y,z] for x in (-.05,.05) for y in (-.05,.05) for z in (-.05,.05)])
    hull=ConvexHull(verts);tri=verts[hull.simplices].copy()
    flip=(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*hull.equations[:,:3]).sum(-1)<0
    tri[flip]=tri[flip][:,[0,2,1]]
    mesh=MeshDistance(np.concatenate([tri,tri+np.array([.06,0.,0.])]),'cuda')
    p=torch.tensor([[.01,0.,0.],[.12,0.,0.]],device='cuda',dtype=torch.float64)
    for cap in [.003,2.]:
        distance,_=mesh.query(p,maximum_distance=cap)
        assert distance[0]<-.039  # Internal overlapping skin is not free space.
        torch.testing.assert_close(distance[1],distance.new_tensor(min(cap,.01)),atol=2e-6,rtol=0)
