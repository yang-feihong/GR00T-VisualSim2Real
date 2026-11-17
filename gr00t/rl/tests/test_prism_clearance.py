"""Finite-width volume queries must catch obstacles between sampled planes."""
import pytest
import torch
from scipy.spatial import ConvexHull
from gr00t.rl.scene.scene_geometry import SceneGeometry
from gr00t.rl.scene.prism_clearance import prism_clearance
from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry, BatchedCompositeGeometry
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def box(device,lo,hi):
    p=torch.cartesian_prod(*[torch.tensor([a,b],dtype=torch.float64) for a,b in zip(lo,hi)])
    # Outward winding is required for the closed-solid containment query.
    hull=ConvexHull(p.numpy());f=hull.simplices.copy()
    for i,t in enumerate(f):
        v=p[t]
        if torch.dot(torch.linalg.cross(v[1]-v[0],v[2]-v[0]),torch.tensor(hull.equations[i,:3]))<0:
            f[i]=t[[0,2,1]]
    return SceneGeometry(p,torch.tensor(f.astype('int32')),device=device)


def query(geom,device,count=1,translation=None,q=None):
    c=torch.tensor([[[.02,0,0]]],dtype=torch.float64,device=device).expand(count,1,3).clone()
    a=torch.tensor([[[0.,0,1.]]],dtype=torch.float64,device=device).expand_as(c)
    e=torch.tensor([[[1.,0,0.]]],dtype=torch.float64,device=device).expand_as(c)
    n=torch.tensor([[[0.,1.,0.]]],dtype=torch.float64,device=device).expand_as(c)
    if q is not None:
        c=_quat_rotate(q[:,None],c)+translation[:,None]
        a,e,n=[_quat_rotate(q[:,None],x) for x in (a,e,n)]
    lo=c.new_tensor([[[-.02,-.04,-.05]]]).expand_as(c)
    hi=c.new_tensor([[[.02,.6,.05]]]).expand_as(c)
    return prism_clearance(geom,c,a,e,n,lo,hi)

@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('near,expected',[(True,.04),(False,float('inf'))])
def test_interior_thin_obstacle_and_outside_width(device,near,expected):
    # The small post misses the center plane and both width boundary planes.
    y=.015 if near else .060
    geom=box(device,[.06,y,-.005],[.062,y+.002,.005])
    result=query(geom,device)
    torch.testing.assert_close(result,result.new_full((1,1),expected),atol=2e-6,rtol=0)

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_initial_prism_obstruction_has_zero_clearance(device):
    geom=box(device,[.005,.015,-.005],[.010,.017,.005])
    assert query(geom,device).eq(0).all()

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_containing_solid_is_not_reported_as_empty(device):
    geom=box(device,[-2.,-2.,-2.],[2.,2.,2.])
    assert query(geom,device).eq(0).all()

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_support_plane_tangency_does_not_fill_prism(device):
    geom=box(device,[-1.,-1.,-.03],[1.,1.,-.02])
    assert torch.isinf(query(geom,device)).all()

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_rigid_frames_presence_and_composite(device):
    geom=box(device,[.06,.015,-.005],[.062,.017,.005])
    translation=torch.tensor([[10000.,-10000.,7.]]*2,dtype=torch.float64,device=device)
    q=torch.tensor([[2**-.5,0,0,2**-.5]]*2,dtype=torch.float64,device=device)
    batch=BatchedSceneGeometry([geom],torch.zeros(2,dtype=torch.long,device=device),translation,q,
                               present=torch.tensor([True,False],device=device))
    composite=BatchedCompositeGeometry([batch])
    result=query(composite,device,2,translation,q)
    torch.testing.assert_close(result[0],result.new_tensor([.04]),atol=2e-6,rtol=0)
    assert torch.isinf(result[1]).all()

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_placement_counts_obstacle_between_center_and_width_planes(monkeypatch,device):
    from gr00t.rl.pick import reference_placement
    from gr00t.rl.pick.straight_insertion import plane_side_placement
    p=torch.cartesian_prod(*[torch.tensor([-.02,.02],dtype=torch.float64,device=device)]*3)[None]
    tips=p.new_tensor([[.1,0,-.04],[.1,0,.04]])
    monkeypatch.setattr(reference_placement,'_open_fingertips',lambda:tips)
    monkeypatch.setattr(reference_placement,'_open_gripper_points',lambda:p.new_tensor([[.1,-.05,-.04],[.1,.05,.04]]))
    q=p.new_tensor([[2**-.5,0,2**-.5,0]])
    start=-_quat_rotate(q,tips.mean(0))
    obj=p.new_zeros(1,13);obj[:,3]=1
    # Thin feature lies inside the 100 mm width, outside the zero-width AFC
    # plane, and midway along the axial span between the target's vertices.
    geom=box(device,[-.032,.015,-.005],[-.030,.017,.005])
    result,d=plane_side_placement(dict(root_states=obj,object_state=obj),world_points=p,
        points=p,mask=torch.ones(p.shape[:2],device=device,dtype=torch.bool),q=q,start=start,
        axis=p.new_tensor([[0,0,-1]]),obstacle_geometry=geom)
    torch.testing.assert_close(d['start_plane_side_gaps_m'][:,0],p.new_tensor([.01]),atol=2e-6,rtol=0)
    torch.testing.assert_close(result-start,p.new_tensor([[.015,0,0]]),atol=2e-6,rtol=0)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_translated_single_scene_view(device):
    from gr00t.rl.scene.geometry_views import TranslatedGeometry
    geom=box(device,[.06,.015,-.005],[.062,.017,.005])
    offset=torch.tensor([10000.,-10000.,7.],dtype=torch.float64,device=device)
    view=TranslatedGeometry(geom,offset)
    rotation=torch.tensor([[1.,0,0,0]],dtype=torch.float64,device=device)
    result=query(view,device,translation=offset[None],q=rotation)
    torch.testing.assert_close(result,result.new_tensor([[.04]]),atol=2e-6,rtol=0)
