"""Both side clearances must follow AFC, not a nearest cardinal wall."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.pick.straight_insertion import plane_side_placement
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

@pytest.fixture(autouse=True)
def analytical_query(monkeypatch):
    from gr00t.rl.pick import straight_insertion as line
    monkeypatch.setattr(line, 'prism_clearance', lambda g,c,a,d,n,lo,hi:g.rays(c,c+.6*d)[2])

@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('yaw',[0.,45.,90.])
def test_plane_sides_ignore_closer_off_plane_wall(monkeypatch,device,yaw):
    from gr00t.rl.pick import reference_placement
    from math import sin,cos,pi
    dtype=torch.float64
    p=torch.cartesian_prod(*[torch.tensor([-.02,.02],device=device,dtype=dtype)]*3)[None]
    p=p.repeat(1,67,1)  # dense inputs must not multiply prism count
    mask=torch.ones(p.shape[:2],device=device,dtype=torch.bool)
    monkeypatch.setattr(reference_placement,'_open_fingertips',lambda:p.new_tensor([[.1,0,-.04],[.1,0,.04]]))
    a=yaw*pi/180
    # Rz(yaw) Ry(90): the actual insertion remains world -Z.
    q=p.new_tensor([[cos(a/2)/2**.5,-sin(a/2)/2**.5,cos(a/2)/2**.5,sin(a/2)/2**.5]])
    e=_quat_rotate(q,p.new_tensor([0,0,1]))
    n=torch.linalg.cross(p.new_tensor([[0,0,-1]]),e)
    # Target follows wrist yaw, preserving a known 20 mm transverse halfwidth.
    qobj=p.new_tensor([[cos(a/2),0,0,sin(a/2)]])
    world=_quat_rotate(qobj[:,None],p)
    obj=torch.zeros(1,13,device=device,dtype=dtype);obj[:,3]=1
    roots=obj.clone();axis=p.new_tensor([[0,0,-1]])
    start=-_quat_rotate(q,reference_placement._open_fingertips().mean(0))
    calls=[]
    def rays(origins,ends):
        # An off-plane wall n dot x = .025 is closer to the object than the
        # left e wall, but rays in AFC must remain parallel to it.
        torch.testing.assert_close(((origins*n[:,None,None]).sum(-1)),torch.zeros_like(origins[...,0]),atol=1e-10,rtol=0)
        delta=ends-origins
        torch.testing.assert_close((delta*n[:,None,None]).sum(-1),torch.zeros_like(delta[...,0]),atol=1e-10,rtol=0)
        calls.append(origins.shape)
        coord=(origins*e[:,None,None]).sum(-1)
        dist=torch.stack((coord[:,0]+.03,.20-coord[:,1]),dim=1)
        normals=e[:,None,None].expand_as(origins)
        return origins,normals,dist
    result,d=plane_side_placement(dict(root_states=roots,object_state=obj),world_points=world,points=p,mask=mask,q=q,start=start,axis=axis,obstacle_geometry=SimpleNamespace(rays=rays))
    torch.testing.assert_close(d['start_plane_side_gaps_m'],p.new_tensor([[.01,.18]]),atol=1e-8,rtol=0)
    torch.testing.assert_close(result-start,e*.015,atol=1e-8,rtol=0)
    assert calls==[torch.Size([1,2,1,3])]

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_both_tight_sides_are_retained_and_conflict_is_exposed(monkeypatch,device):
    from gr00t.rl.pick import reference_placement
    p=torch.tensor([[[-.02,0,0],[.02,0,0]]],device=device,dtype=torch.float64)
    mask=torch.ones((1,2),device=device,dtype=torch.bool)
    monkeypatch.setattr(reference_placement,'_open_fingertips',lambda:p.new_tensor([[.1,0,-.04],[.1,0,.04]]))
    q=p.new_tensor([[2**-.5,0,2**-.5,0]]);obj=p.new_zeros(1,13);obj[:,3]=1
    start=-_quat_rotate(q,reference_placement._open_fingertips().mean(0))
    def rays(a,b):
        # left 10 mm, right 20 mm of object-to-wall space; both fingers
        # overhang their respective desired midpoint, so neither may vanish.
        dist=torch.stack((a[:,0,:,0]+.03,.04-a[:,1,:,0]),1)
        n=torch.zeros_like(a);n[...,0]=1
        return a,n,dist
    result,d=plane_side_placement(dict(root_states=obj,object_state=obj),world_points=p,points=p,mask=mask,q=q,start=start,axis=p.new_tensor([[0,0,-1]]),obstacle_geometry=SimpleNamespace(rays=rays))
    torch.testing.assert_close(d['start_plane_shift_interval_m'],p.new_tensor([[.015,-.01]]),atol=1e-8,rtol=0)
    assert d['start_plane_side_conflict'].all()
    torch.testing.assert_close(result-start,p.new_tensor([[.0025,0,0]]),atol=1e-8,rtol=0)
