"""Dog and arm use one physical horizontal/vertical clearance certificate."""
from types import SimpleNamespace as NS
import pytest
import torch
from gr00t.rl.robot_control.pose_collision import (
    locomotion_collision_margin, approach_pose_collision_margin, ROUTE_SAMPLING_RESOLUTION_M,
)
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
from gr00t.rl.auto_open import joint_trajectory_acceptance as acceptance


def request(monkeypatch,part,axis,gap,*,middle_joint=0.):
    root=torch.tensor([[0.,0.,.5,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]],dtype=torch.float64)
    half=torch.full((2,3),.1,dtype=torch.float64)
    centers=torch.tensor([[-10.,-10.,0.],[0.,0.,0.]],dtype=torch.float64)
    def boxes(joints):
        c=centers[None].expand(len(joints),-1,-1).clone()
        c[:,1,0]+=.1*joints[:,0]
        return c,torch.eye(3,dtype=joints.dtype)[None,None].expand(len(joints),2,-1,-1)
    model=NS(half=half,nonfoot=torch.ones(2,dtype=torch.bool),body_indices=torch.arange(2),
        joint_motion_radii=torch.zeros(6,dtype=torch.float64),local_boxes=boxes)
    signs=root.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    obstacle=centers[part]+root[0,:3]
    obstacle[axis]+=.1+gap+.01
    obstacle_half=torch.ones(1,1,3,dtype=root.dtype);obstacle_half[...,axis]=.01
    scene=BoxSceneCollision(obstacle[None,None],torch.eye(3,dtype=root.dtype)[None,None],obstacle_half)
    env=NS(arm_joint_ids=torch.arange(6),dof_pos_limits=root.new_tensor([[-3.,3.]]*6),dt=.02)
    f=NS(env=env,model=model,phase='approach',fullscene=scene,
        state=dict(root_states=root,dof_pos=root.new_zeros(1,6)),
        start=root.new_zeros(1,3),goals=root.new_zeros(1,1,3),goal_mask=torch.ones(1,1,dtype=torch.bool),
        q0=root.new_zeros(1,6),checker=NS(corners=(centers[:1,None]+signs[None]*half[:1,None])[None]))
    monkeypatch.setattr(acceptance,'arm_mask',lambda *a:torch.tensor([False,True]))
    from gr00t.rl.auto_open import approach_reference
    monkeypatch.setattr(approach_reference,'realize_reference',lambda f,owners,p,q,L:(q,torch.ones(len(owners),dtype=torch.bool)))
    poses=root.new_zeros(1,3,3);joints=root.new_zeros(1,3,6);joints[0,1,0]=middle_joint
    return f,poses,joints,torch.tensor([3]),torch.tensor([0])


@pytest.mark.parametrize('part',[0,1],ids=['dog','arm'])
@pytest.mark.parametrize('axis,gap,expected',[(0,.03,False),(0,.049,False),(0,.051,True),
    (1,.049,False),(1,.051,True),(2,.024,False),(2,.026,True)])
def test_complete_certificate_enforces_same_anisotropic_distance(monkeypatch,part,axis,gap,expected):
    args=request(monkeypatch,part,axis,gap)
    valid,certificate,_=acceptance.certify(*args)
    assert bool(valid[0])==expected
    if part==1:
        assert bool(certificate['arm_endpoint_valid'][0])==expected


@pytest.mark.parametrize('middle_joint,expected',[(0.,True),(.02,False)])
def test_arm_path_cannot_pass_nearer_than_five_cm_between_clear_endpoints(monkeypatch,middle_joint,expected):
    args=request(monkeypatch,1,0,.051,middle_joint=middle_joint)
    valid,certificate,_=acceptance.certify(*args)
    assert certificate['arm_endpoint_valid'].all()
    assert bool(valid[0])==expected


def test_base_route_sampling_retains_exact_same_physical_rule():
    reference=torch.zeros(3,dtype=torch.float64)
    route=approach_pose_collision_margin(reference)
    route[:2]+=ROUTE_SAMPLING_RESOLUTION_M/2
    torch.testing.assert_close(route,locomotion_collision_margin(reference),atol=0,rtol=0)
