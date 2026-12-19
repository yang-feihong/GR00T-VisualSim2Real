"""Certification retries IK by temporal continuation without changing commands."""
from dataclasses import dataclass
from types import SimpleNamespace as NS
import torch
import pytest
from gr00t.rl.auto_open import grasp_certification as module

@dataclass
class Inverse:
    position_error:torch.Tensor
    orientation_error:torch.Tensor
    arm_joint_positions:torch.Tensor


def local_inverse(p,q,*,initial_arm_joint_positions,**kwargs):
    previous=initial_arm_joint_positions[:,0]
    reachable=(p[:,0]-previous).abs()<.26
    error=torch.zeros_like(p);error[:,0]=torch.where(reachable,0.,.1)
    joints=initial_arm_joint_positions.clone();joints[:,0]=p[:,0]
    return Inverse(error,torch.zeros_like(p),joints)


def paths():
    p=torch.zeros(2,5,3,dtype=torch.float64);p[:,:,0]=torch.linspace(0,1,5)
    q=torch.zeros(2,5,4,dtype=p.dtype);q[:,:,0]=1
    roots=torch.zeros(2,13,dtype=p.dtype);roots[:,3]=1
    joints=torch.zeros(2,6,dtype=p.dtype)
    lengths=torch.tensor([5,3]);mask=torch.arange(5)[None]<(lengths-1)[:,None]
    limits=torch.tensor([[-2.,2.]]*6,dtype=p.dtype)
    return p,q,lengths,roots,joints,limits,mask


def test_continuation_solves_local_basin_and_keeps_ragged_commands(monkeypatch):
    monkeypatch.setattr(module,'solve_pose_targets',local_inverse)
    p,q,lengths,roots,joints,limits,mask=paths();original=p.clone()
    result,diag=module.validate_grasp_continuation(p,q,lengths,roots,joints,limits,checked_mask=mask)
    assert result.tolist()==[True,True]
    assert diag['checked_samples'].tolist()==[4,2]
    assert torch.equal(p,original) and not joints.any()
    # Fixed initial seeds fail the middle of the same reachable curve.
    assert local_inverse(p[:,3],q[:,3],initial_arm_joint_positions=joints).position_error.norm(dim=-1).gt(.004).all()


def test_continuation_keeps_original_residual_and_joint_limit_rejections(monkeypatch):
    monkeypatch.setattr(module,'solve_pose_targets',local_inverse)
    p,q,lengths,roots,joints,limits,mask=paths()
    lengths[:]=5;mask=torch.arange(5)[None].expand(2,-1)<4
    p[0,2,0]=1.5
    limits[0]=torch.tensor([-.3,.3])
    result,_=module.validate_grasp_continuation(p,q,lengths,roots,joints,limits,checked_mask=mask)
    assert result.tolist()==[False,False]


def test_certification_retries_only_geometry_clear_inverse_failures(monkeypatch):
    p=torch.zeros(3,3,3,dtype=torch.float64);p[:,0,0]=torch.arange(3)
    q=torch.zeros(3,3,4,dtype=p.dtype);q[:,:,0]=1
    plan=NS(positions=p,orientations=q,apertures=torch.zeros(3,3),lengths=torch.tensor([3,3,3]),valid=torch.ones(3,dtype=torch.bool))
    monkeypatch.setattr(module,'grasp_route_geometry',lambda *a,**kw:(torch.tensor([[True]*3,[False]*3,[True]*3]),{}))
    monkeypatch.setattr(module,'validate_pose_path',lambda *a,**kw:(torch.tensor([True,False,False]),{}))
    calls=[]
    def retry(pp,qq,length,roots,joints,limits,**kw):
        calls.append(pp.clone());assert pp[0,0,0]==2
        return torch.ones(1,dtype=torch.bool),{}
    monkeypatch.setattr(module,'validate_grasp_continuation',retry)
    bodies=torch.zeros(3,1,13);bodies[:,:,3]=1
    state=dict(door_body_state_w=bodies,root_states=torch.zeros(3,13),dof_pos=torch.zeros(3,6))
    geom=dict(handle_center_local=torch.zeros(3,3),handle_axis_local=torch.ones(3,3),handle_half_length=torch.ones(3),handle_radius=torch.ones(3))
    planner=NS(joint_grasp_model=None,joint_grasp_scene=None,joint_grasp_lever=None,gpu_stage_constants={'geometry':geom},arm_joint_ids=torch.arange(6),joint_limits=torch.tensor([[-2.,2.]]*6))
    result=module.certify_grasp(planner,NS(handle_body_idx=0,env=NS(dt=.02)),state,torch.arange(3),plan)
    assert result.tolist()==[True,False,True] and len(calls)==1


@pytest.mark.parametrize('geometry,original,witness_ok,expected,calls', [
    (True,False,True,True,1),(True,False,False,False,1),
    (False,False,True,False,0),(True,True,False,True,0)])
def test_certified_witness_is_rechecked_and_cannot_bypass_other_gates(monkeypatch,geometry,original,witness_ok,expected,calls):
    from gr00t.rl.auto_open import grasp_connection_search as connection
    p=torch.zeros(1,4,3,dtype=torch.float64);q=torch.zeros(1,4,4,dtype=p.dtype);q[:,:,0]=1
    witness=torch.full((1,4,6),.2,dtype=p.dtype)
    plan=NS(positions=p,orientations=q,apertures=torch.zeros(1,4),lengths=torch.tensor([4]),valid=torch.tensor([True]),joint_witness=witness)
    monkeypatch.setattr(module,'grasp_route_geometry',lambda *a,**kw:(torch.full((1,4),geometry,dtype=torch.bool),{}))
    monkeypatch.setattr(module,'validate_pose_path',lambda *a,**kw:(torch.tensor([original]),{}))
    monkeypatch.setattr(module,'validate_grasp_continuation',lambda *a,**kw:(torch.tensor([False]),{}))
    seen=[]
    def check(pp,qq,length,roots,seeds,limits,**kw):
        seen.append(1)
        assert torch.equal(pp,p) and torch.equal(qq,q)
        assert torch.equal(seeds,witness[:,0])
        assert torch.equal(kw['sample_seeds'],witness)
        assert kw['max_joint_step_rad']==pytest.approx(.06)
        assert kw['checked_mask'].tolist()==[[True,True,True,False]]
        return torch.tensor([witness_ok]),{}
    monkeypatch.setattr(connection,'check_configuration_witness',check)
    bodies=torch.zeros(1,1,13);bodies[:,:,3]=1
    state=dict(door_body_state_w=bodies,root_states=torch.zeros(1,13),dof_pos=torch.zeros(1,6))
    geom=dict(handle_center_local=torch.zeros(1,3),handle_axis_local=torch.ones(1,3),handle_half_length=torch.ones(1),handle_radius=torch.ones(1))
    planner=NS(joint_grasp_model=None,joint_grasp_scene=None,joint_grasp_lever=None,gpu_stage_constants={'geometry':geom},arm_joint_ids=torch.arange(6),joint_limits=torch.tensor([[-2.,2.]]*6))
    result=module.certify_grasp(planner,NS(handle_body_idx=0,env=NS(dt=.02)),state,torch.tensor([0]),plan)
    assert result.item()==expected and len(seen)==calls
    assert torch.equal(plan.positions,p) and torch.equal(plan.joint_witness,witness)
