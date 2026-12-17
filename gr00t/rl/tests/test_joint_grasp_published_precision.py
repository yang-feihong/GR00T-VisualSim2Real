"""A geometrically rejected published route must not hide a valid alternative."""
from types import SimpleNamespace

import torch
import pytest
from dataclasses import dataclass


@dataclass
class PoseResult:
    command_position_world: torch.Tensor
    command_orientation_world_wxyz: torch.Tensor
    position_error: torch.Tensor
    orientation_error: torch.Tensor
    arm_joint_positions: torch.Tensor = None

    def __post_init__(self):
        if self.arm_joint_positions is None:
            self.arm_joint_positions=self.command_position_world.new_zeros((len(self.command_position_world),6))


@pytest.mark.parametrize("ik_error", [0., .002, .005])
def test_fixed_targets_after_publication_rounding(monkeypatch,ik_error):
    import gr00t.rl.auto_open.joint_grasp as planner
    from gr00t.rl.tests.joint_grasp_test_support import install_endpoint_bank
    checked_endpoints=install_endpoint_bank(monkeypatch,torch.tensor([[[2048.2,0.,.9],[2048.25,0.,.9]]],dtype=torch.float64))
    import gr00t.rl.robot_control.pose_planning as shared
    grid_queries=[]
    solve_grid=shared.solve_pose_grid
    def record_grid(p,q,*args,**kwargs):
        grid_queries.append((p.clone(),kwargs.get('query_mask')))
        return solve_grid(p,q,*args,**kwargs)
    monkeypatch.setattr(shared,'solve_pose_grid',record_grid)
    dtype=torch.float64
    model=SimpleNamespace()
    monkeypatch.setattr(planner,'world_boxes',lambda model,p,q,a:p[...,None,None,:].expand(*p.shape[:-1],1,8,3))
    scene=SimpleNamespace(clear=lambda rows,corners,margin:(corners[...,0].amin(-1)>=2048.199975))
    def exact(p,q,**kwargs):
        error=torch.zeros_like(p);error[:,0]=ik_error
        return PoseResult(command_position_world=p+error,command_orientation_world_wxyz=q,
            position_error=error,orientation_error=torch.zeros_like(p))
    monkeypatch.setattr(shared,'solve_pose_targets',exact)
    state=dict(ee_pos=torch.tensor([[2048.35,0.,1.3]],dtype=dtype),
        ee_orn=torch.tensor([[1.,0.,0.,0.]],dtype=dtype),gripper_position=torch.tensor([[-1.]],dtype=dtype),
        root_states=torch.tensor([[2048.,0.,.5,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]],dtype=dtype),
        dof_pos=torch.zeros(1,6,dtype=dtype))
    state.update(ee_goal_cart_world=state['ee_pos'].clone(),ee_goal_orn_quat_world=state['ee_orn'].clone(),gripper_command=state['gripper_position'].clone())
    result=planner.plan_joint_grasp(state,torch.tensor([0]),model,scene,
        torch.tensor([[2048.3,0.,.9]],dtype=dtype),torch.tensor([[0.,1.,0.]],dtype=dtype),
        torch.tensor([.01],dtype=dtype),torch.tensor([.08],dtype=dtype),
        torch.tensor([-1.],dtype=dtype),torch.tensor([0.],dtype=dtype),state['ee_orn'],
        torch.arange(6),torch.tensor([[-3.,3.]]*6,dtype=dtype),capacity=512,panel_body_index=0,door_normal=state['ee_pos'].new_tensor([-1.,0.,0.]).expand(len(state['ee_pos']),3))
    assert len(checked_endpoints)==1
    assert grid_queries[0][0].shape[1]==1  # endpoint admission precedes paths
    if ik_error>.004:
        assert len(grid_queries)==2  # primary and fallback branch searches only
        assert all(request.shape[1]==1 for request,_ in grid_queries)
    else:
        # A rejected route may lead to another proposal for the same endpoint.
        # Every path must reuse the endpoint IK, regardless of proposal count.
        assert len(grid_queries)>=2
        for positions, checked_mask in grid_queries[1:]:
            assert positions.shape[1]>1
            assert not checked_mask[:,-1].any()
    assert result.valid.item()==(ik_error<=.004),result.diagnostics
    if not result.valid.item():return
    endpoint=result.positions[0,int(result.lengths[0])-1]
    assert abs(float(endpoint[0])-2048.25)<1e-8
    assert (result.positions[0,:int(result.lengths[0]),0]>=2048.199975).all()
    candidates=tuple(x[0] for x in checked_endpoints[0])
    matches=(candidates[0]==endpoint).all(-1)
    assert matches.any()
    index=int(result.lengths[0])-1
    assert torch.equal(result.orientations[0,index],candidates[1][matches][0])
    assert torch.equal(result.apertures[0,index],candidates[2][matches][0])
    assert torch.equal(result.positions[0,0],state['ee_goal_cart_world'][0].float().double())
