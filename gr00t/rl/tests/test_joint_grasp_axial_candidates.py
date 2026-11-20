"""Command continuity and scene ownership for bounded endpoint planning."""
from types import SimpleNamespace

import torch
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


def test_hypothetical_states_keep_actual_scene_owners(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp as planner
    from gr00t.rl.tests.joint_grasp_test_support import install_endpoint_bank
    install_endpoint_bank(monkeypatch,torch.tensor([[[.20,0.,.9]],[[.20,0.,.9]]],dtype=torch.float64))
    import gr00t.rl.robot_control.pose_planning as shared
    dtype=torch.float64
    model=SimpleNamespace()
    monkeypatch.setattr(planner,'world_boxes',lambda model,p,q,a:p[...,None,None,:].expand(*p.shape[:-1],1,8,3))
    queried=[]
    def clear(rows,corners,margin):
        assert (rows==7).all()
        queried.append(len(rows))
        return torch.ones(len(rows),1,dtype=torch.bool)
    seeds=[]
    def exact(p,q,**kw):
        seeds.extend(kw['initial_arm_joint_positions'][:,0].unique().tolist())
        return PoseResult(p,q,torch.zeros_like(p),torch.zeros_like(p))
    monkeypatch.setattr(shared,'solve_pose_targets',exact)
    state=dict(ee_pos=torch.tensor([[0.,0.,.9],[.05,0.,.9]],dtype=dtype),ee_orn=torch.tensor([[1.,0.,0.,0.]]*2,dtype=dtype),gripper_position=torch.full((2,1),-1.,dtype=dtype),root_states=torch.tensor([[0.,0.,.5,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]]*2,dtype=dtype),dof_pos=torch.stack((torch.zeros(6,dtype=dtype),torch.ones(6,dtype=dtype))))
    state.update(ee_goal_cart_world=state['ee_pos'].clone(),ee_goal_orn_quat_world=state['ee_orn'].clone(),gripper_command=state['gripper_position'].clone())
    state['ee_goal_cart_world'][:,0]+=.01
    state['ee_goal_orn_quat_world'][:]=torch.tensor([.9999500004166653,.009999833334166664,0.,0.],dtype=dtype)
    state['gripper_command'][:]=-.9
    result=planner.plan_joint_grasp(state,torch.tensor([7,7]),model,SimpleNamespace(clear=clear),torch.tensor([[.27,0.,.9]]*2,dtype=dtype),torch.tensor([[0.,1.,0.]]*2,dtype=dtype),torch.full((2,),.01,dtype=dtype),torch.full((2,),.08,dtype=dtype),torch.full((2,),-1.,dtype=dtype),torch.zeros(2,dtype=dtype),state['ee_orn'],torch.arange(6),torch.tensor([[-3.,3.]]*6,dtype=dtype),capacity=512,panel_body_index=0,state_rows=torch.tensor([0,1]),door_normal=state['ee_pos'].new_tensor([-1.,0.,0.]).expand(2,3))
    assert result.valid.all()
    torch.testing.assert_close(result.positions[:,0],state['ee_goal_cart_world'])
    torch.testing.assert_close(result.orientations[:,0],state['ee_goal_orn_quat_world'])
    torch.testing.assert_close(result.apertures[:,0],state['gripper_command'][:,0])
    assert set(seeds)=={0.,1.}
    assert queried

