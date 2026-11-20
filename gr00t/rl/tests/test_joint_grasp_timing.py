"""The coupled reference respects existing jaw rate limits."""
from dataclasses import dataclass
from types import SimpleNamespace
import torch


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


def test_delayed_closure_respects_unilateral_actuator_speed(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp as planner
    from gr00t.rl.tests.joint_grasp_test_support import install_endpoint_bank
    install_endpoint_bank(monkeypatch,torch.tensor([[[.20,0.,.9],[.195,0.,.9]]],dtype=torch.float64))
    import gr00t.rl.robot_control.pose_planning as shared
    dtype=torch.float64
    model=SimpleNamespace()
    def boxes(model,p,q,a):
        corners=p[...,None,None,:].expand(*p.shape[:-1],1,8,3).clone();corners[...,2]=a[...,None,None]
        return corners
    monkeypatch.setattr(planner,'world_boxes',boxes)
    # This obstacle requires late closure while the EE is still advancing.
    scene=SimpleNamespace(clear=lambda rows,corners,margin:((corners[:,0,0,0]>=.14)|(corners[:,0,0,2]<=-.8))[:,None])
    monkeypatch.setattr(shared,'solve_pose_targets',lambda p,q,**kw:PoseResult(p,q,torch.zeros_like(p),torch.zeros_like(p)))
    state=dict(ee_pos=torch.tensor([[0.,0.,.9]],dtype=dtype),ee_orn=torch.tensor([[1.,0.,0.,0.]],dtype=dtype),gripper_position=torch.tensor([[-1.]],dtype=dtype),root_states=torch.tensor([[0.,0.,.5,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]],dtype=dtype),dof_pos=torch.zeros(1,6,dtype=dtype))
    state.update(ee_goal_cart_world=state['ee_pos'].clone(),ee_goal_orn_quat_world=state['ee_orn'].clone(),gripper_command=state['gripper_position'].clone())
    result=planner.plan_joint_grasp(state,torch.tensor([0]),model,scene,torch.tensor([[.27,0.,.9]],dtype=dtype),torch.tensor([[0.,1.,0.]],dtype=dtype),torch.tensor([.01],dtype=dtype),torch.tensor([.08],dtype=dtype),torch.tensor([-1.],dtype=dtype),torch.tensor([0.],dtype=dtype),state['ee_orn'],torch.arange(6),torch.tensor([[-3.,3.]]*6,dtype=dtype),capacity=512,panel_body_index=0,door_normal=state['ee_pos'].new_tensor([-1.,0.,0.]).expand(len(state['ee_pos']),3))
    assert result.valid.item(),result.diagnostics
    length=int(result.lengths[0]);angle=result.apertures[0,:length];position=result.positions[0,:length]
    assert float(angle.diff().abs().max())<=.5*.02+1e-6
    assert ((angle>angle[0]+.01)&((position-position[-1]).norm(dim=-1)>.01)).any()
