"""Real Z1 FK/IK checks for references published by avoidance recovery."""
from types import SimpleNamespace as NS
import torch
from gr00t.rl.auto_open.ee_avoidance import fixed_base_guide
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
from gr00t.rl.utils.b2z1_asset import ROBOT_URDF
from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz


def test_fixed_base_recovery_publishes_continuous_ee_with_bounded_inverse():
    roots=torch.tensor([[0.,0.,.55,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]],dtype=torch.float64)
    initial=torch.tensor([[-1.57,1.2,-1.,-.2,.1,0.]],dtype=torch.float64)
    end=initial.clone();end[:,0]+=.08;end[:,2]-=.04
    guide=torch.lerp(initial[:,None],end[:,None],torch.linspace(0,1,65,dtype=torch.float64)[None,:,None])
    p,r,_=b2z1_gripper_pose_and_jacobian(roots[:,:3],roots[:,[4,5,6,3]],initial)
    state=dict(root_states=roots,dof_pos=initial,ee_pos=p,ee_orn=_matrix_to_quaternion_wxyz(r),arm_joint_control_mask=torch.tensor([True]))
    limits=torch.tensor(read_arm_joint_limits(ROBOT_URDF).copy(),dtype=torch.float64)
    pp,qq,joints,length,valid=fixed_base_guide(state,torch.tensor([0]),guide,torch.tensor([65]),limits,.02,NS(arm_joint_ids=torch.arange(6)),128)
    assert valid.all()
    torch.testing.assert_close(pp[:,0],p.float())
    L=int(length[0]);assert L<=128
    assert ((pp[:,1:L]-pp[:,:L-1]).norm(dim=-1)<=.003001).all()
    assert ((joints[:,1:L]-joints[:,:L-1]).abs()<=.020011).all()
    assert ((qq.norm(dim=-1)-1).abs()<1e-4).all()
