import math
import torch
from gr00t.rl.pick.grasp_sampling import grasp_bases
from gr00t.rl.pick.pregrasp_search import wrist_deviation
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def test_insensitive_top_covers_uniform_spin_quadrants_about_one_reference():
    ref=torch.zeros(1,13,dtype=torch.float64);ref[:,3]=1
    obj=ref.clone();obj[:,:3]=ref.new_tensor([1.,0.,.5])
    profile={k:torch.tensor([v]) for k,v in dict(top_allowed=True,direction_sensitive=False,direction_sensitive_two_axis=False,top_long_axis_graspable_size=True,top_short_axis_graspable_size=True).items()}
    q=ref.new_tensor([[math.sqrt(.5),0.,math.sqrt(.5),0.]])
    bases,count=grasp_bases(dict(root_states=ref,object_state=obj),q,profile)
    assert count.tolist()==[4]
    closing=_quat_rotate(bases,ref.new_tensor([0.,0.,1.]))
    forward=_quat_rotate(bases,ref.new_tensor([1.,0.,0.]))
    torch.testing.assert_close(closing[0],ref.new_tensor([[0.,1.,0.],[0.,-1.,0.],[-1.,0.,0.],[1.,0.,0.]]),atol=1e-12,rtol=0)
    torch.testing.assert_close(forward,ref.new_tensor([[[0.,0.,-1.]]]).expand_as(forward),atol=1e-12,rtol=0)
    angle=wrist_deviation(bases,bases[:,0])
    torch.testing.assert_close(angle,ref.new_tensor([[0.,math.pi,math.pi/2,math.pi/2]]),atol=1e-12,rtol=0)


def test_insensitive_top_and_side_use_rotated_arm_mount_not_body_origin():
    from gr00t.rl.utils.b2z1_asset import read_arm_mount
    from gr00t.rl.robot_control.motion_math import _quat_multiply
    root=torch.zeros(2,13,dtype=torch.float64)
    root[:,:3]=root.new_tensor([2.,-3.,.5])
    # Nonzero roll and yaw ensure the mount offset follows the full body pose.
    yaw=root.new_tensor([[math.cos(.4),0.,0.,math.sin(.4)]])
    roll=root.new_tensor([[math.cos(.1),math.sin(.1),0.,0.]])
    root[:,3:7]=_quat_multiply(yaw,roll)
    mount=root[:,:3]+_quat_rotate(root[:,3:7],root.new_tensor(read_arm_mount()[0]))
    obj=root.clone();obj[:,:3]=mount+root.new_tensor([-.08,.03,.2])
    centers=obj[:,:3].clone()
    # The asset origin need not coincide with its geometric volume center.
    obj[:,:3]+=root.new_tensor([.01,-.03,0.])
    top=torch.tensor([True,False])
    q=root.new_tensor([[math.sqrt(.5),0.,math.sqrt(.5),0.],[1.,0.,0.,0.]])
    profile=dict(top_allowed=top,direction_sensitive=torch.zeros(2,dtype=torch.bool),
        direction_sensitive_two_axis=torch.zeros(2,dtype=torch.bool),
        top_long_axis_graspable_size=torch.ones(2,dtype=torch.bool),
        top_short_axis_graspable_size=torch.ones(2,dtype=torch.bool))
    bases,_=grasp_bases(dict(root_states=root,object_state=obj),q,profile,target_centers=centers)
    axes=q.new_tensor([0.,0.,1.]).expand(2,-1)
    actual=_quat_rotate(bases[:,0],axes)[:,:2]
    toward=centers[:,:2]-mount[:,:2];toward/=toward.norm(dim=-1,keepdim=True)
    expected=torch.stack((-toward[:,1],toward[:,0]),-1)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=0)
    insertion=_quat_rotate(bases[:,0],q.new_tensor([1.,0.,0.]))
    torch.testing.assert_close(insertion[0],q.new_tensor([0.,0.,-1.]),atol=1e-12,rtol=0)
    torch.testing.assert_close(insertion[1,:2],toward[1],atol=1e-12,rtol=0)
    wrong=centers[:,:2]-root[:,:2];wrong/=wrong.norm(dim=-1,keepdim=True)
    assert not torch.allclose(actual,wrong,atol=.01,rtol=0)


def test_insensitive_top_keeps_counterclockwise_sign_even_if_initial_wrist_opposes_it():
    from gr00t.rl.utils.b2z1_asset import read_arm_mount
    from gr00t.rl.robot_control.motion_math import _quat_multiply
    root=torch.zeros(1,13,dtype=torch.float64);root[:,3]=1
    obj=root.clone();obj[:,:3]=root.new_tensor(read_arm_mount()[0])+root.new_tensor([1.,0.,.2])
    q=root.new_tensor([[math.sqrt(.5),0.,math.sqrt(.5),0.]])
    reference=_quat_multiply(q.new_tensor([[math.sqrt(.5),0.,0.,-math.sqrt(.5)]]),q)
    profile={k:torch.tensor([v]) for k,v in dict(top_allowed=True,direction_sensitive=False,direction_sensitive_two_axis=False,top_long_axis_graspable_size=True,top_short_axis_graspable_size=True).items()}
    bases,_=grasp_bases(dict(root_states=root,object_state=obj,ee_orn=reference),q,profile)
    torch.testing.assert_close(_quat_rotate(bases[:,0],q.new_tensor([0.,0.,1.])),q.new_tensor([[0.,1.,0.]]),atol=1e-12,rtol=0)
