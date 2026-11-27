from dataclasses import dataclass
import torch
from gr00t.rl.auto_open.gap_stance_reachability import fixed_height_suffix,evaluate_angle_field


def test_fixed_height_must_exist_for_the_whole_interval():
    field=torch.tensor([[[True,False,False],[False,True,True]],
                        [[True,True,True],[False,False,True]]])
    suffix,valid,height=fixed_height_suffix(field)
    assert valid.tolist()==[[False,True,True],[True,True,True]]
    assert height.tolist()==[[-1,1,1],[0,0,0]]
    assert not suffix[0,:,0].any()  # Per-angle height swapping is forbidden.


@dataclass
class Inverse:
    position_error:torch.Tensor
    orientation_error:torch.Tensor
    arm_joint_positions:torch.Tensor


def test_angles_can_use_disconnected_yaws_without_planning_and_are_solved_once():
    calls=[]
    def inverse(p,q,**kwargs):
        calls.append((p.clone(),q.clone()))
        ai=(torch.arange(len(p))//2)%3
        fits=torch.where(ai==0,q[:,3]<0,q[:,3]>0)
        error=torch.zeros_like(p);error[:,0]=torch.where(fits,0.,1.)
        return Inverse(error,torch.zeros_like(p),torch.zeros(len(p),6,dtype=p.dtype))
    dtype=torch.float64
    root=torch.zeros(1,13,dtype=dtype);root[:,3]=1
    zero=torch.zeros(1,3,dtype=dtype)
    result=evaluate_angle_field(root,torch.zeros(1,6,dtype=dtype),torch.tensor([[-3.,3.]]*6,dtype=dtype),
        hinge=zero,contact_zero=torch.tensor([[.5,0.,0.]],dtype=dtype),
        tip_local=torch.tensor([[.1,.02,.03]],dtype=dtype),depth_local=torch.tensor([[1.,0.,0.]],dtype=dtype),
        roll_sign=torch.ones(1,dtype=dtype),hinge_sign=torch.ones(1,dtype=dtype),
        heights=torch.tensor([.9,1.1],dtype=dtype),angles_deg=torch.tensor([5.,10.,30.],dtype=dtype),
        yaw_deg=torch.tensor([-90.,90.],dtype=dtype),reference=(zero,root[:,3:7],zero),
        comfort_radius=torch.ones(1,dtype=dtype)*10,inverse_solver=inverse,angle_batch_size=3)
    assert len(calls)==1  # Height, door angle and yaw share one batched solve.
    assert result['valid_by_start_angle'].tolist()==[[True,True,True]]
    assert result['witness_yaw_index'][0,0].tolist()==[0,1,1]
    assert result['selected_height_by_start_angle'].tolist()==[[0,0,0]]
    from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate,_yaw_rotate
    for ai,angle in enumerate((5.,10.,30.)):
        p=calls[0][0].reshape(2,3,2,3)[:,ai].reshape(-1,3)
        q=calls[0][1].reshape(2,3,2,4)[:,ai].reshape(-1,4)
        assert set(p[:,2].tolist())==set(torch.tensor([.9,1.1]).float().double().tolist())
        contact=p+quat_rotate(q,torch.tensor([.1,.02,.03],dtype=dtype).expand_as(p))
        expected=_yaw_rotate(torch.tensor(angle*torch.pi/180,dtype=dtype),torch.tensor([.5,0.,0.],dtype=dtype))
        torch.testing.assert_close(contact[:,:2],expected[None,:2].expand(len(p),-1),atol=1e-7,rtol=0)


def test_depth_cannot_switch_between_angles_and_every_width_is_required():
    from gr00t.rl.auto_open.gap_stance_reachability import fixed_height_depth_width_suffix
    # Width 0 can use depth 0 early and depth 1 late, but no fixed depth works.
    field=torch.zeros((1,2,1,2,3),dtype=torch.bool)
    field[0,0,0,0]=torch.tensor([True,False,False])
    field[0,0,0,1]=torch.tensor([False,True,True])
    field[0,1,0,0]=True
    result=fixed_height_depth_width_suffix(field)
    assert result['valid_by_start_angle'].tolist()==[[False,True,True]]
    assert result['selected_depth_by_width_start_angle'].tolist()==[[[-1,1,1],[0,0,0]]]


def test_height_and_depth_may_adapt_to_width_but_not_to_angle():
    from gr00t.rl.auto_open.gap_stance_reachability import fixed_height_depth_width_suffix
    field=torch.zeros((1,2,2,2,3),dtype=torch.bool)
    field[0,0,0,1]=True
    field[0,1,1,0]=True
    result=fixed_height_depth_width_suffix(field)
    assert result['valid_by_start_angle'].all()
    assert result['selected_height_by_width_start_angle'].tolist()==[[[0,0,0],[1,1,1]]]
    assert result['selected_depth_by_width_start_angle'].tolist()==[[[1,1,1],[0,0,0]]]
    field[0,1,:,:,1]=False
    assert not fixed_height_depth_width_suffix(field)['valid_by_start_angle'][0,0]


def test_both_offline_evaluators_use_online_zero_flip_and_reject_other_branches():
    import pytest
    from gr00t.rl.auto_open.gap_stance_exists import evaluate_angle_field as lazy
    from gr00t.rl.auto_open.pull_insert_planning import unflipped_horizontal_orientation
    from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate
    dtype=torch.float64
    root=torch.zeros(1,13,dtype=dtype);root[:,3]=1
    zero=torch.zeros(1,3,dtype=dtype)
    yaw=torch.tensor([-90.,0.,90.],dtype=dtype)
    depth=torch.tensor([[1.,0.,.1]],dtype=dtype)
    expected=unflipped_horizontal_orientation(yaw[None]*torch.pi/180,depth[:,None]).float().double()[0]
    for evaluator in (evaluate_angle_field,lazy):
        seen=[]
        def inverse(p,q,**kwargs):
            seen.append(q.clone())
            return Inverse(torch.zeros_like(p),torch.zeros_like(p),torch.zeros(len(p),6,dtype=p.dtype))
        kwargs=dict(hinge=zero,contact_zero=torch.tensor([[.5,0.,0.]],dtype=dtype),
            tip_local=torch.tensor([[.1,.02,.03]],dtype=dtype),depth_local=depth,
            roll_sign=torch.ones(1,dtype=dtype),hinge_sign=torch.ones(1,dtype=dtype),
            heights=torch.tensor([1.],dtype=dtype),angles_deg=torch.tensor([30.],dtype=dtype),
            yaw_deg=yaw,reference=(zero,root[:,3:7],zero),comfort_radius=torch.full((1,),10.,dtype=dtype),inverse_solver=inverse)
        evaluator(root,torch.zeros(1,6,dtype=dtype),torch.tensor([[-3.,3.]]*6,dtype=dtype),**kwargs)
        actual=torch.cat(seen)
        assert (torch.cdist(actual,expected).amin(-1)<1e-10).all()
        up=quat_rotate(actual,torch.tensor([0.,1.,0.],dtype=dtype).expand(len(actual),-1))
        torch.testing.assert_close(up[:,2],-torch.ones(len(actual),dtype=dtype),atol=1e-7,rtol=0)
        kwargs['roll_sign']=-torch.ones(1,dtype=dtype)
        with pytest.raises(ValueError,match='0-degree'):
            evaluator(root,torch.zeros(1,6,dtype=dtype),torch.tensor([[-3.,3.]]*6,dtype=dtype),**kwargs)


def test_zero_flip_preserves_middle_preset_fixed_to_moving_finger_handedness():
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from gr00t.rl.auto_open.pull_insert_planning import unflipped_horizontal_orientation
    from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate
    dtype=torch.float64
    # Authoritative DoorMan middle preset; joint6=0 here is not an IK lock.
    middle=torch.tensor([[-1.57,1.75,-.785,-.93,0.,0.]],dtype=dtype)
    _,rotation,_=b2z1_gripper_pose_and_jacobian(torch.zeros(1,3,dtype=dtype),
        torch.tensor([[0.,0.,0.,1.]],dtype=dtype),middle)
    heading=torch.atan2(rotation[:,1,0],rotation[:,0,0])
    candidate=unflipped_horizontal_orientation(heading)
    # The authored stator maps gripper local +Z to fixed->moving finger side.
    closing=quat_rotate(candidate,torch.tensor([[0.,0.,1.]],dtype=dtype))
    middle_closing=rotation[:,:,2]
    assert (closing*middle_closing).sum(-1).item()>.9999
    assert closing[0,1]>0  # Previous inverted branch points toward -Y.
    for yaw in (-2.,0.,1.4):
        q=unflipped_horizontal_orientation(torch.tensor([yaw],dtype=dtype))
        side=quat_rotate(q,torch.tensor([[0.,0.,1.]],dtype=dtype))
        expected=torch.tensor([[-torch.sin(torch.tensor(yaw)),torch.cos(torch.tensor(yaw)),0.]],dtype=dtype)
        torch.testing.assert_close(side,expected,atol=1e-7,rtol=0)
