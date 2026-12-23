"""Synthetic requirements: command boundaries and symmetric soft losses."""
import pytest
import torch
from gr00t.rl.robot_control.ee_commands import previous_ee_target
from gr00t.rl.auto_open.gripper_soft_objective import distance_penalty,trajectory_soft_cost
from gr00t.rl.auto_open.joint_route_guidance import JointRouteGuide,ReleaseGuide,GraspGuide


def test_previous_target_survives_arbitrary_feedback_and_joint_mode():
    state=dict(ee_pos=torch.tensor([[99.,88.,77.]]),ee_orn=torch.tensor([[0.,1.,0.,0.]]),
        ee_goal_cart_world=torch.tensor([[1.,2.,3.]]),ee_goal_orn_quat_world=torch.tensor([[1.,0.,0.,0.]]),
        arm_joint_control_mask=torch.tensor([True]))
    rows=torch.tensor([0]);p,q=previous_ee_target(state,rows)
    assert torch.equal(p,state['ee_goal_cart_world'])
    assert torch.equal(q,state['ee_goal_orn_quat_world'])
    state['ee_pos'].add_(100)
    pp,qq=previous_ee_target(state,rows)
    assert torch.equal(pp,p) and torch.equal(qq,q)


def test_missing_previous_target_cannot_fall_back_to_measurement():
    state=dict(ee_pos=torch.zeros(1,3),ee_orn=torch.tensor([[1.,0.,0.,0.]]),arm_joint_control_mask=torch.tensor([True]))
    with pytest.raises(ValueError,match='previous EE command'):
        previous_ee_target(state,torch.tensor([0]))


def test_physical_reference_is_the_previous_upstream_target():
    state=dict(ee_pos=torch.zeros(1,3),ee_orn=torch.tensor([[1.,0.,0.,0.]]),
        ee_goal_cart_world=torch.ones(1,3),ee_goal_orn_quat_world=torch.tensor([[1.,0.,0.,0.]]),
        ee_reference_cart_world=torch.full((1,3),2.),ee_reference_orn_quat_world=torch.tensor([[0.,1.,0.,0.]]),
        ee_reference_valid=torch.tensor([True]))
    p,q=previous_ee_target(state,torch.tensor([0]))
    assert torch.equal(p,state['ee_reference_cart_world'])
    assert torch.equal(q,state['ee_reference_orn_quat_world'])


def test_grasp_and_retract_execute_identical_soft_objective():
    assert GraspGuide.__call__ is ReleaseGuide.__call__ is JointRouteGuide.__call__


def test_fixed_endpoint_costs_cannot_be_diluted_by_extra_clear_samples():
    short=torch.tensor([[2.,0.,3.]])
    long=torch.tensor([[2.,0.,0.,0.,0.,3.]])
    torch.testing.assert_close(trajectory_soft_cost(short,torch.tensor([3])),trajectory_soft_cost(long,torch.tensor([6])))


def test_same_penalty_in_reverse_and_no_depth_acceptance_rule():
    # Increasing overlap remains a finite soft cost, never an admission bit.
    gaps=torch.tensor([[[-.001,.02],[-.006,.02],[.02,.02]]],requires_grad=True)
    values=distance_penalty(gaps.amin(-1))
    assert values.is_floating_point() and torch.isfinite(values).all()
    torch.testing.assert_close(trajectory_soft_cost(values,torch.tensor([3])),trajectory_soft_cost(values.flip(1),torch.tensor([3])))
    values.sum().backward()
    assert (gaps.grad[0,:2,0]<0).all()
    assert (gaps.grad[0,:,1]==0).all()


def test_continuous_ik_rejects_branch_jumps_without_rejecting_other_owners(monkeypatch):
    from gr00t.rl.auto_open import joint_route_guidance as guidance
    from gr00t.rl.robot_control import pose_planning as pose
    from legged_gym.utils.ee_steady_inverse_gpu import BatchedSteadyEeInverseResult
    from types import SimpleNamespace as NS
    monkeypatch.setattr(pose,'solve_pose_targets',lambda p,*args,**kwargs:NS(arm_joint_positions=p.new_zeros(len(p),6)))
    def grid(p,q,*args,**kwargs):
        joints=p.new_zeros(*p.shape[:2],6)
        joints[:,:,0]=torch.arange(p.shape[1],device=p.device)[None]*.01
        joints[1,2,0]=.3  # One branch jump, within limits but discontinuous.
        return BatchedSteadyEeInverseResult(command_position_world=p,command_orientation_world_wxyz=q,
            arm_joint_positions=joints,arm_position_targets=joints.clone(),position_error=torch.zeros_like(p),
            orientation_error=torch.zeros_like(p),exact=torch.ones(p.shape[:2],dtype=torch.bool))
    monkeypatch.setattr(pose,'solve_pose_grid',grid)
    p=torch.zeros(3,4,3);q=torch.tensor([1.,0.,0.,0.]).expand(3,4,4).clone()
    roots=torch.zeros(3,13);roots[:,3]=1
    seeds=torch.zeros(3,4,6);seeds[0,2,0]=.5
    # A discontinuous numerical seed is harmless when IK solves a smooth
    # branch. The actual solved branch jump in owner 1 must still be rejected.
    valid,_,_=guidance.certify_continuous_ik(p,q,torch.full((3,),4),roots,torch.zeros(3,6),torch.tensor([[-1.,1.]]*6),.02,witness=seeds)
    assert valid.tolist()==[True,False,True]


def test_red_workspace_tiles_time_in_batches_without_changing_gradients(monkeypatch):
    from types import SimpleNamespace as NS
    from gr00t.rl.auto_open import gripper_soft_region as module
    monkeypatch.setattr(module,'MAX_RED_QUERY_CELLS',6)
    region=object.__new__(module.GripperSoftRegion)
    region.cover=NS(points=torch.zeros(1,2,3));calls=[]
    def prepared(angles):
        def distance(p,q):
            calls.append(p.shape)
            return p.square().sum(-1)
        return NS(distance=distance)
    region.at_apertures=prepared
    p=torch.randn(3,5,3,requires_grad=True);q=torch.zeros(3,5,4)
    value=region.distance(p,q,torch.zeros(3,5))
    torch.testing.assert_close(value,p.square().sum(-1))
    value.sum().backward()
    torch.testing.assert_close(p.grad,2*p.detach())
    assert all(shape[0]==3 and shape[1]==1 for shape in calls)
