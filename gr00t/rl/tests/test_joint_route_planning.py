"""Real target ownership and speed contracts of the common joint planner."""
from types import SimpleNamespace
import torch
import pytest
from gr00t.rl.auto_open.joint_trajectory import JointRequest,plan_joint_routes,dense_joint_clock,compact_goals,_goal_indices


@pytest.mark.parametrize('inference',[False,True])
def test_empty_generated_goal_bank_cannot_accept_a_stationary_placeholder(inference):
    start=torch.tensor([[0.,0.,0.],[10.,20.,.1]])
    request=JointRequest(SimpleNamespace(),{},None,SimpleNamespace(departure_start=start),
        start[:,None],torch.zeros(2,1,dtype=torch.bool),'approach',torch.zeros(2),
        torch.zeros(2,6),torch.zeros(2,6),capacity=16)
    with torch.inference_mode(inference):
        result=plan_joint_routes(request)
    result.timeline.clear(torch.arange(2))
    assert not result.valid.any()
    assert not result.timeline.length.any()


def test_goal_compaction_never_marks_padding_as_a_generated_goal():
    goals=torch.tensor([[[0.,0.,0.],[1.,2.,.3],[0.,0.,0.]],[[0.,0.,0.]]*3])
    mask=torch.tensor([[False,True,False],[False,False,False]])
    actual,valid=compact_goals(goals,mask)
    assert actual.shape==(2,1,3)
    assert valid.tolist()==[[True],[False]]
    torch.testing.assert_close(actual[0,0],goals[0,1])


def test_joint_clock_limits_body_and_arm_on_the_same_clock():
    base=torch.tensor([[[0.,0.,0.],[.4,0.,.2],[.4,.3,-.1]]],dtype=torch.float64)
    joints=torch.tensor([[[0.]*6,[.7]*6,[.2]*6]],dtype=torch.float64)
    p,q,length=dense_joint_clock(base,joints,.02)
    delta=p[:,1:]-p[:,:-1]
    assert (delta[...,:2].norm(dim=-1)<=.25*.02+1e-6).all()
    assert (delta[...,2].abs()<=.4*.02+1e-6).all()
    assert ((q[:,1:]-q[:,:-1]).abs()<=.02+1e-6).all()
    torch.testing.assert_close(p[0,length[0]-1],base[0,-1].float())
    torch.testing.assert_close(q[0,length[0]-1],joints[0,-1].float())


def test_free_turning_exit_cannot_be_hidden_by_blocked_straight_goals():
    bank=torch.tensor([[[1.,0.,0.],[1.,.8,.8],[1.,-.8,-.8],[1.2,-1.,-1.3]]]*2)
    valid=torch.ones(2,4,dtype=torch.bool);clear=torch.tensor([[False,False,False,True],[True,False,False,False]])
    indices,mask=_goal_indices(bank,valid,clear,torch.zeros(2,4),torch.zeros(2,3),torch.tensor([[1.,0.,0.]]*2))
    assert indices[:,0].tolist()==[3,0]
    assert mask[:,0].all()


def test_ee_path_uses_the_installed_clock_and_holds_the_endpoint(monkeypatch):
    from gr00t.rl.auto_open.joint_trajectory import ee_paths
    from gr00t.rl.robot_control import kinematics
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    def forward(position,orientation,joints):
        rotation=torch.eye(3,dtype=position.dtype)[None].expand(len(position),-1,-1)
        return position+joints[:,:3],rotation,None
    monkeypatch.setattr(kinematics,'b2z1_gripper_pose_and_jacobian',forward)
    roots=torch.zeros(1,13);roots[:,2]=.5;roots[:,3]=1
    timeline=BasePoseTrajectory(1,'cpu',capacity=5)
    timeline.poses[0,:,0]=torch.tensor([0.,1.,2.,2.,2.]);timeline.length[:]=3
    positions,orientations=ee_paths(roots,timeline,torch.zeros(1,5,6))
    torch.testing.assert_close(positions[0,:,0],torch.tensor([0.,1.,2.,2.,2.]))
    torch.testing.assert_close(positions[0,:,2],torch.full((5,),.5))
    torch.testing.assert_close(orientations,torch.tensor([1.,0.,0.,0.])[None,None].expand(1,5,-1))
