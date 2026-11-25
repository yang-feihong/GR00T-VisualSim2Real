"""Joint preparation must preserve Cartesian continuity and certified dispatch."""
from types import SimpleNamespace
import torch
from gr00t.rl.auto_open.panel_joint_arrival import _joint_references, recover_joint_goals
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.robot_control.motion_targets import PaddedPathBank


def test_joint_reference_speed_endpoint_and_capacity_are_explicit():
    start=torch.tensor([[0.,.4,-.6,.1,0.,0.]],dtype=torch.float64)
    goal=torch.tensor([[1.,.8,-1.,.2,.1,0.]],dtype=torch.float64)
    middle=start.clone();middle[:,1]=1.5
    speed=torch.tensor([[.9,.45,.9,.9,.9,.9]],dtype=torch.float64)
    commands,length,_=_joint_references(start,goal,middle,384,speed,.02)
    assert (length<=384).all()
    torch.testing.assert_close(commands[:,:,0],start.float()[:,None].expand(-1,2,-1))
    torch.testing.assert_close(commands[:,:,-1],goal.float()[:,None].expand(-1,2,-1))
    assert ((commands[:,:,1:]-commands[:,:,:-1]).abs()<=speed[:,None,None]*.02+1e-7).all()
    _,overflow,_=_joint_references(start,goal,middle,8,speed,.02)
    assert (overflow>8).all()


def test_endpoint_recovery_never_reanchors_an_active_ee_stage():
    rows=torch.tensor([0]);original=torch.zeros(1,2,dtype=torch.bool)
    result=recover_joint_goals(SimpleNamespace(),SimpleNamespace(),
        {'arm_joint_control_mask':torch.tensor([False])},rows,
        {'geometry_valid':torch.ones_like(original)},original)
    assert result is original
    assert recover_joint_goals(SimpleNamespace(),SimpleNamespace(),
        {'arm_joint_control_mask':torch.tensor([False])},rows,
        {'geometry_valid':torch.ones_like(original)},original,force=True) is original


def test_preparation_remains_joint_controlled_then_requests_normal_replan():
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device='cpu';fsm.Stage=SimpleNamespace(MOVE_TO_PANEL_STANDOFF=1)
    fsm.stage=torch.tensor([1]);fsm.stage_steps=torch.zeros(1,dtype=torch.int32)
    fsm.mask=lambda stage:torch.tensor([True])
    fsm.panel_contact_plan_valid=torch.tensor([True])
    fsm.panel_joint_arrival_valid=torch.tensor([True])
    fsm.panel_joint_arrival_settle=torch.zeros(1,dtype=torch.int32)
    fsm.panel_joint_arrival_goal=torch.full((1,6),.1)
    fsm.env=SimpleNamespace(arm_joint_ids=torch.arange(6))
    fsm.panel_arrival_path=PaddedPathBank(1,4,'cpu')
    p=torch.zeros(1,2,3);q=torch.tensor([[[1.,0.,0.,0.]]]).expand(1,2,4)
    fsm.panel_arrival_path.install_tensor(torch.tensor([0]),p,q,torch.tensor([2]))
    fsm.panel_arrival_joint_commands=torch.full((1,4,6),.1)
    fsm.ee_command_world=torch.full((1,3),7.)
    fsm.ee_orientation_command=torch.tensor([[1.,0.,0.,0.]])
    fsm.q_closed=torch.zeros(1)
    fsm._base_hold_command=lambda *args:None
    sent=[]
    fsm.arm_joint_target=lambda rows,target,buffers:sent.append(target.clone())
    def unexpected(*args):raise AssertionError('EE command during joint preparation')
    fsm.arm_pose_target=unexpected;fsm.gripper_target=lambda *args:None
    fsm.control_joint_speed=lambda *args:torch.zeros(1,6)
    state={'dof_pos':torch.full((1,6),.1)}
    for _ in range(10):
        fsm.command_move_to_panel_standoff(state,None)
        assert not len(fsm.advance_move_to_panel_standoff(state,torch.zeros(1)))
    assert len(sent)==10
    assert not fsm.panel_contact_plan_valid.any()
    assert not fsm.panel_joint_arrival_valid.any()
    assert fsm.panel_arrival_path.length.item()==0
    torch.testing.assert_close(fsm.ee_command_world,torch.full((1,3),7.))
    assert fsm.contact_plan_requests().tolist()==[0]


def test_extended_waypoint_routes_keep_sample_count_and_held_endpoints():
    from gr00t.rl.auto_open.panel_joint_arrival import _references_from_vertices
    vertices=torch.zeros(2,3,5,6,dtype=torch.float64)
    vertices[:,:,1,1]=.3
    vertices[:,:,2,0]=.4
    vertices[:,:,3,4]=.2
    vertices[:,:,4,:]=.1
    speed=torch.ones(2,6,dtype=torch.float64)*.9
    commands,length,returned=_references_from_vertices(vertices,384,speed,.02)
    assert commands.shape==(2,3,384,6)
    torch.testing.assert_close(returned,vertices)
    torch.testing.assert_close(commands[:,:,-1],vertices[:,:,-1].float())
    assert ((commands[:,:,1:]-commands[:,:,:-1]).abs()<=.0180001).all()
    for row in range(2):
        for route in range(3):
            torch.testing.assert_close(commands[row,route,length[row,route]-1],vertices[row,route,-1].float())


def test_recovered_endpoint_uses_shared_position_and_path_joint_standards(monkeypatch):
    # A 2mm endpoint error is legal under the existing shared4mm standard.
    # The fallback must not silently tighten that to0.1mm and discard it.
    from gr00t.rl.robot_control import pose_planning
    from gr00t.rl.auto_open import panel_joint_arrival
    error=[.002]
    def solve(position,orientation,**kwargs):
        joints=torch.zeros(len(position),6,dtype=torch.float64);joints[:,0]=2.97
        return SimpleNamespace(arm_joint_positions=joints,
            position_error=torch.tensor([[error[0],0.,0.]],dtype=torch.float64).expand(len(position),-1))
    def fk(position,orientation,joints):
        return position,torch.eye(3,dtype=torch.float64)[None].expand(len(joints),-1,-1),None
    monkeypatch.setattr(pose_planning,'solve_pose_targets',solve)
    monkeypatch.setattr(panel_joint_arrival,'b2z1_gripper_pose_and_jacobian',fk)
    planner=SimpleNamespace(joint_limits=torch.tensor([[-3.,3.]]*6,dtype=torch.float64),
        arm_joint_ids=torch.arange(6),path_diagnostics=[])
    state=dict(arm_joint_control_mask=torch.tensor([True]),root_states=torch.tensor([[0.,0.,0.,1.,0.,0.,0.]]),dof_pos=torch.zeros(1,6))
    targets=torch.tensor([[[.5,0.,1.]]],dtype=torch.float64)
    bank=dict(targets=targets.clone(),quats=torch.tensor([[[1.,0.,0.,0.]]],dtype=torch.float64),geometry_valid=torch.tensor([[True]]))
    rows=torch.tensor([0]);original=torch.tensor([[False]])
    assert recover_joint_goals(planner,SimpleNamespace(),state,rows,bank,original).item()
    torch.testing.assert_close(bank['targets'],targets)
    fresh={k:v for k,v in bank.items()if not k.startswith('joint_arrival_')}
    assert recover_joint_goals(planner,SimpleNamespace(),state,rows,fresh,torch.tensor([[True]]),force=True).item()
    assert fresh['joint_arrival_mask'].item()
    error[0]=.006
    assert not recover_joint_goals(planner,SimpleNamespace(),state,rows,bank,original).item()


def test_certified_preparation_budget_is_bounded_and_visit_local():
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage=SimpleNamespace(MOVE_TO_PANEL_STANDOFF=1,APPROACH_HANDLE=2,SUCCESS=3,FAILURE=4,
        STOW_ARM_AND_CLOSE_GRIPPER=5,STOW_ARM_AFTER_PULL=6,STOW_ARM_AFTER_PUSH=7)
    fsm.stage=torch.ones(5,dtype=torch.long)
    fsm.stage_limits=torch.tensor([0,400,1000,0,0,500,500,500])
    fsm.stage_steps=torch.tensor([400,786,787,400,400])
    fsm.panel_joint_arrival_budget=torch.tensor([387,387,387,0,387])
    fsm.panel_joint_arrival_visit=torch.tensor([1,1,1,-1,1])
    fsm.stage_visit=torch.zeros(5,8,dtype=torch.int32);fsm.stage_visit[:,1]=torch.tensor([1,1,1,1,2])
    fsm.release_restore_path=SimpleNamespace(length=torch.zeros(5,dtype=torch.int32))
    fsm.release_restore_closure_delay=torch.zeros(5,dtype=torch.int32)
    failed=[]
    fsm.fail=lambda rows,code:failed.append((rows.tolist(),code))
    assert fsm.apply_timeouts().tolist()==[2,3,4]
    assert failed==[([2,3,4],101)]
