"""Cartesian references survive stage changes; joint control invalidates history."""
from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
from gr00t.rl.robot_control.execution import TensorCommandBuffers
from gr00t.rl.tests.test_pick_tensor_fsm import batch


def test_only_joint_control_allows_measurement_to_initialize_reference(monkeypatch):
    env,controllers,state=batch(monkeypatch,count=2)
    fsm=TensorPickFSM(env,controllers);rows=fsm.rows
    buffers=TensorCommandBuffers.from_env(env)
    command=state['ee_pos']+torch.tensor([.02,-.03,-.024055])
    orientation=state['ee_orn'].clone();orientation[:,0]+=.03
    orientation/=orientation.norm(dim=-1,keepdim=True)
    fsm.prepare_cartesian_feedback(state)
    fsm.arm_pose_target(rows,command,orientation,buffers)
    for stage in fsm.Stage:
        # Changing task stage alone never invalidates a Cartesian command.
        fsm.stage.fill_(int(stage))
        p,q=fsm.ee_path_start(state,rows)
        torch.testing.assert_close(p,command)
        torch.testing.assert_close(q,orientation)
    fsm.arm_joint_target(rows[:1],state['dof_pos'][:1,:6],buffers)
    p,q=fsm.ee_path_start(state,rows)
    torch.testing.assert_close(p[0],state['ee_pos'][0])
    torch.testing.assert_close(q[0],state['ee_orn'][0])
    torch.testing.assert_close(p[1],command[1])
    # On returning to EE, history is established by the first dispatched pose.
    fsm.arm_pose_target(rows,p,q,buffers)
    previous=p.clone();state['ee_pos']+=.1
    torch.testing.assert_close(fsm.ee_path_start(state,rows)[0],previous)


@pytest.mark.parametrize('joint_mode',[False,True])
def test_opening_hold_and_insertion_share_the_mode_appropriate_start(monkeypatch,joint_mode):
    from gr00t.rl.tests.test_pick_tensor_fsm import mock_insertion_geometry
    env,controllers,state=batch(monkeypatch,count=2)
    for controller in controllers:controller.object_support_points=torch.zeros(8,3)
    fsm=TensorPickFSM(env,controllers);planner=TensorPickPlanningCoordinator(controllers)
    mock_insertion_geometry(monkeypatch,planner)
    fsm.stage.fill_(int(fsm.Stage.AXIAL_INSERT))
    command=state['ee_pos']+torch.tensor([.01,-.02,-.024055])
    fsm.remember_world_command(fsm.rows,command,state['ee_orn'])
    if joint_mode:
        fsm.arm_joint_target(fsm.rows,state['dof_pos'][:,:6],TensorCommandBuffers.from_env(env))
    expected=state['ee_pos'].clone() if joint_mode else command
    planner.begin_axial_insert(fsm,state,fsm.rows)
    torch.testing.assert_close(fsm.arm_path.current(fsm.rows,advance=False)[0],expected)
    state['ee_pos']+=.04  # Neither opening drift nor tracking lag redefines the line.
    planner.plan_axial_insert(fsm,state,fsm.rows)
    torch.testing.assert_close(fsm.arm_path.current(fsm.rows,advance=False)[0],expected)


def test_native_hold_keeps_submillimeter_reference_at_large_world_coordinates(monkeypatch):
    env,controllers,state=batch(monkeypatch,count=1)
    fsm=TensorPickFSM(env,controllers);fsm.basket=SimpleNamespace()
    fsm.stage.fill_(int(fsm.Stage.AXIAL_INSERT))
    env.get_goal_reference_origin=lambda:torch.tensor([[1854.,384.,0.]])
    native=torch.tensor([[.0123456,-.0234567,.4101234]])
    fsm.last_ee_native_position[:]=native+.007
    fsm.last_ee_physical_native[:]=native
    fsm.last_ee_native_orientation[:]=state['ee_orn']
    fsm.last_ee_native_following[:]=True;fsm.ee_command_valid[:]=True
    fsm.hold_ee_target(state,fsm.rows)
    assert torch.equal(fsm.arm_path.positions[:,0],native)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_gaze_candidates_start_at_inherited_pose_before_validation(device):
    from gr00t.rl.pick.gaze import natural_gaze_candidates
    from gr00t.rl.tests.test_pick_batched_gaze import inputs
    roots,joints,target,limits=inputs(device)
    times=roots.new_tensor([[0.,.3,1.5,1.6,2.]]).expand(3,-1)
    offsets=roots.new_zeros(3,3)
    baseline=natural_gaze_candidates(roots,joints,target,limits,.1,offsets,sample_times=times)
    start=roots[:,0,:3]+roots.new_tensor([.3,-.02,.35])
    orientation=roots.new_tensor([[1.,0,0,0]]).expand(3,-1)
    p,q,*_=natural_gaze_candidates(roots,joints,target,limits,.1,offsets,sample_times=times,
                                  start_position=start,start_orientation=orientation)
    candidates=p.shape[0]//3
    expected=start[:,None].expand(-1,candidates,-1).reshape(-1,3)
    torch.testing.assert_close(p[:,0],expected,atol=2e-6,rtol=0)
    expected_q=orientation[:,None].expand(-1,candidates,-1).reshape(-1,4)
    assert ((q[:,0]*expected_q).sum(-1).abs()>1-1e-6).all()
    # The smooth inherited prefix rejoins the original screened trajectory.
    torch.testing.assert_close(p[:,2:],baseline[0][:,2:])
    assert ((q[:,2:]*baseline[1][:,2:]).sum(-1).abs()>1-1e-6).all()


def test_station_hold_cannot_reuse_invalid_joint_mode_pose_history(monkeypatch):
    env,controllers,state=batch(monkeypatch,count=1)
    fsm=TensorPickFSM(env,controllers)
    fsm.stage.fill_(int(fsm.Stage.APPROACH_OBJECT))
    fsm.hold_xy[:]=0;fsm.hold_yaw[:]=0
    state['root_states'][:,:2]=0
    state['root_states'][:,3:7]=torch.tensor([[1.,0,0,0]])
    fsm.base_path.install(fsm.rows,torch.zeros(1,3),torch.zeros(1,1,3),env.dt)
    fsm.remember_world_command(fsm.rows,state['ee_pos']+.1,state['ee_orn'])
    buffers=TensorCommandBuffers.from_env(env)
    fsm.arm_joint_target(fsm.rows,state['dof_pos'][:,:6],buffers)
    fsm.command(state,buffers)
    torch.testing.assert_close(fsm.last_ee_command_world,state['ee_pos'])
    torch.testing.assert_close(fsm.last_ee_command_orientation,state['ee_orn'])
    assert fsm.ee_command_valid.all()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('gaps,expected', [
    ([-.4, -.2, .01, .1, .1], True),
    ([-.4, -.2, -.01, .1, .1], False),  # existing 1 s deadline
    ([-.4, .01, -.01, .1, .1], False),  # separation cannot renew exemption
])
def test_gaze_real_start_departure_uses_shared_clock(device, gaps, expected):
    from gr00t.rl.pick.gaze import _gaze_departure_checks
    p = torch.zeros(1, 1, 5, 3, device=device)
    p[..., 2] = torch.tensor(gaps, device=device)
    active = torch.ones(1, 1, 5, device=device, dtype=torch.bool)
    clearance = torch.full((1, 1, 5), .1, device=device)
    times = torch.tensor([[0., .5, 1., 1.5, 2.]], device=device)
    target = torch.zeros(1, 3, device=device)
    assert _gaze_departure_checks(p, clearance, target, active, times,
                                  inherited=True).item() == expected
    assert not _gaze_departure_checks(p, clearance, target, active, times,
                                      inherited=False).item()


def test_closing_preserves_command_without_reusing_correction_as_physical_goal(monkeypatch):
    env, controls, state = batch(monkeypatch, count=1)
    fsm = TensorPickFSM(env, controls); rows=fsm.rows
    fsm.stage.fill_(int(fsm.Stage.AXIAL_INSERT))
    physical = state['ee_pos'].clone(); physical[:, 2] = .11
    state['ee_pos'][:] = physical
    q = state['ee_orn']
    fsm.arm_path.install_tensor(rows, physical[:, None], q[:, None], torch.ones(1, dtype=torch.long))
    buffers = TensorCommandBuffers.from_env(env)
    correction = physical.new_tensor([[0., 0., -.048]])
    fsm.prepare_cartesian_feedback(state)
    fsm.arm_trajectory(rows, fsm.arm_path, buffers, advance=False)
    fsm.motion_feedback.offset[rows] = correction
    fsm.motion_feedback.integral[rows] = correction
    fsm.arm_trajectory(rows, fsm.arm_path, buffers, advance=False)
    previous = fsm.last_ee_command_world.clone()
    fsm.hold_ee_target(state, rows)
    fsm.closing_reference_native[rows] = fsm.hold_physical_native[rows]
    held, _ = fsm.arm_path.native_current(rows, advance=False)
    fsm.closing_inherited_offset[rows] = held - fsm.closing_reference_native[rows]
    fsm.restart_motion_observation(rows)
    fsm.transition(rows, fsm.Stage.GRASP_OBJECT)
    fsm.closing_hulls=torch.zeros(1, 1, 3);fsm.closing_hull_mask=torch.ones(1, 1,dtype=torch.bool)
    monkeypatch.setattr(fsm.closing_feedback,'update',lambda *a,**kw:(torch.zeros(1,3),None))
    for tick in range(100):
        fsm.stage_steps[:] = tick
        fsm.command(state,buffers)
        torch.testing.assert_close(fsm.last_ee_command_world,previous)
        torch.testing.assert_close(fsm.physical_path_start(state,rows),physical)
    # Only the joint-to-EE boundary permits measurement initialization.
    fsm.arm_joint_target(rows,state['dof_pos'][:,:6],buffers)
    state['ee_pos'][:,2] += .03
    torch.testing.assert_close(fsm.physical_path_start(state,rows),state['ee_pos'])
