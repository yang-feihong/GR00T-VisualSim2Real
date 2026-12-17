from types import SimpleNamespace as NS
import pytest
import torch

from gr00t.rl.auto_open.handle_recovery import HandleCommandRecovery
from gr00t.rl.robot_control.motion_math import _axis_angle_quat, _quat_distance


def fixture(n=50):
    origin=torch.zeros(n,3,dtype=torch.float64)
    frame=torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64).repeat(n,1)
    env=NS(dt=.02,get_goal_reference_origin=lambda:origin,
        get_goal_reference_quat=lambda:frame,get_goal_center_offset_local=lambda:torch.zeros_like(origin))
    state=dict(ee_pos=torch.zeros(n,3,dtype=torch.float64),ee_orn=frame.clone())
    recovery=HandleCommandRecovery(n,'cpu')
    rows=torch.arange(n)
    p=torch.tensor([[.03,-.02,.04]],dtype=torch.float64).repeat(n,1)
    q=_axis_angle_quat(torch.tensor([[0.,1.,0.]],dtype=torch.float64).repeat(n,1),torch.full((n,),.3,dtype=torch.float64))
    recovery.begin(rows,p,q,env)
    return recovery,rows,env,state,origin,p,q


def test_recovery_is_continuous_in_all_six_dimensions_and_tracks_live_state():
    recovery,rows,env,state,origin,p,q=fixture()
    actual_p,actual_q=recovery.command(rows,state,env)
    torch.testing.assert_close(actual_p,p)
    torch.testing.assert_close(actual_q,q)
    previous_q=actual_q.clone()
    for k in range(160):
        if k==10:
            # Base rebound changes the goal frame; the old compensation target
            # would now be wrong. The measured target also moves after takeover.
            origin[:,0]+=.015
            state['ee_pos'][:,1]=.005
        before,_=recovery.reference(rows,env)
        actual_p,actual_q=recovery.command(rows,state,env)
        assert ((actual_p-before).norm(dim=-1)<=.03*.02+1e-10).all()
        assert (_quat_distance(actual_q,previous_q)<=.3*.02+1e-8).all()
        previous_q=actual_q.clone()
    assert ((actual_p-state['ee_pos']).norm(dim=-1)<.01).all()
    assert (_quat_distance(actual_q,state['ee_orn'])<.05).all()
    assert (actual_p[:,1]>0).all()  # Followed the new measured target.


def test_recovery_needs_both_pose_tolerances_and_continuous_held_streak():
    recovery,rows,env,state,origin,p,q=fixture(2)
    held=torch.ones(2,dtype=torch.bool)
    recovery.command(rows,state,env)
    state['ee_pos']=p.clone();state['ee_orn']=q.clone()
    for _ in range(9):
        assert not len(recovery.observe(rows,state,env,held)[0])
    held[1]=False
    assert recovery.observe(rows,state,env,held)[0].tolist()==[0]
    assert recovery.active.tolist()==[False,True]
    held[:]=True
    for _ in range(9):
        assert not len(recovery.observe(rows[1:],state,env,held[1:])[0])
    assert recovery.observe(rows[1:],state,env,held[1:])[0].tolist()==[1]


def test_pending_recovery_cannot_advance_on_an_already_released_latch():
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage=NS(PRESS_HANDLE=1);fsm.device='cpu'
    fsm.mask=lambda stage:torch.ones(1,dtype=torch.bool)
    fsm.handle_command_recovery=NS(active=torch.ones(1,dtype=torch.bool))
    # No latch/planned path data: these must not even be queried yet.
    assert not len(fsm.advance_press_handle({}))


def test_recovery_closes_dispatched_error_while_retaining_middleware_bias():
    recovery,rows,env,state,origin,p,q=fixture(1)
    bias=torch.tensor([[.02,0.,0.]],dtype=p.dtype)
    for _ in range(220):
        ref,_=recovery.reference(rows,env)
        state['ee_goal_cart_world']=ref+bias
        recovery.command(rows,state,env)
    ref,_=recovery.reference(rows,env)
    assert ((ref+bias-state['ee_pos']).norm(dim=-1)<1e-6).all()
    # The reference absorbs the accumulated command correction continuously;
    # copying measurement into it would leave an extra 2cm commanded push.
    torch.testing.assert_close(ref,-bias)


def test_downpress_is_built_only_after_live_frame_recovery_and_inherits_its_reference(monkeypatch):
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    recovery,rows,env,state,origin,p,q=fixture(1)
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_grasp_state',
        lambda *args:(torch.ones(1,dtype=torch.bool),None,None))
    fsm=TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.num_envs=1;fsm.device='cpu';fsm.env=env;fsm.Stage=NS(PRESS_HANDLE=1)
    fsm.mask=lambda stage:torch.ones(1,dtype=torch.bool)
    fsm.handle_command_recovery=recovery;fsm.stage_steps=torch.zeros(1,dtype=torch.long)
    fsm.record_acceptance=lambda *args,**kwargs:None
    fsm.hinge_idx=0;fsm.hinge_axis_sign=torch.ones(1);fsm.turn_target_hinge_angle=torch.ones(1)
    state['door_joint_position']=torch.zeros(1,3)
    state['door_latch_locked']=torch.ones(1,dtype=torch.bool)
    built=[]
    fsm.begin_handle_operation=lambda s,r,**kw:built.append((s['ee_reference_cart_world'][r].clone(),
                                                   s['ee_reference_orn_quat_world'][r].clone()))
    bias=torch.tensor([[.02,0.,0.]],dtype=p.dtype)
    for k in range(250):
        if k==10:origin[:,0]+=.015
        before,before_q=recovery.reference(rows,env)
        state['ee_goal_cart_world']=before+bias
        pp,qq=recovery.command(rows,state,env)
        state['ee_goal_cart_world']=pp+bias;state['ee_goal_orn_quat_world']=qq
        # A previous-frame annotation must not seed the next stage after the
        # live goal frame has moved. The handoff transports the carrier itself.
        state['ee_reference_cart_world']=p.clone()
        state['ee_reference_orn_quat_world']=q.clone()
        done=fsm.advance_handle_recovery(state)
        if len(done):
            expected,expected_q=recovery.reference(rows,env)
            torch.testing.assert_close(built[0][0],expected)
            torch.testing.assert_close(built[0][1],expected_q)
            assert (built[0][0]-state['ee_pos']).norm()>.01
            break
        assert not built
    assert len(built)==1


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('count', [1, 8, 50])
def test_recovery_publishes_to_real_float32_runtime_buffers(device, count):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA runtime publication')
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    origin = torch.tensor([[1160., -240., .5]], device=device).repeat(count, 1)
    identity = origin.new_tensor([1., 0., 0., 0.]).expand(count, -1).clone()
    env = NS(dt=.02, get_goal_reference_origin=lambda: origin,
        get_goal_reference_quat=lambda: identity,
        get_goal_center_offset_local=lambda: torch.zeros_like(origin),
        teleop_raw_commands=origin.new_zeros(count, 3),
        teleop_raw_ee_goal_cart=origin.new_zeros(count, 3),
        teleop_raw_ee_goal_orn_delta_rpy=origin.new_zeros(count, 3),
        gripper_pos_targets=origin.new_full((count, 1), -1.04719755),
        teleop_world_ee_goal_orn_quat=identity.clone(),
        teleop_world_ee_goal_orn_quat_enabled=torch.zeros(count, device=device, dtype=torch.bool),
        teleop_arm_joint_pos_targets=origin.new_zeros(count, 6),
        teleop_arm_joint_control_mask=torch.zeros(count, device=device, dtype=torch.bool))
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage = NS(PRESS_HANDLE=6); fsm.device = device; fsm.env = env
    fsm.stage = torch.zeros(count, device=device, dtype=torch.long)
    rows = torch.tensor(sorted({0, count//2, count-1}), device=device)
    fsm.stage[rows] = 6
    fsm.mask = lambda stage: fsm.stage == stage
    fsm.arm_induced_pitch = origin.new_zeros(count)
    fsm.q_closed = origin.new_full((count,), -1.04719755)
    fsm._base_hold_command = lambda *args: None
    fsm.handle_command_recovery = HandleCommandRecovery(count, device)
    p = origin[rows].double() + origin.new_tensor([.03, -.02, .04]).double()
    axis = origin.new_tensor([0., 1., 0.]).double().expand(len(rows), -1)
    q = _axis_angle_quat(axis, axis.new_full((len(rows),), .3))
    fsm.handle_command_recovery.begin(rows, p, q, env)
    state = dict(ee_pos=origin.clone(), ee_orn=identity.clone())
    buffers = TensorCommandBuffers.from_env(env)
    # Exercise command_press_handle -> arm_pose_target -> real indexed buffer
    # publication. A mocked target sink would miss float64/float32 failures.
    fsm.command_press_handle(state, buffers)
    assert buffers.ee_cart.dtype == buffers.ee_quat.dtype == torch.float32
    torch.testing.assert_close(buffers.ee_cart[rows], p.float()-origin[rows])
    torch.testing.assert_close(buffers.ee_quat[rows], q.float())
    assert buffers.ee_quat_enabled[rows].all()
    assert not buffers.ee_quat_enabled[fsm.stage != 6].any()
    buffers.flush(env)
    torch.testing.assert_close(env.gripper_pos_targets[:, 0], fsm.q_closed)
    previous_p, previous_q = buffers.ee_cart.clone(), buffers.ee_quat.clone()
    fsm.command_press_handle(state, buffers)
    assert ((buffers.ee_cart[rows]-previous_p[rows]).norm(dim=-1) <= .0006+.00013).all()
    assert (_quat_distance(buffers.ee_quat[rows], previous_q[rows]) <= .006+1e-4).all()
    torch.testing.assert_close(buffers.ee_cart[fsm.stage != 6], previous_p[fsm.stage != 6])
