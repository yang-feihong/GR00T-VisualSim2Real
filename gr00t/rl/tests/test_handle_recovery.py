"""Articulation recovery must never retract legitimate finite joint lead."""
from types import SimpleNamespace as NS
import pytest
import torch

from gr00t.rl.auto_open.handle_recovery import (
    HandleCommandRecovery, handle_geometry, project_handle_pose, rotation_vector,
)
from gr00t.rl.robot_control.motion_math import (
    _axis_angle_quat, _quat_conjugate, _quat_multiply, _quat_rotate,
)


def system(n=3, device='cpu', unlocked=False, tiled=False):
    from gr00t.rl.tests.test_handle_lock_routing import fixture
    f, s = fixture(device, n=n)
    # An arbitrary legal grasp, not the initialization grasp/zero wrist.
    base = torch.tensor([1160., -960., 0.] if tiled else [0., 0., 0.],
                        dtype=torch.float64, device=device).expand(n, -1).clone()
    s['door_body_state_w'] = s['door_body_state_w'].double()
    s['door_body_state_w'][:, 0, 3:7] = _axis_angle_quat(
        base.new_tensor([0., 0., 1.]).expand(n, -1), base.new_full((n,), .43))
    s['door_body_state_w'][:, 1, :3] = base + base.new_tensor([0., .3, 1.])
    f.hinge_world = base + base.new_tensor([-.5, -.2, 0.])
    s['ee_pos'] = base + base.new_tensor([.035, .215, 1.015])
    s['ee_orn'] = _axis_angle_quat(base.new_tensor([.2, .9, .3]).expand(n, -1),
                                 base.new_full((n,), .7))
    s['door_latch_locked'][:] = not unlocked
    origin = base.clone()
    identity = base.new_tensor([1., 0., 0., 0.]).expand(n, -1).clone()
    f.env = NS(dt=.02, get_goal_reference_origin=lambda: origin,
        get_goal_reference_quat=lambda: identity,
        get_goal_center_offset_local=lambda: torch.zeros_like(origin))
    rows = torch.arange(n, device=device)
    return f, s, rows, origin


def orbit(f, s, rows, theta, phi):
    # Independent direct composition of the two physical finite rotations.
    axle, axis, hinge, _ = handle_geometry(f, s, rows)
    a = _axis_angle_quat(axis, axis.new_full((len(rows),), theta))
    b = _axis_angle_quat(axis.new_tensor([0., 0., 1.]).expand_as(axis),
                         axis.new_full((len(rows),), phi))
    p = axle + _quat_rotate(a, s['ee_pos'][rows]-axle)
    p = hinge + _quat_rotate(b, p-hinge)
    q = _quat_multiply(b, _quat_multiply(a, s['ee_orn'][rows]))
    return p, q


def start(f, s, rows, p, q, stage=None):
    recovery = HandleCommandRecovery(f.num_envs, f.device)
    recovery.begin(rows, p, q, f.env, int(stage or f.Stage.PRESS_HANDLE))
    f.handle_command_recovery = recovery
    s['ee_goal_cart_world'] = s['ee_pos'].clone()
    s['ee_goal_orn_quat_world'] = s['ee_orn'].clone()
    s['ee_goal_cart_world'][rows] = p
    s['ee_goal_orn_quat_world'][rows] = q
    return recovery


def dispatch(recovery, f, s, rows, bias=None):
    p, q = recovery.command(rows, s, f)
    s['ee_goal_cart_world'][rows] = p if bias is None else p+bias
    s['ee_goal_orn_quat_world'][rows] = q
    return p, q


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('unlocked,theta,phi', [
    (False, .65, 0.), (False, -.4, 0.),
    (True, .65, -.45), (True, -.35, .55), (True, 0., .8),
])
def test_finite_coupled_lead_is_preserved_exactly(device, unlocked, theta, phi):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    f, s, _, _ = system(8, device, unlocked, tiled=True)
    rows = torch.tensor([6, 1, 4], device=device)
    p, q = orbit(f, s, rows, theta, phi)
    pp, qq, angles = project_handle_pose(p, q, s['ee_pos'][rows], s['ee_orn'][rows],
                                        *handle_geometry(f, s, rows))
    torch.testing.assert_close(pp, p, atol=1e-9, rtol=0)
    assert rotation_vector(_quat_multiply(qq, _quat_conjugate(q))).norm(dim=-1).max() < 1e-9
    torch.testing.assert_close(angles, angles.new_tensor([theta, phi]).expand_as(angles), atol=1e-9, rtol=0)
    assert (p-s['ee_pos'][rows]).norm(dim=-1).min() > .02
    recovery = start(f, s, rows, p, q)
    for _ in range(12):
        moved, turned = dispatch(recovery, f, s, rows)
        torch.testing.assert_close(moved, p, atol=1e-9, rtol=0)
        assert rotation_vector(_quat_multiply(turned, _quat_conjugate(q))).norm(dim=-1).max() < 1e-9
    # A large supported tracking error cannot block completion either.
    for _ in range(9):
        assert not len(recovery.observe(rows, s, f, torch.ones_like(rows, dtype=torch.bool))[0])
    assert recovery.observe(rows, s, f, torch.ones_like(rows, dtype=torch.bool))[0].tolist() == rows.tolist()
    assert not recovery.active.any()


def test_retracts_axial_drift_but_not_handle_press_lead_or_middleware_bias():
    f, s, rows, _ = system(unlocked=False)
    p, q = orbit(f, s, rows, .5, 0.)
    _, axis, _, _ = handle_geometry(f, s, rows)
    bias = .012*axis
    recovery = start(f, s, rows, p+.035*axis-bias, q)
    s['ee_goal_cart_world'][rows] += bias
    inherited, _ = recovery.reference(rows, f.env)
    first, _ = dispatch(recovery, f, s, rows, bias)
    torch.testing.assert_close(first, inherited, rtol=0, atol=1e-12)
    previous = first
    for _ in range(100):
        moved, turned = dispatch(recovery, f, s, rows, bias)
        assert (moved-previous).norm(dim=-1).max() <= .0006+1e-10
        previous = moved
    torch.testing.assert_close(moved+bias, p, atol=1e-8, rtol=0)
    torch.testing.assert_close(moved, p-bias, atol=1e-8, rtol=0)
    assert rotation_vector(_quat_multiply(turned, _quat_conjugate(q))).norm(dim=-1).max() < 1e-9
    assert (moved+bias-s['ee_pos']).norm(dim=-1).min() > .03


@pytest.mark.parametrize('unlocked', [False, True])
def test_recovers_mixed_constrained_pose_error_and_tracks_changed_measured_orbit(unlocked):
    f, s, rows, _ = system(unlocked=unlocked)
    p, q = orbit(f, s, rows, .3, .2 if unlocked else 0.)
    drift = p.new_tensor([.02, -.03, .04])
    tilt = _axis_angle_quat(p.new_tensor([0., 1., 0.]).expand(len(rows), -1), p.new_full((len(rows),), .3))
    recovery = start(f, s, rows, p+drift, _quat_multiply(tilt, q))
    previous_p, previous_q = recovery.reference(rows, f.env)
    for tick in range(200):
        if tick == 20:
            # The actual grasp/door can move during recovery. Only the
            # constrained residual is updated; there is no measured EE waypoint.
            s['ee_pos'][:, 2] += .005
        pp, qq = dispatch(recovery, f, s, rows)
        assert (pp-previous_p).norm(dim=-1).max() <= .0006+1e-10
        assert rotation_vector(_quat_multiply(qq, _quat_conjugate(previous_q))).norm(dim=-1).max() <= .006+1e-10
        previous_p, previous_q = pp, qq
    dp, dq = recovery.residual(rows, s, f)
    assert dp.norm(dim=-1).max() < 1e-7
    assert dq.norm(dim=-1).max() < 1e-7
    assert (pp-s['ee_pos']).norm(dim=-1).min() > .01


def test_lock_state_changes_dimension_without_retracting_other_rows():
    f, s, rows, _ = system(unlocked=True)
    p, q = orbit(f, s, rows, .25, .3)
    s['door_latch_locked'][0] = True
    recovery = start(f, s, rows, p, q)
    dispatch(recovery, f, s, rows)
    dp, dq = recovery.residual(rows, s, f)
    assert dp[0].norm()+dq[0].norm() > .05
    assert (dp[1:].norm(dim=-1)+dq[1:].norm(dim=-1)).max() < 1e-9
    # Unlocking expands the same recovery to the second legitimate DOF.
    s['door_latch_locked'][0] = False
    dp, dq = recovery.residual(rows, s, f)
    assert (dp.norm(dim=-1)+dq.norm(dim=-1)).max() < 1e-9


@pytest.mark.parametrize('stage', ['PRESS_HANDLE', 'OPEN_DOOR_WITH_HANDLE', 'RESET_HANDLE'])
def test_three_takeover_entries_defer_paths_until_shared_recovery_completes(monkeypatch, stage):
    f, s, rows, _ = system(unlocked=stage != 'PRESS_HANDLE')
    f.release_return_steps = torch.full((3,), 60, dtype=torch.int32)
    f.reset_handle_command_complete = torch.zeros(3, dtype=torch.bool)
    p, q = orbit(f, s, rows, .2, .1 if stage != 'PRESS_HANDLE' else 0.)
    s['ee_goal_cart_world'] = p.clone(); s['ee_goal_orn_quat_world'] = q.clone()
    s['ee_reference_cart_world'] = p.clone(); s['ee_reference_orn_quat_world'] = q.clone()
    s['ee_reference_valid'][:] = True
    if stage == 'RESET_HANDLE': f.begin_reset_handle(s, rows, recover=True)
    else: f.begin_handle_operation(s, rows)
    recovery = f.handle_command_recovery
    assert recovery.active.all()
    assert (f.stage == int(getattr(f.Stage, stage))).all()
    assert not f.turn_path.length.any()
    # No phase acceptance may bypass constrained recovery.
    assert not len(getattr(f, 'advance_'+stage.lower())(s))
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_grasp_state',
        lambda f,s,r: (torch.full((len(r),), stage != 'RESET_HANDLE', dtype=torch.bool), None, None))
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_cleanup_state',
        lambda f,s,r: (torch.ones(len(r), dtype=torch.bool), torch.zeros(len(r), dtype=torch.bool)))
    dispatch(recovery, f, s, rows)
    for _ in range(9): assert not len(f.advance_handle_recovery(s))
    assert f.advance_handle_recovery(s).tolist() == rows.tolist()
    assert not recovery.active.any()
    assert (f.turn_path.length > 0).all()
    torch.testing.assert_close(f.turn_path.positions[rows, 0].double(), p, rtol=1e-6, atol=1e-6)
    assert rotation_vector(_quat_multiply(f.turn_path.orientations[rows, 0].double(), _quat_conjugate(q))).norm(dim=-1).max() < 1e-6


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('count', [1, 8, 50])
@pytest.mark.parametrize('stage', ['PRESS_HANDLE', 'OPEN_DOOR_WITH_HANDLE', 'RESET_HANDLE'])
def test_all_recoveries_publish_to_real_runtime_buffers(device, count, stage):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    f, s, _, origin = system(count, device, unlocked=stage != 'PRESS_HANDLE', tiled=True)
    rows = torch.tensor(sorted({0, count//2, count-1}), device=device)
    f.stage[:] = 0; f.stage[rows] = int(getattr(f.Stage, stage))
    f.arm_induced_pitch = torch.zeros(count, device=device)
    f.q_closed = torch.zeros(count, device=device)
    f._base_hold_command = lambda *args: None
    identity = origin.new_tensor([1.,0.,0.,0.]).expand(count,-1).float().clone()
    f.env.teleop_raw_commands = torch.zeros(count, 3, device=device)
    f.env.teleop_raw_ee_goal_cart = torch.zeros(count, 3, device=device)
    f.env.teleop_raw_ee_goal_orn_delta_rpy = torch.zeros(count, 3, device=device)
    f.env.gripper_pos_targets = torch.zeros(count, 1, device=device)
    f.env.teleop_world_ee_goal_orn_quat = identity
    f.env.teleop_world_ee_goal_orn_quat_enabled = torch.zeros(count, device=device, dtype=torch.bool)
    f.env.teleop_arm_joint_pos_targets = torch.zeros(count, 6, device=device)
    f.env.teleop_arm_joint_control_mask = torch.zeros(count, device=device, dtype=torch.bool)
    p, q = orbit(f, s, rows, .3, .1 if stage != 'PRESS_HANDLE' else 0.)
    start(f, s, rows, p, q, getattr(f.Stage, stage))
    buffers = TensorCommandBuffers.from_env(f.env)
    getattr(f, 'command_'+stage.lower())(s, buffers)
    assert buffers.ee_cart.dtype == buffers.ee_quat.dtype == torch.float32
    torch.testing.assert_close(buffers.ee_cart[rows], (p-origin[rows]).float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(buffers.ee_quat[rows], q.float(), atol=1e-6, rtol=1e-6)
    assert buffers.ee_quat_enabled[rows].all()
    assert not buffers.ee_quat_enabled[f.stage == 0].any()
    buffers.flush(f.env)


@pytest.mark.parametrize('unlocked', [False, True])
def test_local_projection_has_exactly_five_or_four_constrained_directions(unlocked):
    f,s,rows,_ = system(6, unlocked=unlocked)
    axle,axis,hinge,_ = handle_geometry(f,s,rows)
    epsilon=1e-6
    basis=torch.eye(6,dtype=torch.float64)
    p=s['ee_pos']+epsilon*basis[:,:3]
    delta=basis[:,3:]*(epsilon/.1)
    angle=delta.norm(dim=-1)
    q=_quat_multiply(_axis_angle_quat(delta,angle),s['ee_orn'])
    pp,qq,_=project_handle_pose(p,q,s['ee_pos'],s['ee_orn'],axle,axis,hinge,
                                ~s['door_latch_locked'])
    projected=torch.cat((pp-s['ee_pos'],.1*rotation_vector(
        _quat_multiply(qq,_quat_conjugate(s['ee_orn'])))),-1).T/epsilon
    a=axis[0];z=a.new_tensor([0.,0.,1.]);ee=s['ee_pos'][0]
    handle=torch.cat((torch.cross(a,ee-axle[0],dim=-1),.1*a))
    door=torch.cat((torch.cross(z,ee-hinge[0],dim=-1),.1*z))
    jacobian=torch.stack((handle,door),-1) if unlocked else handle[:,None]
    expected=jacobian@torch.linalg.pinv(jacobian)
    torch.testing.assert_close(projected,expected,atol=8e-6,rtol=0)
    normal=torch.eye(6,dtype=torch.float64)-projected
    assert int((torch.linalg.svdvals(normal)>.5).sum()) == (4 if unlocked else 5)


@pytest.mark.parametrize('motion', ['press','open','reset'])
@pytest.mark.parametrize('sign', [1.,-1.])
def test_operation_after_recovery_keeps_joint_phase_and_coupled_endpoint(motion,sign):
    from gr00t.rl.auto_open.pregrasp_reachability import PRESS_HANDLE_TARGET_ANGLE_RAD
    f,s,rows,_=system(unlocked=motion!='press')
    f.hinge_axis_sign[:]=sign
    s['door_joint_position'][:,f.handle_joint_idx]=.3
    s['door_joint_position'][:,f.hinge_idx]=.04
    theta_lead=.2
    phi_lead=sign*.03 if motion!='press' else 0.
    p,q=orbit(f,s,rows,theta_lead,phi_lead)
    s['ee_reference_cart_world']=p.clone();s['ee_reference_orn_quat_world']=q.clone()
    s['ee_goal_cart_world']=p.clone();s['ee_goal_orn_quat_world']=q.clone()
    if motion=='press':
        f.begin_handle_operation(s,rows,recover=False)
        expected_p,expected_q=orbit(f,s,rows,
            max(.3+theta_lead,PRESS_HANDLE_TARGET_ANGLE_RAD)-.3,0.)
    elif motion=='open':
        f.begin_handle_operation(s,rows,recover=False)
        expected_p,expected_q=orbit(f,s,rows,theta_lead,sign*(.16-.04))
    else:
        f.release_return_steps=torch.full((3,),60,dtype=torch.int32)
        f.reset_handle_command_complete=torch.zeros(3,dtype=torch.bool)
        f.begin_reset_handle(s,rows)
        expected_p,expected_q=orbit(f,s,rows,-.3,phi_lead)
    last=f.turn_path.length[rows].long()-1
    torch.testing.assert_close(f.turn_path.positions[rows,last].double(),expected_p,atol=3e-7,rtol=0)
    error=rotation_vector(_quat_multiply(f.turn_path.orientations[rows,last].double(),_quat_conjugate(expected_q)))
    assert error.norm(dim=-1).max()<3e-7
    torch.testing.assert_close(f.turn_path.positions[rows,0].double(),p,atol=1e-7,rtol=0)
    # Position and orientation must describe the SAME rigid orbit at every
    # sample, not merely happen to meet compatible endpoints.
    positions=f.turn_path.positions[rows].double()
    quaternions=f.turn_path.orientations[rows].double()
    count=int(f.turn_path.length[0])
    positions=positions[:,:count];quaternions=quaternions[:,:count]
    if motion=='open':
        pivot=f.hinge_world[rows]
    else:
        axle,_,hinge,_=handle_geometry(f,s,rows)
        door=_axis_angle_quat(axle.new_tensor([0.,0.,1.]).expand_as(axle),
                              axle.new_full((len(rows),),phi_lead))
        pivot=hinge+_quat_rotate(door,axle-hinge)
    relative=_quat_multiply(quaternions,_quat_conjugate(quaternions[:,0])[:,None])
    offset=(positions[:,0]-pivot)[:,None].expand(-1,count,-1)
    predicted=pivot[:,None]+_quat_rotate(relative.reshape(-1,4),offset.reshape(-1,3)).reshape(len(rows),count,3)
    torch.testing.assert_close(positions,predicted,atol=3e-7,rtol=0)


def test_completion_requires_engagement_streak_and_first_command():
    f,s,rows,_=system(2,unlocked=True)
    p,q=orbit(f,s,rows,.4,.2)
    recovery=start(f,s,rows,p,q)
    engaged=torch.ones(2,dtype=torch.bool)
    for _ in range(10): assert not len(recovery.observe(rows,s,f,engaged)[0])
    dispatch(recovery,f,s,rows)
    for _ in range(9): assert not len(recovery.observe(rows,s,f,engaged)[0])
    engaged[1]=False
    assert recovery.observe(rows,s,f,engaged)[0].tolist()==[0]
    assert recovery.active.tolist()==[False,True]
    engaged[:]=True
    for _ in range(9): assert not len(recovery.observe(rows[1:],s,f,engaged[1:])[0])
    assert recovery.observe(rows[1:],s,f,engaged[1:])[0].tolist()==[1]


def test_pending_recovery_is_not_submitted_as_an_empty_ik_path():
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
    f,s,rows,_=system()
    f.begin_handle_operation(s,rows)
    assert f.handle_command_recovery.active.all()
    assert not f.turn_path.length.any()
    # No inverse engine or diagnostic sink: neither may be called until the
    # actual operation path is built at the recovery handoff.
    planner=TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.plan_pose_path(f,s,rows)


def test_frame_transport_handoff_never_uses_a_stale_world_annotation(monkeypatch):
    f,s,rows,origin=system(1)
    p,q=orbit(f,s,rows,.35,0.)
    recovery=start(f,s,rows,p,q)
    s['ee_reference_cart_world']=p.clone()
    s['ee_reference_orn_quat_world']=q.clone()
    s['ee_reference_valid'][:]=True
    f.stage[:]=int(f.Stage.PRESS_HANDLE)
    origin[:,0]+=.01
    # Real feedback and the carried command move together; the old world
    # annotation intentionally does not. Recover/handoff in the LIVE frame.
    s['ee_pos'][:,0]+=.01
    s['door_body_state_w'][:,:,:3]+=s['ee_pos'].new_tensor([.01,0.,0.])
    f.hinge_world[:,0]+=.01
    expected,_=recovery.reference(rows,f.env)
    s['ee_goal_cart_world']=expected.clone()
    dispatch(recovery,f,s,rows)
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_grasp_state',
        lambda f,s,r:(torch.ones(len(r),dtype=torch.bool),None,None))
    for _ in range(9): assert not len(f.advance_handle_recovery(s))
    assert f.advance_handle_recovery(s).tolist()==[0]
    torch.testing.assert_close(f.turn_path.positions[:,0].double(),expected,atol=1e-7,rtol=0)
    assert (expected-p).norm()>.009


def test_takeover_does_not_log_phantom_plans_for_pending_recovery_rows():
    from gr00t.rl.auto_open.dagger_takeover import PushTakeover
    f,s,rows,_=system()
    f.begin_handle_operation(s,rows)
    calls=[]
    planner=NS(execute_plan=lambda method,fsm,state,selected:calls.append((method,selected.tolist())))
    task=PushTakeover([],0.,0.,lambda *args:None)
    task._plan(planner,'plan_pose_path',f,s,rows)
    assert not calls
    f.handle_command_recovery.active[1]=False
    task._plan(planner,'plan_pose_path',f,s,rows)
    assert calls==[('plan_pose_path',[1])]
    task._plan(planner,'plan_grasp',f,s,rows)
    assert calls[-1]==('plan_grasp',[0,1,2])


def test_locked_takeover_grasp_uses_shared_recovery_without_relaxing_other_entries(monkeypatch):
    f,s,rows,_=system(n=3,unlocked=False)
    p,q=orbit(f,s,rows,.2,0.)
    s['ee_goal_cart_world']=p.clone();s['ee_goal_orn_quat_world']=q.clone()
    s['ee_reference_cart_world']=p.clone();s['ee_reference_orn_quat_world']=q.clone()
    s['ee_reference_valid'][:]=True
    f.dagger_locked_press_recovery=torch.tensor([True,False,True])
    f.begin_handle_operation(s,rows)
    recovery=f.handle_command_recovery
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_grasp_state',
        lambda f,s,r:(torch.zeros(len(r),dtype=torch.bool),None,None))
    monkeypatch.setattr('gr00t.rl.auto_open.joint_grasp_execution.handle_cleanup_state',
        lambda f,s,r:(torch.ones(len(r),dtype=torch.bool),torch.zeros(len(r),dtype=torch.bool)))
    monkeypatch.setattr('gr00t.rl.auto_open.handle_constraints.fingertip_axis_coverage',
        lambda f,s,r:(r==2,None))
    # Even a valid A grasp cannot skip the first command or ten-frame recovery.
    for _ in range(10):assert not len(f.advance_handle_recovery(s))
    dispatch(recovery,f,s,rows)
    for _ in range(9):assert not len(f.advance_handle_recovery(s))
    assert f.advance_handle_recovery(s).tolist()==[0]
    assert recovery.active.tolist()==[False,True,True]
    assert f.dagger_locked_press_recovery.tolist()==[False,False,True]
    assert (f.turn_path.length>0).tolist()==[True,False,False]
