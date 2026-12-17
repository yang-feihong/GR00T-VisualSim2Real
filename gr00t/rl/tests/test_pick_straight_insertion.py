from types import SimpleNamespace as NS
import math
import pytest
import torch

from gr00t.rl.robot_control.precision import planning_tensor
from gr00t.rl.pick import straight_insertion as line
from gr00t.rl.robot_control.cartesian_motion import CartesianMotionFeedback
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

@pytest.fixture(params=['cpu','cuda'])
def device(request):
    return request.param


def simple_geometry(monkeypatch,device):
    fixed=torch.tensor([[.1,0,-.01],[.09,0,-.01]],device=device)
    moving=torch.tensor([[.06,0,.03],[.05,0,.03]],device=device)
    monkeypatch.setattr(line,'finger_surfaces',lambda *a:(fixed,moving))
    def distance(target,pos,q,axis):
        return .23-(pos*axis).sum(-1)-.03
    monkeypatch.setattr(line,'root_axial_clearance',distance)


def state(device,top=False,count=1):
    q=torch.tensor([[1.,0,0,0]],device=device).expand(count,-1).clone()
    if top:q[:]=q.new_tensor([2**-.5,0,2**-.5,0])
    axis=_quat_rotate(q,q.new_tensor([1,0,0]))
    start=torch.zeros(count,3,device=device)
    obj=torch.zeros(count,13,device=device);obj[:,:3]=axis*.25;obj[:,3]=1
    p=torch.cartesian_prod(*[torch.tensor([-.02,.02],device=device)]*3)[None].expand(count,-1,-1)
    s=dict(ee_pos=start,ee_orn=q,object_state=obj,support_z=torch.full((count,),-1.,device=device),insertion_axis_world=axis)
    return s,p,torch.ones(p.shape[:2],device=device,dtype=torch.bool)


@pytest.mark.parametrize('dt', [.01, .02, .03])
def test_stall_qualifies_at_exact_control_tick_boundary_and_resets(device, dt):
    f = CartesianMotionFeedback(1, device)
    rows = torch.tensor([0], device=device)
    actual = torch.zeros(1, 3, device=device)
    orientation = torch.tensor([[1., 0, 0, 0]], device=device)
    reference = actual + actual.new_tensor([.05, 0, 0])
    f.begin(rows, actual, orientation)
    ticks = math.ceil(1.5 / dt)
    for _ in range(ticks - 1):
        assert not f.observe(rows, actual, reference, dt, orientation, orientation).any()
    assert f.observe(rows, actual, reference, dt, orientation, orientation).all()
    # Meaningful forward progress resets both the hold and blocked-window gates.
    moved = actual + actual.new_tensor([.004, 0, 0])
    assert not f.observe(rows, moved, reference, dt, orientation, orientation).any()
    torch.testing.assert_close(f.still_time, torch.zeros_like(f.still_time))
    f.begin(rows, moved, orientation)
    assert not f.stalled.any()
    for _ in range(ticks):
        f.observe(rows, moved, moved, dt, orientation, orientation)
    assert not f.stalled.any()  # No correction requested, so no stall.

@pytest.mark.parametrize('top',[False,True])
def test_only_root_or_top_tip_plane_ends_one_fixed_line(monkeypatch,device,top):
    simple_geometry(monkeypatch,device)
    s,p,m=state(device,top,count=32)
    if top:s['support_z'][:]=-.20
    def forbidden(*a,**k):raise AssertionError('no environment or IK rejection')
    collision=NS(gripper_pose_clearance=forbidden)
    path,d=line.plan_straight_insertion(s,p,m,.02,collision=collision,target_geometry=object(),capacity=1024)
    positions,orientations,lengths=path
    axis=s['insertion_axis_world'];delta=positions-s['ee_pos'][:,None]
    torch.testing.assert_close(delta-(delta*axis[:,None]).sum(-1,keepdim=True)*axis[:,None],torch.zeros_like(delta),atol=1e-6,rtol=0)
    torch.testing.assert_close(orientations,planning_tensor(s['ee_orn'][:,None].expand_as(orientations)),atol=1e-6,rtol=0)
    assert d['depth_search_found'].all()
    if top:
        assert d['endpoint_at_support'].all()
        torch.testing.assert_close(d['tip_support_distance_m'],planning_tensor(p.new_full((32,),.006)),atol=1e-6,rtol=0)
    else:
        assert d['endpoint_at_root'].all()
        torch.testing.assert_close(d['root_distance_m'],planning_tensor(p.new_full((32,),.006)),atol=3e-5,rtol=0)


def test_gpu_batch_planning_does_not_read_rows_on_host(monkeypatch):
    simple_geometry(monkeypatch,'cuda');s,p,m=state('cuda',False,count=100)
    def forbidden(*a,**k):raise AssertionError('device row readback')
    with monkeypatch.context() as scope:
        for name in ['item','cpu','tolist']:scope.setattr(torch.Tensor,name,forbidden)
        path,d=line.plan_straight_insertion(s,p,m,.02,collision=NS(),target_geometry=object(),capacity=1024)
    assert len(path[0])==100 and d['depth_search_found'].all()

@pytest.mark.parametrize('gap,expected_shift',[(.05,0.),(.03,.005),(.01,.015),(-.002,.021)])
def test_wall_changes_start_only_and_accepts_intersecting_ideal_line(monkeypatch,device,gap,expected_shift):
    s,p,m=state(device,True)
    s['root_states']=torch.zeros(1,13,device=device);s['root_states'][:,3]=1
    s['object_state'][:,:3]=0
    from gr00t.rl.pick import reference_placement
    monkeypatch.setattr(reference_placement, '_open_fingertips',
        lambda: p.new_tensor([[.1,0,-.04],[.1,0,.04]]))
    fixed=p.new_tensor([[.06,0,-.05],[.10,0,-.03]])
    moving=p.new_tensor([[.06,0,.03],[.10,0,.05]])
    monkeypatch.setattr(line,'finger_surfaces',lambda *a:(fixed,moving))
    monkeypatch.setattr(line, 'prism_clearance', lambda g, c, a, d, n, lo, hi: g.rays(c,c+.6*d)[2])
    def rays(start,end):
        normal=torch.zeros_like(start);normal[...,0]=1
        distances=start.new_full(start.shape[:-1],.6);distances[:,0]=start[:,0,:,0]+gap+.02
        return start,normal,distances
    start,d=line.plane_side_placement(s,world_points=None,points=p,mask=m,q=s['ee_orn'],start=p.new_zeros(1,3),
        axis=p.new_tensor([[0.,0.,-1.]]),basket=NS(geometry=NS(rays=rays)))
    torch.testing.assert_close(d['start_wall_adjustment_world_m'][0],p.new_tensor([expected_shift,0,0]),atol=1e-6,rtol=0)
    assert torch.isfinite(start).all()


def test_feedback_corrects_all_three_axes_without_changing_reference(device):
    f=CartesianMotionFeedback(2,device);rows=torch.arange(2,device=device)
    reference=torch.tensor([[.1,.02,-.03],[-.1,-.02,.03]],device=device);original=reference.clone();actual=torch.zeros_like(reference)
    f.begin(rows,actual)
    for _ in range(150):
        command=f.command(rows,reference,actual,.02)
        # Persistent actuator bias requires accumulating both axial and side correction.
        actual+=(command-actual-reference.new_tensor([.03,-.01,.02]))*.2
    assert (actual-reference).abs().max()<.003
    torch.testing.assert_close(reference,original)
    assert (f.offset[0].abs()>.005).all()


def test_persistent_blockage_completes_but_moving_rows_keep_tracking(device):
    f=CartesianMotionFeedback(2,device);rows=torch.arange(2,device=device)
    actual=torch.zeros(2,3,device=device);reference=actual.clone();reference[:,0]=.2
    f.begin(rows,actual)
    for _ in range(100):
        f.command(rows,reference,actual,.02)
        actual[1,0]+=.001
        stalled=f.observe(rows,actual,reference,.02)
    assert stalled.tolist()==[True,False]
    assert f.offset[0,0]>.03


def test_fsm_contact_and_joint_errors_do_not_reject_blocked_insertion(monkeypatch):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    env,controllers,s=batch(monkeypatch,count=2)
    fsm=TensorPickFSM(env,controllers);fsm.stage.fill_(int(fsm.Stage.AXIAL_INSERT));fsm.axial_phase.fill_(2)
    fsm.closing_hulls=torch.zeros(2,8,3);fsm.closing_hull_mask=torch.ones(2,8,dtype=torch.bool)
    monkeypatch.setattr(fsm.closing_feedback,'update',lambda rows,*a,**k:(torch.zeros(len(rows),3),torch.zeros(len(rows))))
    goal=s['ee_pos']+s['ee_pos'].new_tensor([.1,0,0])
    fsm.axial_translation_axis[:,0]=1
    fsm.arm_path.install_tensor(fsm.rows,goal[:,None],s['ee_orn'][:,None],torch.ones(2,dtype=torch.long))
    fsm.motion_feedback.begin(fsm.rows,s['ee_pos']);fsm.axial_motion_started.fill_(True)
    # Exercise blocked-line completion within the 700-step hard budget.
    fsm.stage_steps.fill_(100)
    s['object_finger_forces'].fill_(100)
    # The first row is blocked. The second row is already at its endpoint.
    s['ee_pos'][1]=goal[1]
    buffers=TensorCommandBuffers.from_env(env)
    last_insert_reference=s['ee_pos'].clone()
    for _ in range(100):
        # The close stage is intentionally not commanded by this insertion test.
        if fsm.stage.eq(int(fsm.Stage.GRASP_OBJECT)).all():break
        inserting=fsm.stage.eq(int(fsm.Stage.AXIAL_INSERT))
        fsm.command(s,buffers)
        last_insert_reference[inserting]=fsm.physical_path_start(s,fsm.rows)[inserting]
        fsm.advance(s)
        # Do not qualify a grip before the caller has actually closed it.
        s['object_finger_forces'].zero_()
    assert fsm.failure_code.eq(0).all()
    assert fsm.stage.eq(int(fsm.Stage.GRASP_OBJECT)).all()
    p0,_=fsm.arm_path.current(fsm.rows,advance=False)
    torch.testing.assert_close(p0,last_insert_reference)


def test_closing_force_acceptance_does_not_depend_on_pose_or_friction_prediction(monkeypatch):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    env,controllers,s=batch(monkeypatch,count=2)
    fsm=TensorPickFSM(env,controllers);fsm.stage.fill_(int(fsm.Stage.GRASP_OBJECT))
    s['object_finger_forces'].fill_(1.)
    s['object_finger_contact_points'].fill_(float('nan'))
    s['ee_pos']+=.2
    for _ in range(11):fsm.advance(s)
    assert fsm.failure_code.eq(0).all()
    assert fsm.stage.eq(int(fsm.Stage.LIFT_OBJECT)).all()


def test_pregrasp_stall_does_not_bypass_old_timeout(monkeypatch):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    env,controllers,s=batch(monkeypatch,count=1)
    fsm=TensorPickFSM(env,controllers);fsm.stage.fill_(int(fsm.Stage.MOVE_TO_GRASP))
    goal=s['ee_pos']+s['ee_pos'].new_tensor([.15,0,0])
    fsm.arm_path.install_tensor(fsm.rows,goal[:,None],s['ee_orn'][:,None],torch.ones(1,dtype=torch.long))
    fsm.motion_feedback.stalled.fill_(True)
    fsm.stage_steps.fill_(5000)
    fsm.advance(s)
    assert fsm.stage.eq(int(fsm.Stage.FAILURE)).all()
    assert fsm.failure_code.eq(4).all()


@pytest.mark.parametrize('label',['open_hold','axial_extension'])
def test_desired_reference_publication_never_uses_ik_gate(monkeypatch,label):
    from gr00t.rl.pick import tensor_planning
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    env,controllers,s=batch(monkeypatch,count=2)
    fsm=TensorPickFSM(env,controllers);planner=tensor_planning.TensorPickPlanningCoordinator(controllers)
    def forbidden(*a,**k):raise AssertionError('desired line cannot be rejected by IK')
    monkeypatch.setattr(tensor_planning,'validate_pick_pose_path',forbidden)
    positions=s['ee_pos'][:,None]+.2;orientations=s['ee_orn'][:,None];lengths=torch.ones(2,dtype=torch.long)
    accepted=planner._install_arm_path(fsm,s,fsm.rows,positions,orientations,lengths,label=label)
    assert accepted.all() and fsm.failure_code.eq(0).all()


def test_actual_drift_cannot_redefine_the_chosen_straight_reference(monkeypatch):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
    from gr00t.rl.tests.test_pick_tensor_fsm import batch,mock_insertion_geometry
    env,controllers,s=batch(monkeypatch,count=2)
    for controller in controllers:controller.object_support_points=torch.zeros(8,3)
    fsm=TensorPickFSM(env,controllers);planner=TensorPickPlanningCoordinator(controllers)
    mock_insertion_geometry(monkeypatch,planner)
    fsm.stage.fill_(int(fsm.Stage.AXIAL_INSERT));fsm.axial_reference_ready.fill_(True)
    planned=s['ee_pos']+s['ee_pos'].new_tensor([0,.012,0])
    command, _ = fsm.ee_path_start(s, fsm.rows)
    fsm.axial_start[:]=planned;fsm.axial_orientation[:]=s['ee_orn']
    planner.plan_axial_insert(fsm,s,fsm.rows)
    torch.testing.assert_close(fsm.arm_path.positions[:,0],command)
    torch.testing.assert_close(fsm.axial_physical_path.positions[:,0],planned)
    assert fsm.axial_phase.eq(2).all()
    assert fsm.failure_code.eq(0).all()


def test_pregrasp_uses_shared_feedback_without_modifying_the_path(monkeypatch):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    env, controllers, state = batch(monkeypatch, count=2)
    fsm = TensorPickFSM(env, controllers)
    fsm.stage.fill_(int(fsm.Stage.MOVE_TO_GRASP))
    target = state['ee_pos'] + torch.tensor([.03, -.01, .02])
    fsm.arm_path.install_tensor(fsm.rows, target[:,None], state['ee_orn'][:,None], torch.ones(2,dtype=torch.long))
    original = fsm.arm_path.positions.clone()
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    assert fsm.motion_feedback.offset.abs().max() > 0
    expected = target + fsm.motion_feedback.offset
    torch.testing.assert_close(fsm.last_command_in_world(fsm.rows)[0], expected)
    torch.testing.assert_close(fsm.arm_path.positions, original)


@pytest.mark.parametrize("stage_name", ["MOVE_TO_GRASP", "AXIAL_INSERT"])
@pytest.mark.parametrize("following", [False, True])
def test_trajectory_clock_and_orientation_are_owned_by_upper_layer(monkeypatch, stage_name, following):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    env, controllers, state = batch(monkeypatch, count=2)
    fsm = TensorPickFSM(env, controllers)
    fsm.stage.fill_(int(getattr(fsm.Stage, stage_name)))
    fsm.height_invariant_rows = lambda rows: torch.full_like(rows, following, dtype=torch.bool)
    fsm.motion_frame.following = fsm.height_invariant_rows
    fsm.axial_phase.fill_(2)
    fsm.motion_feedback.begin(fsm.rows, state["ee_pos"])
    # Different tracking errors and an original planner dwell must not alter
    # publication times. Include changing orientations, which are uncorrected.
    points = state["ee_pos"][:, None].repeat(1, 7, 1)
    points[:, :, 0] += torch.tensor([0., .001, .002, .002, .002, .003, .004])
    points[1, :, 0] += .10
    angle = torch.linspace(0, .2, 7)
    q = torch.stack((torch.cos(angle / 2), torch.zeros_like(angle),
                     torch.zeros_like(angle), torch.sin(angle / 2)), -1)[None].repeat(2, 1, 1)
    lengths = torch.full((2,), 7)
    fsm.arm_path.install_tensor(fsm.rows, points, q, lengths)
    fsm.axial_physical_path.install_tensor(fsm.rows, points, q, lengths)
    original = fsm.arm_path.positions.clone()
    orientation = fsm.arm_path.orientations.clone()
    buffers = TensorCommandBuffers.from_env(env)
    for tick in range(12):
        sample = min(tick, 6)
        fsm.command(state, buffers)
        assert fsm.arm_path.index.tolist() == [min(tick + 1, 6)] * 2
        torch.testing.assert_close(fsm.last_ee_physical_native, original[:, sample].float())
        torch.testing.assert_close(fsm.last_ee_native_orientation, orientation[:, sample].float())
        expected = original[:, sample] + fsm.motion_feedback.offset
        torch.testing.assert_close(fsm.last_ee_native_position, expected.float())
    torch.testing.assert_close(fsm.arm_path.positions, original, rtol=0, atol=0)
    torch.testing.assert_close(fsm.arm_path.orientations, orientation, rtol=0, atol=0)


@pytest.mark.parametrize('following', [False, True])
@pytest.mark.parametrize('finish', ['arrival', 'blocked', 'outside_corridor'])
def test_insertion_to_close_preserves_reference_and_compensation_separately(monkeypatch, following, finish):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
    from gr00t.rl.robot_control.execution import TensorCommandBuffers
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    env,controllers,s = batch(monkeypatch,count=2)
    fsm = TensorPickFSM(env,controllers); rows=fsm.rows
    origin=torch.tensor([[1.,2.,0.]]).expand(2,-1).clone()
    if following:
        fsm.height_invariant_rows=lambda rows: torch.ones_like(rows,dtype=torch.bool)
        fsm.motion_frame.following=fsm.height_invariant_rows
        env.get_goal_reference_origin=lambda: origin
    fsm.stage.fill_(int(fsm.Stage.AXIAL_INSERT)); fsm.axial_phase.fill_(2)
    # Reproduce the seed0 gap between a deep compensated command and the
    # measured wrist; keep a distinct command orientation as well.
    s['ee_pos'][:,2]=.4338175
    goal=s['ee_pos'].clone();goal[:,2]=.4298196 if finish=='arrival' else .35
    orientation=s['ee_orn'].clone()
    orientation[:,0]+=.01;orientation/=orientation.norm(dim=-1,keepdim=True)
    fsm.axial_translation_axis[:]=torch.tensor([0.,0.,-1.])
    fsm.arm_path.install_tensor(rows,goal[:,None],orientation[:,None],torch.ones(2,dtype=torch.long))
    buffers=TensorCommandBuffers.from_env(env)
    fsm.command(s,buffers)
    fsm.motion_feedback.offset[:,2]=-.0200573
    fsm.motion_feedback.integral[:,2]=-.0200573
    # Retired diagnostic data must not become a second controller on handoff.
    fsm.command(s,buffers)
    expected_position,expected_orientation=fsm.last_command_in_world(rows)
    expected_reference=fsm.physical_path_start(s,rows)
    expected_native=fsm.last_ee_physical_native.clone()
    if following:
        origin[:,0]+=.03  # Advance the body-task frame before the transition.
        expected_position,expected_orientation=fsm.last_command_in_world(rows)
        expected_reference=fsm.physical_path_start(s,rows)
    monkeypatch.setattr(fsm.motion_feedback,'observe',lambda *a,**k: None)
    fsm.motion_feedback.stalled.fill_(finish=='blocked')
    fsm.preclose_recovery.ready.fill_(finish=='outside_corridor')
    monkeypatch.setattr(fsm.preclose_recovery,'observe',lambda rows,*a: torch.ones(len(rows),dtype=torch.bool))
    events=fsm.advance(s)
    assert events['grasp_object_plan'].tolist()==[0,1]
    assert not len(events.get('lift_object_plan',[]))
    p,q=fsm.arm_path.current(rows,advance=False)
    torch.testing.assert_close(p,expected_reference)
    torch.testing.assert_close(q,expected_orientation)
    assert not torch.allclose(p,s['ee_pos'])
    if following:
        torch.testing.assert_close(fsm.arm_path.native_current(rows,advance=False)[0],expected_native)
    # Isolate the stage boundary from the independently tested closing lateral
    # controller. A real closing offset is superimposed on this held target.
    fsm.closing_hulls=torch.zeros(2,1,3);fsm.closing_hull_mask=torch.ones(2,1,dtype=torch.bool)
    planner=TensorPickPlanningCoordinator(controllers)
    planner.begin_external_close(fsm,s,rows)
    lateral=torch.tensor([[0.,.00008,0.]]).expand(2,-1)
    monkeypatch.setattr(fsm.closing_feedback,'update',lambda *a,**k:(lateral,torch.zeros(2)))
    previous_offset=fsm.motion_feedback.offset.clone()
    fsm.command(s,buffers)
    expected=fsm.motion_frame.point(rows,expected_reference)+lateral
    expected=fsm.motion_frame.point(rows,expected,to_world=True)
    torch.testing.assert_close(
        fsm.last_ee_command_world, expected + fsm.motion_feedback.offset, atol=2e-7, rtol=0)
    torch.testing.assert_close(fsm.last_ee_command_orientation,expected_orientation)
    assert (fsm.motion_feedback.offset-previous_offset).abs().max() <= .02 * float(env.dt) + 1e-8
    # The only command step is the caller's semantic centering reference plus
    # one ordinary compensation tick. Phase changes add no reset/double bias.
    semantic_step=fsm.motion_frame.vector(rows,lateral,to_world=True)
    torch.testing.assert_close(fsm.last_ee_command_world-expected_position,
        semantic_step+fsm.motion_feedback.offset-previous_offset,atol=2e-7,rtol=0)
