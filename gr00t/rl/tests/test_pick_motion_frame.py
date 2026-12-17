"""Moving XY/yaw must not change a body-task reference or its feedback error."""
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.pick.motion_frame import PickMotionFrame, PickPathBank
from gr00t.rl.pick.stages import PickStage
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.robot_control.execution import TensorCommandBuffers
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.tests.test_pick_tensor_fsm import batch


def moving_reference(env, count):
    origin = torch.zeros(count, 3)
    rotation = torch.zeros(count, 4)
    rotation[:, 0] = 1
    env.get_goal_reference_origin = lambda: origin
    env.get_invariant_goal_reference_origin = lambda: origin
    env.get_goal_reference_quat = lambda: rotation
    return origin, rotation


def test_body_command_provenance_uses_total_correction_not_integrator(monkeypatch):
    from gr00t.rl.robot_control.motion_math import _quat_rotate_inverse

    env, controllers, state = batch(monkeypatch)
    origin, rotation = moving_reference(env, 2)
    origin[:, :2] = torch.tensor([[.3, -.2], [-.4, .1]])
    yaw = torch.tensor([torch.pi / 3, -torch.pi / 2])
    rotation[:, 0], rotation[:, 3] = (yaw / 2).cos(), (yaw / 2).sin()
    move_state(state, origin, rotation)
    fsm = TensorPickFSM(env, controllers)
    fsm.basket = SimpleNamespace()
    fsm.stage.fill_(int(PickStage.MOVE_TO_GRASP))
    physical = state['ee_pos'].clone()
    fsm.arm_path.install_tensor(fsm.rows, physical[:, None],
        state['ee_orn'][:, None], torch.ones(2, dtype=torch.long))
    stored = fsm.arm_path.positions.clone()
    extra = torch.tensor([[.006, -.004, .003], [-.002, .005, -.001]])
    execution = fsm.cartesian_execution
    original_publish = execution.publish

    def conditioned_publish(rows, position, orientation, env, *, physical=None):
        requested = original_publish(rows, position, orientation, env, physical=physical)
        # A conditioner contributes to the command without entering residual PI.
        local = _quat_rotate_inverse(execution.input_quaternion[rows], extra[rows].double())
        output = requested + local.to(requested)
        execution.command[rows] += extra[rows].double()
        execution.requested_local[rows] = output.double()
        return output

    monkeypatch.setattr(execution, 'publish', conditioned_publish)
    fsm.command(state, TensorCommandBuffers.from_env(env))
    torch.testing.assert_close(execution.feedback.offset, torch.zeros_like(extra))
    torch.testing.assert_close(fsm.last_ee_command_world, physical + extra, atol=2e-7, rtol=0)
    torch.testing.assert_close(fsm.last_command_in_world(fsm.rows)[0], physical + extra,
                               atol=2e-7, rtol=0)
    torch.testing.assert_close(fsm.ee_path_start(state, fsm.rows)[0], physical,
                               atol=2e-7, rtol=0)
    torch.testing.assert_close(fsm.arm_path.positions, stored, atol=0, rtol=0)


def move_state(state, origin, rotation):
    state['ee_pos'] = _quat_rotate(rotation, state['ee_pos']) + origin
    state['ee_orn'] = _quat_multiply(rotation, state['ee_orn'])
    for key in ('object_state', 'root_states'):
        state[key][:, :3] = _quat_rotate(rotation, state[key][:, :3]) + origin
        state[key][:, 3:7] = _quat_multiply(rotation, state[key][:, 3:7])


@pytest.mark.parametrize('stage', [PickStage.MOVE_TO_GRASP, PickStage.AXIAL_INSERT,
    PickStage.GRASP_OBJECT, PickStage.LIFT_OBJECT, PickStage.MOVE_TO_PLACE,
    PickStage.RELEASE_OBJECT, PickStage.CLOSE_AFTER_PLACE, PickStage.RETRACT_AFTER_PLACE])
def test_body_tasks_publish_same_native_position_after_translation_and_yaw(monkeypatch, stage):
    env, controllers, state = batch(monkeypatch)
    origin, rotation = moving_reference(env, 2)
    fsm = TensorPickFSM(env, controllers)
    if stage in (2, 3, 4, 14):
        fsm.basket = SimpleNamespace()
    else:
        fsm.place_enabled = True  # external pick -> basket placement
    fsm.stage.fill_(int(stage))
    fsm.axial_phase.fill_(2)
    path = (state['ee_pos'][:, None], state['ee_orn'][:, None], torch.ones(2, dtype=torch.long))
    fsm.arm_path.install_tensor(fsm.rows, *path)
    fsm.lift_physical_path.install_tensor(fsm.rows, *path)
    stored = fsm.arm_path.positions.clone()
    fsm.motion_feedback.begin(fsm.rows, state['ee_pos'], state['ee_orn'])
    monkeypatch.setattr(fsm.closing_feedback, 'update',
                        lambda rows, *a, **kw: (torch.zeros(len(rows), 3), None))
    fsm.closing_hulls = torch.zeros(2, 1, 3)
    fsm.closing_hull_mask = torch.ones(2, 1, dtype=torch.bool)
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    before = buffers.ee_cart.clone()
    origin[:, :2] = torch.tensor([[.3, -.2], [-.4, .1]])
    yaw = torch.tensor([torch.pi/3, -torch.pi/2])
    rotation[:, 0], rotation[:, 3] = (yaw/2).cos(), (yaw/2).sin()
    move_state(state, origin, rotation)
    fsm.command(state, buffers)
    torch.testing.assert_close(buffers.ee_cart, before, atol=2e-7, rtol=0)
    torch.testing.assert_close(fsm.arm_path.positions, stored)
    torch.testing.assert_close(fsm.motion_feedback.offset, torch.zeros(2, 3), atol=1e-8, rtol=0)
    expected = _quat_rotate(rotation, path[0][:, 0]) + origin
    torch.testing.assert_close(fsm.last_ee_command_world, expected)
    position, _ = fsm.last_command_in_world(fsm.rows)
    torch.testing.assert_close(position, expected)
    origin[:, 0] += .2
    position, _ = fsm.last_command_in_world(fsm.rows)
    torch.testing.assert_close(position, expected + torch.tensor([.2, 0, 0]))


@pytest.mark.parametrize('basket,place,stage,expected', [
    (False, False, 2, False), (True, False, 2, True),
    (False, True, 2, False), (False, True, 18, True),
    (True, True, 2, True), (True, True, 18, False),
    (True, True, 22, False), (False, True, 22, True)])
def test_reference_uses_grasp_source_then_placement_destination(monkeypatch,basket,place,stage,expected):
    env, controllers, state = batch(monkeypatch)
    fsm = TensorPickFSM(env, controllers)
    fsm.basket = SimpleNamespace() if basket else None
    fsm.place_enabled = place
    fsm.stage.fill_(stage)
    assert fsm.height_invariant_rows(fsm.rows).tolist() == [expected]*2


def test_external_grasp_keeps_fixed_world_reference(monkeypatch):
    env, controllers, state = batch(monkeypatch)
    origin, rotation = moving_reference(env, 2)
    fsm = TensorPickFSM(env, controllers)
    fsm.stage.fill_(int(PickStage.MOVE_TO_GRASP))
    goal = state['ee_pos'].clone()
    fsm.arm_path.install_tensor(fsm.rows, goal[:,None], state['ee_orn'][:,None], torch.ones(2,dtype=torch.long))
    origin[:,0] += .5
    buffers = TensorCommandBuffers.from_env(env)
    fsm.command(state, buffers)
    torch.testing.assert_close(buffers.ee_cart + env.get_goal_center_offset_local() + origin, goal)
    torch.testing.assert_close(fsm.last_ee_command_world, goal)


def test_invariant_reference_does_not_follow_trunk_height_or_tilt():
    # The low-level input is trunk-follow here; the stored path must still be
    # height invariant. Adapt directly between the two input frames.
    root = torch.tensor([[.4, -.3, .6]])
    pitch = torch.tensor(.2)
    q = torch.tensor([[torch.cos(pitch/2), 0, torch.sin(pitch/2), 0]])
    env = SimpleNamespace(get_goal_reference_origin=lambda: root,
        get_invariant_goal_reference_origin=lambda: root*torch.tensor([1.,1.,0.]),
        get_goal_reference_quat=lambda: q,
        get_goal_center_offset_local=lambda: torch.tensor([[.22,0,.17]]))
    rows = torch.tensor([0])
    frame = PickMotionFrame(env, lambda ids: torch.ones(len(ids),dtype=torch.bool))
    bank = PickPathBank(1, 2, 'cpu', frame)
    world = torch.tensor([[[.8, -.3, .9]]])
    bank.install_tensor(rows, world, torch.tensor([[[1.,0,0,0]]]),torch.tensor([1]))
    native = bank.positions.clone()
    root[:,2] += .15
    q[:,0],q[:,2] = torch.cos(torch.tensor(.3)),torch.sin(torch.tensor(.3))
    actual, _ = bank.current(rows, advance=False)
    torch.testing.assert_close(actual, world[:,0])
    local_command = frame.command_position(rows, bank.positions[:,0])
    reconstructed = root + _quat_rotate(q, local_command + env.get_goal_center_offset_local())
    torch.testing.assert_close(reconstructed, world[:,0])
    torch.testing.assert_close(bank.positions, native)


def test_mixed_batch_only_attaches_body_rows():
    origin, q = torch.zeros(100,3), torch.tensor([[1.,0,0,0]]).expand(100,-1).clone()
    rows = torch.arange(100)
    follows = rows % 2 == 0
    env=SimpleNamespace(get_goal_reference_origin=lambda:origin,get_goal_reference_quat=lambda:q)
    bank=PickPathBank(100,2,'cpu',PickMotionFrame(env,lambda ids:follows[ids]))
    p=torch.tensor([[[.4,0,.8],[.5,0,.7]]]).expand(100,-1,-1)
    bank.install_tensor(rows,p,q[:,None].expand(-1,2,-1),torch.full((100,),2))
    origin[:,0]=.3
    world,_=bank.world_at(rows,torch.ones(100,dtype=torch.long))
    expected=p[:,1].clone();expected[follows,0]+=.3
    torch.testing.assert_close(world,expected)


def test_body_drift_does_not_reset_blocked_insertion_clock(monkeypatch):
    env, controllers, state = batch(monkeypatch)
    origin, rotation = moving_reference(env, 2)
    fsm = TensorPickFSM(env, controllers)
    fsm.basket = SimpleNamespace()
    fsm.stage.fill_(int(PickStage.AXIAL_INSERT))
    fsm.axial_phase.fill_(2)
    fsm.axial_translation_axis[:, 2] = -1
    goal = state['ee_pos'] - torch.tensor([0,0,.02])
    fsm.arm_path.install_tensor(fsm.rows, goal[:,None], state['ee_orn'][:,None],torch.ones(2,dtype=torch.long))
    original = {k:v.clone() for k,v in state.items()}
    fsm.remember_world_command(fsm.rows,state['ee_pos'],state['ee_orn'])
    buffers = TensorCommandBuffers.from_env(env)
    for step in range(75):
        origin[:,0]=step*.002
        yaw = torch.tensor(step*.004)
        rotation[:,0],rotation[:,3]=(yaw/2).cos(),(yaw/2).sin()
        state = {k:v.clone() for k,v in original.items()}
        move_state(state,origin,rotation)
        fsm.command(state, buffers)
        prior_offset = fsm.motion_feedback.offset.clone()
        events=fsm.advance(state)
    assert fsm.stage.tolist() == [int(PickStage.GRASP_OBJECT)]*2
    assert events['grasp_object_plan'].tolist() == [0,1]
    # A blocked handoff retains physical intent, including the unresolved
    # error, rather than re-anchoring the next EE phase to the measurement.
    torch.testing.assert_close(fsm.arm_path.positions[:,0],goal)
    torch.testing.assert_close(fsm.motion_feedback.offset,prior_offset,atol=0,rtol=0)
    assert (prior_offset[:, 2] < -.01).all()


def test_pregrasp_to_insertion_keeps_frozen_reference_in_moving_frame(monkeypatch):
    from gr00t.rl.pick import tensor_planning
    from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
    from gr00t.rl.tests.test_pick_tensor_fsm import mock_insertion_geometry
    env, controllers, state = batch(monkeypatch)
    origin, rotation = moving_reference(env, 2)
    for controller in controllers:
        controller.object_support_points = torch.zeros(8,3)
    fsm = TensorPickFSM(env, controllers)
    fsm.basket = SimpleNamespace(floor_upper=torch.tensor([.2,.2,.1]))
    fsm.stage.fill_(int(PickStage.AXIAL_INSERT))
    planner = TensorPickPlanningCoordinator(controllers)
    mock_insertion_geometry(monkeypatch, planner)
    planner.basket_geometry = planner.external_geometry
    fsm.axial_reference_ready.fill_(True)
    fsm.axial_start[:] = state['ee_pos']
    fsm.axial_orientation[:] = state['ee_orn']
    fsm.axial_reference_object[:] = state['object_state']
    fsm.axial_reference_root[:] = state['root_states']
    frozen_object = state['object_state'].clone()
    frozen_start = state['ee_pos'].clone()
    # The real opening entry installs the inherited hold in the task frame.
    fsm.arm_path.install_native_tensor(
        fsm.rows, frozen_start[:, None], state['ee_orn'][:, None],
        torch.ones(2, dtype=torch.long), torch.ones(2, dtype=torch.bool))
    origin[:, :2] = torch.tensor([.35,-.2])
    rotation[:,0],rotation[:,3] = torch.cos(torch.tensor(.3)),torch.sin(torch.tensor(.3))
    move_state(state,origin,rotation)
    # Additional motion of the physical object must not redefine the frozen
    # reference that was chosen at pregrasp; only the frame moves with XY/yaw.
    state['object_state'][:,0] += .02
    seen = {}
    original = tensor_planning.plan_straight_insertion
    def capture(local,*args,**kwargs):
        seen.update({k:v.clone() for k,v in local.items()})
        return original(local,*args,**kwargs)
    monkeypatch.setattr(tensor_planning,'plan_straight_insertion',capture)
    planner.plan_axial_insert(fsm,state,fsm.rows)
    torch.testing.assert_close(seen['object_state'][:,:3],
        _quat_rotate(rotation,frozen_object[:,:3])+origin)
    torch.testing.assert_close(seen['ee_pos'],_quat_rotate(rotation,frozen_start)+origin)
    torch.testing.assert_close(fsm.arm_path.positions[:,0],frozen_start,atol=1e-7,rtol=0)
    # Planning schedules observation restart; publication initializes the shared
    # world frame. Verify the physical reference at that public boundary.
    assert fsm.cartesian_execution.observation_pending.all()
    fsm.command(state, TensorCommandBuffers.from_env(env))
    torch.testing.assert_close(
        fsm.cartesian_execution.origin + fsm.cartesian_execution.reference,
        _quat_rotate(rotation, frozen_start).double() + origin.double(),
        atol=2e-7, rtol=0)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_native_reference_journal_materializes_mixed_frames_and_ragged_paths(device, tmp_path):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    from gr00t.rl.data_collection.planning import PlanningJournal
    env=SimpleNamespace()
    origin=torch.tensor([[1.,2.,0.],[0.,0.,0.],[3.,4.,0.]],device=device)
    q=torch.tensor([[1.,0,0,0]],device=device).expand(3,-1)
    env.get_goal_reference_origin=lambda:origin
    env.get_goal_reference_quat=lambda:q
    following=torch.tensor([False,False,True],device=device)
    frame=PickMotionFrame(env,lambda rows:following[rows]);bank=PickPathBank(3,8,device,frame)
    rows=torch.tensor([2,0],device=device);lengths=torch.tensor([3,1],device=device)
    positions=torch.arange(24,device=device,dtype=torch.float32).reshape(2,4,3)
    orientations=q[:2,None].expand(-1,4,-1)
    journal=PlanningJournal()
    with journal.decision(rows=rows,stage=torch.tensor([2,2],device=device),stage_names={2:'MOVE_TO_GRASP'},frame_index=1,label='pregrasp',inputs={}):
        bank.install_tensor(rows,positions,orientations,lengths)
    # Exercise the exact end-of-run materialization that previously raised
    # TypeError by slicing a per-row bool as though it were a time series.
    episodes=journal.episodes(3)
    assert episodes[1]==[]
    for owner,length,expected in [(2,3,True),(0,1,False)]:
        trajectory=episodes[owner][0]['trajectories'][0]
        channels=trajectory['channels']
        assert trajectory['length']==length
        flag=channels['reference_is_height_invariant']
        assert flag.shape==(length,) and flag.dtype.kind=='b'
        assert flag.tolist()==[expected]*length
        assert channels['ee_position_reference_m'].shape==(length,3)
        assert channels['ee_orientation_reference_wxyz'].shape==(length,4)

        from gr00t.rl.data_collection.episode import EpisodeReader, EpisodeWriter
        from gr00t.rl.tests.test_unified_episode import episode
        data=episode('object_pick');data.planning=episodes[owner]
        directory=tmp_path/str(owner)
        EpisodeWriter(directory).write(data)
        saved=EpisodeReader(directory).records('planning')[0]['trajectories'][0]['channels']
        assert saved['reference_is_height_invariant'].tolist()==[expected]*length
        assert saved['ee_position_reference_m'].shape==(length,3)


@pytest.mark.parametrize('basket', [True,False])
def test_pregrasp_tilt_changes_basket_command_and_acceptance_together(monkeypatch,basket):
    env,controllers,state=batch(monkeypatch,count=1)
    moving_reference(env,1)
    fsm=TensorPickFSM(env,controllers)
    fsm.basket=SimpleNamespace() if basket else None
    fsm.stage.fill_(int(PickStage.MOVE_TO_GRASP))
    anchor_body=torch.tensor([[0.,-.1,.5]])
    anchor=state['root_states'][:,:3]+_quat_rotate(state['root_states'][:,3:7],anchor_body)
    fsm.pregrasp_anchor_body[:]=anchor_body
    fsm.pregrasp_anchor_native[:]=fsm.motion_frame.point(fsm.rows,anchor)
    fsm.pregrasp_tilt_ready[:]=True
    start=state['ee_pos'].clone();goal=start+torch.tensor([[.03,0.,0.]])
    fsm.arm_path.install_tensor(fsm.rows,torch.stack((start,goal),1),state['ee_orn'][:,None].expand(-1,2,-1),torch.tensor([2]))
    stored=fsm.arm_path.positions.clone()
    tilt=torch.tensor([[torch.cos(torch.tensor(.03)),torch.sin(torch.tensor(.03)),0.,0.]])
    state['root_states'][:,3:7]=_quat_multiply(state['root_states'][:,3:7],tilt)
    correction=_quat_rotate(tilt,anchor_body)-anchor_body
    expected=correction if basket else torch.zeros_like(correction)
    buffers=TensorCommandBuffers.from_env(env)
    # Apply at the first trajectory point, before reaching the endpoint.
    fsm.command(state,buffers)
    torch.testing.assert_close(fsm.last_ee_command_world,
        start+expected+fsm.motion_frame.vector(fsm.rows, fsm.motion_feedback.offset, to_world=True),
        atol=2e-7,rtol=0)
    torch.testing.assert_close(fsm.arm_path.positions,stored)
    torch.testing.assert_close(fsm.last_ee_command_orientation,state['ee_orn'])
    monkeypatch.setattr(fsm.arm_stability,'update',lambda *a:(torch.ones(1,dtype=torch.bool),None,None))
    fsm.arm_path.index[:]=1
    state['ee_pos']=goal.clone()
    events=fsm.advance(state)
    if basket:
        assert fsm.settled.item()==0  # the uncorrected endpoint is not arrival
        state['ee_pos']=goal+expected
        for _ in range(10):events=fsm.advance(state)
    else:
        for _ in range(9):events=fsm.advance(state)
    assert fsm.stage.item()==int(PickStage.AXIAL_INSERT)
    assert events['axial_insert_plan'].tolist()==[0]


def test_pregrasp_tilt_is_zero_for_pure_translation_and_yaw(monkeypatch):
    env,controllers,state=batch(monkeypatch,count=1)
    origin,rotation=moving_reference(env,1)
    fsm=TensorPickFSM(env,controllers);fsm.basket=SimpleNamespace()
    fsm.stage.fill_(int(PickStage.MOVE_TO_GRASP))
    body=torch.tensor([[.1,-.05,.3]])
    fsm.pregrasp_anchor_body[:]=body
    anchor=state['root_states'][:,:3]+_quat_rotate(state['root_states'][:,3:7],body)
    fsm.pregrasp_anchor_native[:]=fsm.motion_frame.point(fsm.rows,anchor)
    fsm.pregrasp_tilt_ready[:]=True
    origin[:,:2]=torch.tensor([[.2,-.3]])
    rotation[:]=torch.tensor([[torch.cos(torch.tensor(.4)),0.,0.,torch.sin(torch.tensor(.4))]])
    move_state(state,origin,rotation)
    torch.testing.assert_close(fsm.pregrasp_tilt_offset(state,fsm.rows),torch.zeros_like(fsm.pregrasp_anchor_body),atol=2e-7,rtol=0)


def test_opening_retains_compensated_pregrasp_endpoint(monkeypatch):
    from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
    env,controllers,state=batch(monkeypatch,count=1)
    moving_reference(env,1)
    fsm=TensorPickFSM(env,controllers);fsm.basket=SimpleNamespace()
    fsm.stage.fill_(int(PickStage.AXIAL_INSERT))
    body=torch.tensor([[0.,-.1,.5]])
    fsm.pregrasp_anchor_body[:]=body
    anchor=state['root_states'][:,:3]+_quat_rotate(state['root_states'][:,3:7],body)
    fsm.pregrasp_anchor_native[:]=fsm.motion_frame.point(fsm.rows,anchor)
    fsm.pregrasp_tilt_ready[:]=True
    state['root_states'][:,3:7]=torch.tensor([[torch.cos(torch.tensor(.02)),torch.sin(torch.tensor(.02)),0.,0.]])
    before=fsm.axial_start.clone();offset=fsm.pregrasp_tilt_offset(state,fsm.rows)
    issued=fsm.motion_frame.point(fsm.rows,(before.double()+offset).float(),to_world=True)
    fsm.remember_world_command(fsm.rows,issued,state['ee_orn'])
    planner=TensorPickPlanningCoordinator(controllers)
    monkeypatch.setattr(planner,'_install_arm_path',lambda *a,**kw:None)
    planner.begin_axial_insert(fsm,state,fsm.rows)
    torch.testing.assert_close(fsm.axial_start,(before.double()+offset).float())
    assert not fsm.pregrasp_tilt_ready.any()
    # Opening again cannot apply the offset twice.
    planner.begin_axial_insert(fsm,state,fsm.rows)
    torch.testing.assert_close(fsm.axial_start,(before.double()+offset).float())
