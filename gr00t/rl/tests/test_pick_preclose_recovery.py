"""A grasp band fully outside the jaw corridor ends insertion and starts closing."""
import itertools
import pytest
import torch
from gr00t.rl.pick.preclose_recovery import PrecloseRecoveryGuard


def setup_guard(monkeypatch, count=4, oblique=False):
    from gr00t.rl.pick import preclose_recovery
    def tips(aperture):
        result = aperture.new_tensor([[0., -.03, .1], [0., .03, .12 if oblique else .1]])
        return result[None].expand(len(aperture), -1, -1)
    monkeypatch.setattr(preclose_recovery, 'fingertips_in_tool', tips)
    points = torch.tensor(list(itertools.product([-.005,.005], repeat=3))).expand(count,-1,-1).clone()
    mask = torch.ones(points.shape[:2], dtype=torch.bool)
    q = torch.tensor([[1.,0,0,0]]).expand(count,-1).clone()
    obj = torch.zeros(count,13); obj[:,3] = 1
    state = dict(object_state=obj, ee_pos=torch.zeros(count,3), ee_orn=q,
                 gripper_aperture=torch.ones(count), object_finger_forces=torch.zeros(count,2,3),
                 object_gripper_contact=torch.zeros(count,dtype=torch.bool))
    g = PrecloseRecoveryGuard(count,'cpu'); rows = torch.arange(count)
    g.begin(rows,state,points,mask,q,torch.tensor([[0.,0,1.]]).expand(count,-1))
    return g,rows,state


@pytest.mark.parametrize('force', [0., .001, 36.])
def test_fully_outside_stops_even_without_contact_or_ahead_AF(monkeypatch, force):
    g,rows,s = setup_guard(monkeypatch)
    # Inside ahead; fully outside behind AF; fully outside ahead; inside behind.
    s['object_state'][:,:3] = torch.tensor([[0.,0.,.2],[0.,.1,.05],[0.,.1,.2],[0.,0.,.05]])
    s['object_finger_forces'][:] = force
    assert g.observe(rows,s,.02).tolist() == [False,True,True,False]
    assert g.fully_outside_corridor.tolist() == [False,True,True,False]


def test_oblique_AF_partial_crossing_does_not_stop_even_with_contact(monkeypatch):
    g,rows,s = setup_guard(monkeypatch,count=2,oblique=True)
    # Both partially cross A and have contact, regardless of their AF half-plane.
    s['object_state'][:,:3] = torch.tensor([[0.,.034,.11],[0.,.034,.15]])
    s['object_gripper_contact'][:] = True
    assert g.observe(rows,s,.02).tolist() == [False,False]


def test_only_full_crossing_stops_even_with_contact(monkeypatch):
    g,rows,s = setup_guard(monkeypatch,count=3)
    s['object_state'][:,:3] = torch.tensor([[0.,.034,.2],[0.,.034,.105],[0.,-.1,.2]])
    s['object_gripper_contact'][:] = True
    assert g.observe(rows,s,.02).tolist() == [False,False,True]


def test_slight_ball_roll_inside_corridor_does_not_retry(monkeypatch):
    g,rows,s = setup_guard(monkeypatch,count=1)
    k = torch.arange(200,dtype=torch.float32); z = 1-2*(k+.5)/len(k); phi = k*2.39996323
    sphere = .015*torch.stack(((1-z*z).sqrt()*phi.cos(),(1-z*z).sqrt()*phi.sin(),z),-1)
    g.begin(rows,s,sphere[None],torch.ones(1,len(k),dtype=torch.bool),s['ee_orn'],torch.tensor([[0.,0,1.]]))
    for i in range(30):
        s['object_state'][0,3] = torch.cos(torch.tensor(i*.1))
        s['object_state'][0,5] = torch.sin(torch.tensor(i*.1))
        s['object_state'][0,1] = .005*torch.sin(torch.tensor(i*.1))
        s['object_state'][0,2] = .2
        assert not g.observe(rows,s,.02).any()


def test_actual_aperture_controls_AF_corridor(monkeypatch):
    from gr00t.rl.pick import preclose_recovery
    g,rows,s = setup_guard(monkeypatch,count=2)
    def tips(aperture):
        result = torch.zeros(len(aperture),2,3)
        result[:,:,2] = .1
        result[:,0,1] = -.03
        result[:,1,1] = aperture*.06-.03
        return result
    monkeypatch.setattr(preclose_recovery,'fingertips_in_tool',tips)
    s['gripper_aperture'][:] = torch.tensor([1.,.5])
    s['object_state'][:,:3] = torch.tensor([0.,.02,.2])
    assert g.observe(rows,s,.02).tolist() == [False,True]


def test_unready_and_empty_hulls_never_retry(monkeypatch):
    g,rows,s = setup_guard(monkeypatch,count=2)
    s['object_state'][:,:3] = torch.tensor([0.,.1,.2])
    g.ready[0] = False; g.mask[1] = False
    assert not g.observe(rows,s,.02).any()


@pytest.mark.parametrize('stage_name',['AXIAL_INSERT','GRASP_OBJECT'])
@pytest.mark.parametrize('following',[False,True])
def test_corridor_condition_starts_close_only_during_insertion(monkeypatch,stage_name,following):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    env,controllers,s = batch(monkeypatch,count=2); fsm = TensorPickFSM(env,controllers)
    g,rows,local = setup_guard(monkeypatch,count=2); fsm.preclose_recovery = g
    if following:
        fsm.height_invariant_rows = lambda rows: torch.ones_like(rows,dtype=torch.bool)
        fsm.motion_frame.following = fsm.height_invariant_rows
        env.get_goal_reference_origin = lambda: torch.tensor([[1.,2.,0.]]).expand(2,-1)
    fsm.stage.fill_(int(getattr(fsm.Stage,stage_name))); fsm.axial_phase.fill_(2)
    fsm.workflow_retries[1] = 1
    local['ee_pos'] = fsm.motion_frame.point(rows,s['ee_pos'])
    local['ee_orn'] = fsm.motion_frame.orientation(rows,s['ee_orn'])
    local['object_state'][:,:3] = local['ee_pos']+torch.tensor([0.,.1,.2])
    # Orient geometry with the measured wrist, including the body-task frame.
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    local['object_state'][:,:3] = local['ee_pos']+_quat_rotate(local['ee_orn'],torch.tensor([[0.,.1,.2]]).expand(2,-1))
    local['object_state'][:,3:7] = local['ee_orn']
    g.insertion_axis[:] = _quat_rotate(local['ee_orn'],torch.tensor([[0.,0,1.]]).expand(2,-1))
    s['object_state'] = fsm.motion_frame.rigid_state(rows,local['object_state'],to_world=True)
    s['object_finger_forces'].fill_(36.)  # Any contact is irrelevant to this guard.
    fsm.arm_path.install_tensor(rows,s['ee_pos'][:,None],s['ee_orn'][:,None],torch.ones(2,dtype=torch.long))
    fsm.remember_world_command(rows,s['ee_pos'],s['ee_orn'])
    held_position, _ = fsm.last_command_in_world(rows)
    events = fsm.advance(s)
    assert fsm.stage.tolist() == [int(fsm.Stage.GRASP_OBJECT)]*2
    assert not len(events.get('lift_object_plan',[]))
    if stage_name == 'AXIAL_INSERT':
        assert events['grasp_object_plan'].tolist() == [0,1]
        torch.testing.assert_close(fsm.arm_path.current(rows,advance=False)[0],held_position)
    else:
        assert not len(events.get('grasp_object_plan',[]))
    assert fsm.workflow_retries.tolist() == [0,1]
    assert fsm.failure_code.tolist() == [0,0]


@pytest.mark.parametrize('stage_name,phase',[('MOVE_TO_GRASP',0),('AXIAL_INSERT',1)])
def test_transit_and_opening_do_not_test_an_unaligned_or_closed_corridor(monkeypatch,stage_name,phase):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    env,controllers,s = batch(monkeypatch,count=1); fsm = TensorPickFSM(env,controllers)
    g,rows,local = setup_guard(monkeypatch,count=1); fsm.preclose_recovery = g
    fsm.stage.fill_(int(getattr(fsm.Stage,stage_name))); fsm.axial_phase.fill_(phase)
    monkeypatch.setattr(g,'observe',lambda rows,*a: torch.ones(len(rows),dtype=torch.bool))
    fsm.arm_path.install_tensor(rows,s['ee_pos'][:,None],s['ee_orn'][:,None],torch.ones(1,dtype=torch.long))
    fsm.advance(s)
    assert fsm.workflow_retries.item() == 0
    assert fsm.stage.item() == int(getattr(fsm.Stage,stage_name))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_only_front_20mm_controls_corridor_and_cut_edges_are_retained(monkeypatch, device):
    from gr00t.rl.pick.grasp_band import target_band, target_edges
    from gr00t.rl.pick import preclose_recovery
    # No original vertex lies at the band end. Its edge intersections have
    # half-width 14mm; selecting only entry vertices would incorrectly use 5mm.
    points = torch.tensor([[x,y,z] for x in [-.002,.002]
                           for z,w in [(0.,.005),(.1,.05)] for y in [-w,w]],
                          dtype=torch.float64, device=device)[None]
    mask = torch.ones(points.shape[:2], device=device, dtype=torch.bool)
    q = points.new_tensor([[1.,0,0,0]])
    obj = points.new_zeros(1,13); obj[:,3] = 1; obj[:,2] = .2
    s = dict(object_state=obj, ee_pos=points.new_zeros(1,3), ee_orn=q,
             gripper_aperture=points.new_ones(1),
             object_gripper_contact=torch.ones(1,device=device,dtype=torch.bool))
    monkeypatch.setattr(preclose_recovery, 'fingertips_in_tool',
        lambda ap: ap.new_tensor([[[0.,-.03,.1],[0.,.03,.1]]]))
    axis = points.new_tensor([[0.,0,1.]])
    rows = torch.arange(1,device=device)
    g = PrecloseRecoveryGuard(1,device); g.begin(rows,s,points,mask,q,axis)
    topology = target_edges(points, mask)
    for offset, expected in [(0.,False),(.02,False),(.05,True)]:
        obj[:,1] = offset
        world = points+obj[:,:3,None].transpose(1,2)
        low,high,bounds = target_band(world,mask,points.new_zeros(1,3),axis,
                                     points.new_tensor([[0.,1,0]]),topology,s)
        torch.testing.assert_close(high-low, points.new_tensor([.02]))
        torch.testing.assert_close(bounds, points.new_tensor([[offset-.014,offset+.014]]))
        # Planning uses exactly these clipped target side boundaries too.
        from gr00t.rl.pick import straight_insertion, reference_placement
        monkeypatch.setattr(reference_placement, '_open_fingertips',
                            lambda: points.new_tensor([[0.,-.03,.1],[0.,.03,.1]]))
        monkeypatch.setattr(reference_placement, '_open_gripper_points',
                            lambda: points.new_tensor([[0.,-.03,.1],[.01,.03,.1]]))
        monkeypatch.setattr(straight_insertion, 'prism_clearance',
                            lambda g,c,*a: c.new_full(c.shape[:-1], torch.inf))
        _, detail = straight_insertion.plane_side_placement(
            s, world_points=world, points=points, mask=mask, q=q,
            start=s['ee_pos'], axis=axis, obstacle_geometry=object(), target_topology=topology)
        torch.testing.assert_close(detail['start_plane_side_object_edge_m'], bounds)
        # Stage ticks must not construct topology or read tensors onto the host.
        with monkeypatch.context() as scope:
            scope.setattr(torch.Tensor, 'cpu', lambda *a: (_ for _ in ()).throw(AssertionError('runtime host readback')))
            result = g.observe(rows,s,.02)
        assert result.tolist() == [expected]


@pytest.mark.parametrize('contact', [False, True])
@pytest.mark.parametrize('ahead', [False, True])
@pytest.mark.parametrize('region', ['inside', 'partial_A', 'partial_F', 'outside_A', 'outside_F'])
def test_fully_outside_band_stops_regardless_of_contact_or_AF_half_plane(monkeypatch, contact, ahead, region):
    g,rows,s = setup_guard(monkeypatch,count=1)
    offset = dict(inside=0.,partial_A=.03,partial_F=-.03,outside_A=.1,outside_F=-.1)[region]
    s['object_state'][0,:3] = torch.tensor([0.,offset,.2 if ahead else .05])
    s['object_gripper_contact'][0] = contact
    # Deliberately decouple contact from a force threshold: use sensor semantics.
    s['object_finger_forces'].zero_()
    fully = region.startswith('outside')
    assert g.observe(rows,s,.02).tolist() == [fully]
    assert g.fully_outside_corridor.tolist() == [fully]


def test_geometry_close_takes_precedence_over_insertion_timeout(monkeypatch):
    from gr00t.rl.pick.tensor_fsm import TensorPickFSM
    from gr00t.rl.tests.test_pick_tensor_fsm import batch
    env,controllers,s = batch(monkeypatch,count=1); fsm = TensorPickFSM(env,controllers)
    g,rows,local = setup_guard(monkeypatch,count=1); fsm.preclose_recovery = g
    fsm.stage.fill_(int(fsm.Stage.AXIAL_INSERT)); fsm.axial_phase.fill_(2)
    fsm.stage_steps.fill_(fsm.stage_limits[int(fsm.Stage.AXIAL_INSERT)]-1)
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    local['ee_pos'] = fsm.motion_frame.point(rows,s['ee_pos'])
    local['ee_orn'] = fsm.motion_frame.orientation(rows,s['ee_orn'])
    local['object_state'][:,:3] = local['ee_pos']+_quat_rotate(local['ee_orn'],torch.tensor([[0.,.1,.2]]))
    local['object_state'][:,3:7] = local['ee_orn']
    g.insertion_axis[:] = _quat_rotate(local['ee_orn'],torch.tensor([[0.,0,1.]]))
    s['object_state'] = fsm.motion_frame.rigid_state(rows,local['object_state'],to_world=True)
    fsm.arm_path.install_tensor(rows,s['ee_pos'][:,None],s['ee_orn'][:,None],torch.ones(1,dtype=torch.long))
    events = fsm.advance(s)
    assert fsm.stage.item() == int(fsm.Stage.GRASP_OBJECT)
    assert fsm.failure_code.item() == 0
    assert events['grasp_object_plan'].tolist() == [0]
    assert not len(events.get('lift_object_plan',[]))
