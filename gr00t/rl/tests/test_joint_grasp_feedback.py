"""EE and aperture corrections share the same obstacle admission check."""
from types import SimpleNamespace
import torch
import pytest


@pytest.fixture(autouse=True)
def abstract_scene_adapter(monkeypatch):
    from gr00t.rl.tests.joint_grasp_test_support import install_abstract_hand_scene_adapter
    install_abstract_hand_scene_adapter(monkeypatch)


def test_execution_keeps_last_safe_command_when_correction_is_blocked():
    import gr00t.rl.auto_open.joint_grasp_execution as execution
    from gr00t.rl.tests.test_coupled_grasp_feedback import fixture
    feedback,model,state=fixture()
    feedback.observe=lambda *args:None
    feedback.safe_segment=lambda fsm,state,rows,*args:torch.zeros_like(rows,dtype=torch.bool)
    target=torch.tensor([[.002,.001,.003]])
    bank=SimpleNamespace(index=torch.tensor([1]),length=torch.tensor([3]),
        current=lambda rows,advance:(target,state['ee_orn']),complete=lambda rows:torch.zeros(len(rows),dtype=torch.bool))
    result={}
    contacts=torch.zeros(1,2,3);contacts[:,1]=torch.tensor([.1,0.,.06])
    fsm=SimpleNamespace(Stage=SimpleNamespace(GRASP_HANDLE=5),mask=lambda stage:torch.ones(1,dtype=torch.bool),
        _base_hold_command=lambda *args:None,grasp_path=bank,grasp_aperture_path=torch.tensor([[-.4,-.396,-.39]]),
        grasp_feedback=feedback,grasp_closure_start=torch.tensor([1]),q_closed=torch.zeros(1),q_open=torch.tensor([-1.]),
        _handle_contacts=lambda *args:(torch.tensor([[True,False]]),torch.tensor([[2.,0.]]),contacts),
        joint_grasp_model=model,arm_pose_target=lambda rows,p,q,b:result.update(position=p.clone()),
        gripper_target=lambda rows,a,b:result.update(angle=a.clone()))
    state['dt']=.02
    execution.command(fsm,state,None)
    torch.testing.assert_close(result['position'],state['ee_pos'].float())
    torch.testing.assert_close(result['angle'],state['gripper_position'][:,0].float())
    assert bank.index.item()==1


def test_acceptance_checks_post_physics_pose(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp_execution as execution
    monkeypatch.setattr(execution,'world_boxes',lambda model,p,q,a:p[:,None,None,:].expand(-1,1,8,-1))
    monkeypatch.setattr('gr00t.rl.auto_open.grasp_capture.closed_handle_capture',lambda model,lever,rows,*args,**kwargs:torch.zeros(len(rows),dtype=torch.bool))
    def mesh(normal):
        return SimpleNamespace(query=lambda p:(torch.zeros(len(p)),torch.tensor([normal],dtype=p.dtype).expand(len(p),3)))
    model=SimpleNamespace(fixed=mesh([0.,0.,1.]),moving=mesh([0.,0.,-1.]),pivot=torch.zeros(3),
        moving_pose=lambda angles:torch.tensor([[1.,0.,0.,0.]],dtype=angles.dtype).expand(len(angles),4))
    scene=SimpleNamespace(update=lambda state:None,clear=lambda rows,corners,margin:(corners[:,0,0,0]<.5)[:,None])
    fsm=SimpleNamespace(Stage=SimpleNamespace(GRASP_HANDLE=5),mask=lambda stage:torch.ones(1,dtype=torch.bool),
        _handle_contacts=lambda state,rows:(torch.ones(1,2,dtype=torch.bool),torch.full((1,2),2.),torch.tensor([[[0.,0.,-.01],[0.,0.,.01]]])),
        stage_steps=torch.tensor([20]),
        joint_grasp_model=model,joint_grasp_lever=SimpleNamespace(update=lambda state:None),q_closed=torch.zeros(1),grasp_capture_seen=torch.zeros(1,dtype=torch.bool),
        env=SimpleNamespace(gripper_joint_ids=torch.tensor([0])),control_joint_speed=lambda *args:torch.zeros(1),
        arm_stability=SimpleNamespace(update=lambda *args:(torch.ones(1,dtype=torch.bool),None,None)),
        grasp_path=SimpleNamespace(complete=lambda rows:torch.ones(len(rows),dtype=torch.bool)),
        joint_grasp_scene=scene,grasp_scene_clear=torch.ones(1,dtype=torch.bool),
        record_acceptance=lambda *args,**kwargs:None,grasp_settle_steps=torch.tensor([9]),
        grasp_bilateral_contact_seen=torch.zeros(1,dtype=torch.bool))
    state=dict(ee_pos=torch.tensor([[1.,0.,0.]]),ee_orn=torch.tensor([[1.,0.,0.,0.]]),gripper_position=torch.zeros(1,1))
    # A clear previous command frame must not admit a colliding post-physics frame.
    assert not len(execution.advance(fsm,state))
    assert fsm.grasp_settle_steps.item()==0
    state['ee_pos'][:]=0;fsm.grasp_settle_steps[:]=9
    assert execution.advance(fsm,state).tolist()==[0]

    # A contact from the preceding frame cannot complete a stable-contact streak.
    fsm.grasp_settle_steps[:]=9
    fsm._handle_contacts=lambda state,rows:(torch.tensor([[True,False]]),torch.tensor([[2.,0.]]),torch.tensor([[[0.,0.,-.01],[0.,0.,.01]]]))
    assert not len(execution.advance(fsm,state))
    assert fsm.grasp_settle_steps.item()==0
    fsm._handle_contacts=lambda state,rows:(torch.ones(1,2,dtype=torch.bool),torch.full((1,2),2.),torch.tensor([[[0.,0.,-.01],[0.,0.,.01]]]))
    for step in range(9):
        assert not len(execution.advance(fsm,state))
    assert execution.advance(fsm,state).tolist()==[0]


def test_admitted_recenter_holds_both_aperture_and_joint_route_clock():
    import gr00t.rl.auto_open.joint_grasp_execution as execution
    from gr00t.rl.tests.test_coupled_grasp_feedback import fixture
    feedback,model,state=fixture();state['dt']=.02
    feedback.initialized[:]=True;feedback.closing[:]=True
    feedback.position[:]=torch.tensor([[0.,0.,.0012]])
    feedback.offset[:]=feedback.position;feedback.orientation[:]=state['ee_orn'];feedback.angle[:]=-.4
    feedback.observe=lambda *args:None
    feedback.safe_segment=lambda fsm,state,rows,*args:torch.ones_like(rows,dtype=torch.bool)
    bank=SimpleNamespace(index=torch.tensor([1]),length=torch.tensor([3]),
        current=lambda rows,advance:(torch.zeros(1,3),state['ee_orn']),
        complete=lambda rows:torch.zeros(len(rows),dtype=torch.bool))
    sent={}
    fsm=SimpleNamespace(Stage=SimpleNamespace(GRASP_HANDLE=5),mask=lambda stage:torch.ones(1,dtype=torch.bool),
        _base_hold_command=lambda *args:None,grasp_path=bank,
        grasp_aperture_path=torch.tensor([[-.4,-.396,-.39]]),grasp_feedback=feedback,
        grasp_closure_start=torch.tensor([1]),q_closed=torch.zeros(1),q_open=torch.tensor([-1.]),
        _handle_contacts=lambda *args:(torch.zeros(1,2,dtype=torch.bool),torch.zeros(1,2),torch.full((1,2,3),torch.nan)),
        joint_grasp_model=model,arm_pose_target=lambda rows,p,q,b:sent.update(position=p),
        gripper_target=lambda rows,a,b:sent.update(aperture=a))
    execution.command(fsm,state,None)
    assert bank.index.item()==1 and feedback.pause_route.item()
    torch.testing.assert_close(sent['aperture'],torch.tensor([-.4]))
    torch.testing.assert_close(sent['position'],torch.tensor([[0.,0.,.00096]]))


def test_execution_sends_shortened_feedback_and_holds_nominal_route_clock():
    import gr00t.rl.auto_open.joint_grasp_execution as execution
    from gr00t.rl.tests.test_coupled_grasp_feedback import fixture
    feedback,model,state=fixture();state['dt']=.02
    feedback.initialized[:]=True;feedback.closing[:]=True
    feedback.position[:]=state['ee_pos'];feedback.orientation[:]=state['ee_orn'];feedback.angle[:]=-.4
    feedback.observe=lambda *args:None
    feedback.safe_segment=lambda fsm,state,rows,p,q,a,dt:a<=-.399
    bank=SimpleNamespace(index=torch.tensor([1]),length=torch.tensor([3]),
        current=lambda rows,advance:(torch.zeros(1,3),state['ee_orn']),
        complete=lambda rows:torch.zeros(len(rows),dtype=torch.bool))
    sent={}
    fsm=SimpleNamespace(Stage=SimpleNamespace(GRASP_HANDLE=5),mask=lambda stage:torch.ones(1,dtype=torch.bool),
        _base_hold_command=lambda *args:None,grasp_path=bank,
        grasp_aperture_path=torch.tensor([[-.4,-.396,-.39]]),grasp_feedback=feedback,
        grasp_closure_start=torch.tensor([1]),q_closed=torch.zeros(1),q_open=torch.tensor([-1.]),
        _handle_contacts=lambda *args:(torch.tensor([[True,False]]),torch.tensor([[2.,0.]]),torch.zeros(1,2,3)),
        joint_grasp_model=model,arm_pose_target=lambda rows,p,q,b:sent.update(position=p),
        gripper_target=lambda rows,a,b:sent.update(aperture=a))
    execution.command(fsm,state,None)
    assert bank.index.item()==1 and feedback.pause_route.item()
    torch.testing.assert_close(sent['aperture'],torch.tensor([-.3991]))
    assert sent['aperture'].item()>=-.4


def test_handle_contact_accepts_real_surface_beyond_18mm_and_keeps_other_gates():
    from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = torch.device('cpu')
    fsm.handle_body_idx = 0
    fsm.handle_center_local = torch.zeros(4, 3)
    fsm.handle_axis_local = torch.tensor([[1., 0., 0.]]).expand(4, -1)
    fsm.handle_half_length = torch.full((4,), .05)
    body = torch.zeros(4, 1, 7)
    body[:, :, 3] = 1.
    points = torch.tensor([[[0., .024, 0.], [0., -.024, 0.]]]).repeat(4, 1, 1)
    forces = torch.tensor([[[0., 2., 0.], [0., -2., 0.]]]).repeat(4, 1, 1)
    forces[1, 0, 1] = .5
    points[2, 0, 0] = float('nan')
    points[3, 0, 0] = .060
    state = dict(handle_finger_contact_forces_w=forces,
                 handle_finger_contact_points_w=points, door_body_state_w=body)
    present, norms, measured = fsm._handle_contacts(state, torch.arange(4))
    assert present.tolist() == [[True, True], [False, True], [False, True], [False, True]]
    torch.testing.assert_close(norms, torch.tensor([[2., 2.], [0., 2.], [0., 2.], [0., 2.]]))
    torch.testing.assert_close(measured, points, equal_nan=True)


def test_zero_contact_closed_capture_completes_grasp(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp_execution as execution
    from gr00t.rl.tests.test_joint_grasp_capture import fixture
    model,lever,p,q=fixture()
    model.fixed=SimpleNamespace(query=lambda x:(x[:,0]*0,torch.zeros_like(x)))
    model.moving=SimpleNamespace(query=lambda x:(x[:,0]*0,torch.zeros_like(x)))
    lever.update=lambda state:None
    monkeypatch.setattr(execution,'world_boxes',lambda model,p,q,a:p[:,None,None,:].expand(-1,1,8,-1))
    fsm=SimpleNamespace(Stage=SimpleNamespace(GRASP_HANDLE=5),mask=lambda stage:torch.ones(1,dtype=torch.bool),
        _handle_contacts=lambda state,rows:(torch.zeros(1,2,dtype=torch.bool),torch.zeros(1,2),torch.full((1,2,3),torch.nan)),
        stage_steps=torch.tensor([20]),joint_grasp_model=model,joint_grasp_lever=lever,
        q_closed=torch.zeros(1),env=SimpleNamespace(gripper_joint_ids=torch.tensor([0])),
        control_joint_speed=lambda *args:torch.zeros(1),
        arm_stability=SimpleNamespace(update=lambda *args:(torch.ones(1,dtype=torch.bool),None,None)),
        grasp_path=SimpleNamespace(complete=lambda rows:torch.ones(len(rows),dtype=torch.bool)),
        joint_grasp_scene=SimpleNamespace(update=lambda state:None,clear=lambda rows,corners,margin:torch.ones(len(rows),1,dtype=torch.bool)),
        grasp_scene_clear=torch.ones(1,dtype=torch.bool),record_acceptance=lambda *args,**kwargs:None,
        grasp_settle_steps=torch.tensor([9]),grasp_bilateral_contact_seen=torch.zeros(1,dtype=torch.bool),
        grasp_capture_seen=torch.zeros(1,dtype=torch.bool))
    state=dict(ee_pos=p,ee_orn=q,gripper_position=torch.zeros(1,1))
    assert execution.advance(fsm,state).tolist()==[0]
    assert fsm.grasp_capture_seen.item()
    assert not fsm.grasp_bilateral_contact_seen.item()
    # Closed outside the jaws, or enclosed with jaws still open, cannot pass.
    for shift,angle in ((.2,0.),(0.,-.1)):
        state['ee_pos'][:,0]=shift;state['gripper_position'][:]=angle
        fsm.grasp_settle_steps[:]=9
        assert not len(execution.advance(fsm,state))
