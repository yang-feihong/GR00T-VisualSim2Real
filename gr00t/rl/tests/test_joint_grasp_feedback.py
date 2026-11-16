"""EE and aperture corrections share the same obstacle admission check."""
from types import SimpleNamespace
import torch


def test_force_adjustment_checks_published_aperture(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp_execution as execution
    target=torch.zeros(2,3)
    orientation=torch.tensor([[1.,0.,0.,0.]]).expand(2,4)
    def boxes(model,p,q,a):
        result=torch.zeros(len(a),1,8,3,dtype=a.dtype)
        result[...,0]=a[:,None,None]
        return result
    monkeypatch.setattr(execution,'world_boxes',boxes)
    def clear(rows,corners,margin):
        # The nominal aperture is clear. Closing by .001 rad is blocked for row 0.
        return ((rows!=0)|(corners[:,0,0,0]<=-.1995))[:,None]
    scene=SimpleNamespace(update=lambda state:None,clear=clear)
    bank=SimpleNamespace(index=torch.zeros(2,dtype=torch.long),length=torch.ones(2,dtype=torch.long),
        current=lambda rows,advance:(target.clone(),orientation.clone()),complete=lambda rows:torch.ones(len(rows),dtype=torch.bool))
    result={}
    fsm=SimpleNamespace(Stage=SimpleNamespace(GRASP_HANDLE=5),mask=lambda stage:torch.ones(2,dtype=torch.bool),
        _base_hold_command=lambda *args:None,grasp_path=bank,grasp_aperture_path=torch.full((2,1),-.2),
        _handle_contacts=lambda state,rows:(torch.ones(2,2,dtype=torch.bool),torch.ones(2,2),torch.zeros(2,2,3)),
        grasp_force_offset=torch.zeros(2,3),grasp_force_angle_offset=torch.zeros(2),
        q_open=torch.full((2,),-1.),q_closed=torch.zeros(2),joint_grasp_model=None,joint_grasp_scene=scene,
        arm_pose_target=lambda rows,p,q,b:result.update(position=p.clone()),
        gripper_target=lambda rows,a,b:result.update(angle=a.clone()),grasp_scene_clear=torch.ones(2,dtype=torch.bool))
    state=dict(dt=.02,handle_finger_contact_forces_w=torch.ones(2,2,3),gripper_position=torch.full((2,1),-.2),ee_pos=target,ee_orn=orientation)
    execution.command(fsm,state,None)
    assert torch.allclose(result['angle'],torch.tensor([-.2,-.199]))
    assert torch.equal(result['position'][0],torch.zeros(3))
    assert (result['position'][1]>0).all()


def test_acceptance_checks_post_physics_pose(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp_execution as execution
    monkeypatch.setattr(execution,'world_boxes',lambda model,p,q,a:p[:,None,None,:].expand(-1,1,8,-1))
    def mesh(normal):
        return SimpleNamespace(query=lambda p:(torch.zeros(len(p)),torch.tensor([normal],dtype=p.dtype).expand(len(p),3)))
    model=SimpleNamespace(fixed=mesh([0.,0.,1.]),moving=mesh([0.,0.,-1.]),pivot=torch.zeros(3),
        moving_pose=lambda angles:torch.tensor([[1.,0.,0.,0.]],dtype=angles.dtype).expand(len(angles),4))
    scene=SimpleNamespace(update=lambda state:None,clear=lambda rows,corners,margin:(corners[:,0,0,0]<.5)[:,None])
    fsm=SimpleNamespace(Stage=SimpleNamespace(GRASP_HANDLE=5),mask=lambda stage:torch.ones(1,dtype=torch.bool),
        _handle_contacts=lambda state,rows:(torch.ones(1,2,dtype=torch.bool),torch.full((1,2),2.),torch.tensor([[[0.,0.,-.01],[0.,0.,.01]]])),
        stage_steps=torch.tensor([20]),
        joint_grasp_model=model,
        env=SimpleNamespace(gripper_joint_ids=torch.tensor([0])),control_joint_speed=lambda *args:torch.zeros(1),
        arm_stability=SimpleNamespace(update=lambda *args:(torch.ones(1,dtype=torch.bool),None,None)),
        grasp_path=SimpleNamespace(complete=lambda rows:torch.ones(len(rows),dtype=torch.bool)),
        joint_grasp_scene=scene,grasp_scene_clear=torch.ones(1,dtype=torch.bool),
        record_acceptance=lambda *args,**kwargs:None,grasp_settle_steps=torch.tensor([9]),
        grasp_bilateral_contact_seen=torch.zeros(1,dtype=torch.bool),grasp_preclose_height_world=torch.zeros(1))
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
