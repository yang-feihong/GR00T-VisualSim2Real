"""Post-physics acceptance must retain the original convex shape near a frame."""
from types import SimpleNamespace
import torch


def geometry():
    from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
    points=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],dtype=torch.float64)
    corners=torch.tensor([[x,y,z]for x in(0.,1.)for y in(0.,1.)for z in(0.,1.)],dtype=torch.float64)
    model=SimpleNamespace(original_mesh_spec=ConvexParts([points]),
        boxes=lambda a:corners.expand(*a.shape,1,8,3))
    scene=BoxSceneCollision(points.new_tensor([[[.8,.8,.8]]]),torch.eye(3,dtype=points.dtype)[None,None],
                            points.new_full((1,1,3),.05))
    scene.update=lambda state:None
    state=dict(ee_pos=points.new_zeros((1,3)),ee_orn=points.new_tensor([[1.,0.,0.,0.]]),
               gripper_position=points.new_zeros((1,1)),
               root_states=points.new_tensor([[0.,0.,0.,1.,0.,0.,0.]]),dof_pos=points.new_zeros((1,6)))
    return model,scene,state


def test_post_physics_environment_acceptance_uses_original_convex_shape(monkeypatch):
    import gr00t.rl.auto_open.joint_grasp_execution as execution
    from gr00t.rl.auto_open import grasp_capture
    model,scene,state=geometry()
    # This fixture tests the scene mesh adapter, not distal cap coverage.
    from gr00t.rl.auto_open import handle_constraints
    monkeypatch.setattr(handle_constraints,'fingertip_axis_coverage',
        lambda fsm,state,rows:(torch.zeros(len(rows),dtype=torch.bool),None))
    state['handle_finger_contact_forces_w']=state['ee_pos'].new_tensor(
        [[[0.,0.,-2.],[0.,0.,2.]]])
    def surface(normal):
        return SimpleNamespace(query=lambda p:(p.new_zeros(len(p)),p.new_tensor(normal).expand(len(p),3)))
    model.fixed=surface([0.,0.,1.]);model.moving=surface([0.,0.,-1.]);model.pivot=state['ee_pos'].new_zeros(3)
    model.moving_pose=lambda a:state['ee_orn'].expand(len(a),4)
    monkeypatch.setattr(grasp_capture,'closed_handle_capture',lambda model,lever,rows,*a,**kw:torch.zeros(len(rows),dtype=torch.bool))
    fsm=SimpleNamespace(Stage=SimpleNamespace(GRASP_HANDLE=5),mask=lambda stage:torch.ones(1,dtype=torch.bool),
        _handle_contacts=lambda state,rows:(torch.ones((1,2),dtype=torch.bool),torch.full((1,2),2.),state['ee_pos'].new_tensor([[[0.,0.,-.01],[0.,0.,.01]]])),
        joint_grasp_model=model,joint_grasp_scene=scene,joint_grasp_lever=SimpleNamespace(update=lambda state:None),
        env=SimpleNamespace(gripper_joint_ids=torch.tensor([0])),control_joint_speed=lambda *a:torch.zeros(1),
        arm_stability=SimpleNamespace(update=lambda *a:(torch.ones(1,dtype=torch.bool),None,None)),
        grasp_path=SimpleNamespace(complete=lambda rows:torch.ones(len(rows),dtype=torch.bool)),
        grasp_scene_clear=torch.zeros(1,dtype=torch.bool),q_closed=torch.zeros(1),
        record_acceptance=lambda *a,**kw:None,grasp_settle_steps=torch.tensor([9]),
        grasp_bilateral_contact_seen=torch.zeros(1,dtype=torch.bool),grasp_capture_seen=torch.zeros(1,dtype=torch.bool),
        stage_steps=torch.zeros(1,dtype=torch.long))
    assert execution.advance(fsm,state).tolist()==[0]
    assert fsm.grasp_scene_clear.all()
