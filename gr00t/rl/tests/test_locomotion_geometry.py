"""Locomotion geometry uses deployed defaults, not a frozen gait snapshot."""
from types import SimpleNamespace as NS
import math
import pytest
import torch
from gr00t.rl.robot_control.locomotion_geometry import clip_boxes, GroundClipScene, locomotion_state
from gr00t.rl.robot_control.robot_collision_model import RobotCollisionModel


def model_env():
    model=RobotCollisionModel.__new__(RobotCollisionModel)
    # Independent leg + arm, with a jaw downstream of the arm.
    model.joints=[(0,0,None,None,None),(0,1,None,None,None),(2,2,None,None,None)]
    model.body_indices=torch.arange(4)
    model.nonfoot=torch.tensor([True,False,True,True])
    env=NS(device='cpu',dof_names=['leg','arm','jaw'],arm_joint_ids=torch.tensor([1]),
           _shared_robot_collision_model=model,
           default_dof_pos=torch.tensor([[.1,90.,91.],[.2,92.,93.],[.3,94.,95.]]))
    state=dict(root_states=torch.zeros(3,13),dof_pos=torch.tensor([[5.,6.,7.],[8.,9.,10.],[11.,12.,13.]]))
    return env,state


def test_runtime_defaults_select_owners_without_changing_arm_jaw_or_measured_state():
    env,state=model_env();before=state['dof_pos'].clone();rows=torch.tensor([2,0])
    actual=locomotion_state(env,state,rows)
    torch.testing.assert_close(actual['dof_pos'],torch.tensor([[.3,12.,13.],[.1,6.,7.]]))
    torch.testing.assert_close(state['dof_pos'],before)
    # Reuse must read current effective defaults, not cache their numeric values.
    env.default_dof_pos[:,0]=.7
    torch.testing.assert_close(locomotion_state(env,state,rows)['dof_pos'][:,0],torch.full((2,),.7))


def test_shared_default_tensor_broadcasts_and_arm_only_models_need_no_leg_defaults():
    env,state=model_env();env.default_dof_pos=torch.tensor([[-.4,0.,0.]])
    torch.testing.assert_close(locomotion_state(env,state,torch.tensor([2,0]))['dof_pos'][:,0],torch.full((2,),-.4))
    env=NS(arm_joint_ids=torch.arange(3))
    torch.testing.assert_close(locomotion_state(env,state,torch.tensor([1]))['dof_pos'],state['dof_pos'][1:2])


def boxes():
    signs=torch.tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)],dtype=torch.float64)
    a,b=.37,.21
    rz=torch.tensor([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]],dtype=torch.float64)
    rx=torch.tensor([[1,0,0],[0,math.cos(b),-math.sin(b)],[0,math.sin(b),math.cos(b)]],dtype=torch.float64)
    box=(signs*torch.tensor([.3,.2,.1]))@(rz@rx).T
    return torch.stack([box+torch.tensor([0.,0.,z]) for z in (.04,-.5,1.)])[None]


def test_ground_cut_encloses_exact_clipped_polytope_and_does_not_lift_buried_parts():
    original=boxes();cut,empty,partial=clip_boxes(original,torch.tensor([0.]))
    assert empty.tolist()==[[False,True,False]] and partial.tolist()==[[True,False,False]]
    assert torch.equal(cut[0,2],original[0,2])
    assert cut[...,2].min()==0
    points=[]
    for i in range(8):
        if original[0,0,i,2]>=0:points.append(original[0,0,i])
        for k in (1,2,4):
            j=i^k
            if i<j:
                p,q=original[0,0,i],original[0,0,j]
                if (p[2]<0)!=(q[2]<0):points.append(p+(q-p)*(-p[2]/(q[2]-p[2])))
    origin=cut[0,0,0];edges=torch.stack([cut[0,0,k]-origin for k in (4,2,1)],-1)
    coordinates=torch.linalg.solve(edges,(torch.stack(points)-origin).T).T
    assert ((coordinates>=-1e-9)&(coordinates<=1+1e-9)).all()
    # Translated scene origins retain their own ground plane, not global Z=0.
    moved=original+torch.tensor([100.,-80.,12.])
    shifted,other_empty,_=clip_boxes(moved,torch.tensor([12.]))
    torch.testing.assert_close(shifted,cut+torch.tensor([100.,-80.,12.]))
    assert torch.equal(empty,other_empty)


class RejectScene:
    def clear(self,rows,corners,margin):return torch.zeros(corners.shape[:-2],dtype=torch.bool)
    def clear_pairs(self,rows,corners,margin):
        return torch.zeros((*corners.shape[:-2],2),dtype=torch.bool),torch.zeros(corners.shape[:-2],dtype=torch.bool)
    def clear_distance_margin(self,rows,corners,margin,*,return_pairs=False):
        return self.clear_pairs(rows,corners,margin) if return_pairs else self.clear(rows,corners,margin)


def test_empty_geometry_is_ignored_by_both_pair_and_boolean_query_protocols():
    scene=GroundClipScene(RejectScene(),torch.tensor([0.]));rows=torch.tensor([0]);corners=boxes();margin=torch.zeros(3)
    assert scene.clear(rows,corners,margin).tolist()==[[False,True,False]]
    pairs,strict=scene.clear_pairs(rows,corners,margin)
    assert pairs[0,1].all() and strict.tolist()==[[False,True,False]]
    assert scene.clear_distance_margin(rows,corners,margin).tolist()==[[False,True,False]]
    pairs,strict=scene.clear_distance_margin(rows,corners,margin,return_pairs=True)
    assert pairs[0,1].all() and strict.tolist()==[[False,True,False]]


@pytest.mark.parametrize('phase',['approach','traversal'])
def test_shared_request_uses_default_legs_and_clips_both_goal_and_full_scenes(monkeypatch,phase):
    from gr00t.rl.auto_open import joint_trajectory as planning
    env,state=model_env();env.teleop_arm_joint_limited_targets=torch.ones(3,1)
    # Traversal also records its Cartesian handoff boundary. This fixture
    # starts in joint hold, so provide the measured pose and explicit mode.
    state.update(ee_pos=state['root_states'][:,:3].clone(),
        ee_orn=state['root_states'][:,3:7].clone(),arm_joint_control_mask=torch.ones(3,dtype=torch.bool))
    env.arm_joint_safety_targets=torch.ones(3,1);rows=torch.tensor([2,0]);seen=[]
    def checker(env,local,scene):
        seen.append(local['dof_pos'].clone())
        return NS(corners=boxes()[:,:1].expand(2,4,-1,-1).clone(),nonfoot=env._shared_robot_collision_model.nonfoot)
    monkeypatch.setattr(planning.RobotPoseCollision,'from_env',checker)
    request=planning.make_request(env,state,rows,RejectScene(),torch.zeros(2,1,3),torch.ones(2,1,dtype=torch.bool),
                                 phase=phase,ground_z=torch.tensor([10.,20.]),goal_scene=RejectScene())
    assert isinstance(request.fullscene,GroundClipScene)
    assert request.fullscene.ground.tolist()==[10.,20.]
    assert seen[0][:,0].tolist()==pytest.approx([.3,.1])
    torch.testing.assert_close(request.state['dof_pos'][:,1:],state['dof_pos'][rows,1:])


def test_buried_collider_does_not_extend_crossing_goal_or_terminal_clearance():
    from gr00t.rl.auto_open.traversal_planning import crossing_clearance,traversal_candidates
    c=torch.tensor([[[[x,y,z]for x in(-.5,.5)for y in(-.2,.2)for z in(0.,.5)],
                     [[x,y,z]for x in(-100.,-99.)for y in(-.2,.2)for z in(-2.,-1.)]]])
    active=torch.tensor([[True,False]]);plane=torch.zeros(1,3);forward=torch.tensor([[1.,0.,0.]])
    goals,_=traversal_candidates(c,plane,forward,torch.ones(1),collider_mask=active)
    torch.testing.assert_close(goals[0,0,0],torch.tensor(.601,dtype=goals.dtype))
    torch.testing.assert_close(crossing_clearance(c,plane,forward,active=active),torch.tensor([-.5]))
