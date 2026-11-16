from types import SimpleNamespace
import pytest
import torch
from gr00t.rl.tests.test_pick_tensor_fsm import batch
from gr00t.rl.robot_control.execution import TensorCommandBuffers
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.pick.controller import PickStage
from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
from gr00t.rl.pick import pregrasp_search as search
from gr00t.rl.tests.test_pick_grasp_rules import boxes
from gr00t.rl.pick.grasp_rules import placement_profile

@pytest.mark.parametrize('basket',[False,True])
def test_alignment_publishes_unchanged_timeline_despite_error_and_stale_bias(monkeypatch,basket):
 env,controllers,state=batch(monkeypatch)
 if basket:
  for c in controllers:
   c.basket=SimpleNamespace(boxes=torch.zeros(1,8,3));c.object_support_points=torch.zeros(8,3)
 fsm=TensorPickFSM(env,controllers);fsm.stage.fill_(int(PickStage.MOVE_TO_GRASP))
 p=state['ee_pos'][:,None]+state['ee_pos'].new_tensor([[[0,0,.03],[.03,0,.04],[.04,.02,.05]]])
 q=state['ee_orn'][:,None].expand(-1,3,-1).clone()
 fsm.arm_path.install_tensor(fsm.rows,p,q,torch.full((2,),3,dtype=torch.long))
 fsm.target_tracking.offset[:]=.04;fsm.command_compensation.bias[:]=-.20
 def forbidden(*args,**kwargs):raise AssertionError('Alignment must never call Cartesian feedback')
 monkeypatch.setattr(fsm.target_tracking,'apply',forbidden)
 monkeypatch.setattr(fsm.command_compensation,'apply',forbidden)
 state['ee_pos'][:]=10
 for tick in range(6):
  fsm.command(state,TensorCommandBuffers.from_env(env))
  torch.testing.assert_close(fsm.last_ee_command_world,p[:,min(tick,2)])
  torch.testing.assert_close(fsm.last_ee_command_orientation,q[:,min(tick,2)])


def test_pregrasp_publication_rejects_unreachable_path(monkeypatch):
 from gr00t.rl.pick import tensor_planning
 env,controllers,state=batch(monkeypatch);fsm=TensorPickFSM(env,controllers);fsm.stage.fill_(int(PickStage.MOVE_TO_GRASP));planner=TensorPickPlanningCoordinator(controllers)
 calls=[]
 def validate(*args,**kw):
  assert 'feedback_ground_z' not in kw
  calls.append(1)
  return torch.tensor([True,False]),{}
 monkeypatch.setattr(tensor_planning,'validate_pick_pose_path',validate)
 accepted=planner._install_arm_path(fsm,state,fsm.rows,state['ee_pos'][:,None],state['ee_orn'][:,None],torch.ones(2,dtype=torch.long),label='pregrasp')
 assert calls==[1];assert accepted.tolist()==[True,False];assert fsm.failure_code.tolist()==[0,17]


def test_pose_bank_covers_heading_height_tilt_with_bounded_choices(monkeypatch):
 root=torch.zeros(2,13);root[:,3]=1
 state=dict(root_states=root,object_state=root.clone(),ee_pos=torch.zeros(2,3),ee_orn=root[:,3:7])
 state['object_state'][:,:3]=torch.tensor([[.7,.1,.8],[.6,-.1,.8]])
 points=boxes([[.05,.05,.15],[.05,.05,.15]],'cpu');mask=torch.ones(2,8,dtype=torch.bool)
 profile=placement_profile(points,mask,state['object_state'][:,:3],state['object_state'][:,3:7],root[:,2])
 profile['top_allowed'][:]=False;profile['direction_sensitive'][:]=False
 def start(local,cloud,mask,q,*args,**kw):return local['object_state'][:,:3]-torch.tensor([.15,0,0]),{}
 monkeypatch.setattr(search,'insertion_start',start)
 nominal_q=torch.tensor([[2**-.5,2**-.5,0,0]]).expand(2,-1)
 p,q,allowed=search.pose_candidates(state,points,mask,root[:,2],nominal_q,profile,None,None,.08)
 assert p.shape==(2,135,3);assert q.shape==(2,135,4);assert allowed.all()
 assert (p[:,:,2].amax(1)-p[:,:,2].amin(1)>.05).all()
 axes=search._quat_rotate(q,torch.tensor([1.,0,0]))
 assert (axes[:,:,2].abs().amax(1)>.1).all()
 assert (axes[:,:,1].abs().amax(1)>.5).all()
 profile['direction_sensitive'][:]=True;profile['direction_sensitive_two_axis'][:]=False
 _,_,sensitive=search.pose_candidates(state,points,mask,root[:,2],nominal_q,profile,None,None,.08)
 # Two allowed headings and four support-frame wrists occupy these slots.
 assert sensitive[:,:10].all()
 assert sensitive[:,10:30].all()
 assert not sensitive[:,30:40].any()
 assert sensitive[:,40:45].all()

@pytest.mark.parametrize('reachable,route_valid',[(False,False),(True,False),(True,True)])
def test_search_never_accepts_a_filtered_endpoint_without_a_valid_route(monkeypatch,reachable,route_valid):
 root=torch.zeros(1,13);root[:,3]=1
 state=dict(root_states=root,object_state=root.clone(),ee_pos=torch.zeros(1,3),ee_orn=root[:,3:7],arm_joint_positions=torch.zeros(1,6))
 p=torch.zeros(1,135,3);p[0,:,0]=torch.arange(135)*.001
 q=root[:,None,3:7].expand(-1,135,-1);allowed=torch.ones(1,135,dtype=torch.bool)
 monkeypatch.setattr(search,'pose_candidates',lambda *a,**kw:(p,q,allowed))
 calls=[]
 def solve(*a,**kw):
  calls.append('inverse');errors=torch.full((1,135,3),1.)
  if reachable:errors[:,7]=0
  return SimpleNamespace(position_error=errors,orientation_error=torch.zeros_like(errors),arm_joint_positions=torch.zeros(1,135,6))
 monkeypatch.setattr(search,'solve_pose_grid',solve)
 class Scene:
  def select(self,rows):return self
 scene=Scene();collision=SimpleNamespace(gripper_clearance=lambda g,p,q,**kw:torch.ones(p.shape[:2]))
 def route(local,end,end_q,*a,**kw):
  calls.append('route');return torch.stack((local['ee_pos'],end),1),torch.stack((local['ee_orn'],end_q),1),torch.full((len(end),),2),torch.ones(len(end),dtype=torch.bool)
 monkeypatch.setattr(search,'plan_ee_path',route)
 monkeypatch.setattr(search,'validate_pick_pose_path',lambda p,*a,**kw:(torch.full((len(p),),route_valid),{}))
 _,report=search.search_pregrasp(state,torch.zeros(1,8,3),torch.ones(1,8,dtype=torch.bool),torch.zeros(1),root[:,3:7],{},torch.tensor([[-3.,3.]]*6),collision,scene,.02,capacity=32)
 assert calls.count('inverse')==1
 assert calls.count('route')==int(reachable)
 assert bool(report['pregrasp_position_search_found'][0])==reachable
 assert bool(report['transit_collision_free_route_found'][0])==(reachable and route_valid)
 if reachable and route_valid:assert report['pregrasp_selected_candidate'].tolist()==[7]
 else:assert report['pregrasp_selected_candidate'].tolist()==[-1]
