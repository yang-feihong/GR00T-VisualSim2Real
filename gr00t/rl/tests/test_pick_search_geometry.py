from types import SimpleNamespace
import torch

from gr00t.rl.robot_control.precision import planning_tensor, command_tensor
from gr00t.rl.pick import pregrasp_search as search
from gr00t.rl.robot_control import ee_planning
from gr00t.rl.robot_control import pose_planning
from gr00t.rl.utils import b2z1_asset

def profile(n,top):
 return dict(top_allowed=torch.full((n,),top),direction_sensitive=torch.zeros(n,dtype=torch.bool),top_long_axis_world_xy=torch.tensor([[1.,0]]).expand(n,-1),top_long_m=torch.full((n,),.06),object_height_m=torch.full((n,),.12),top_long_axis_graspable_size=torch.ones(n,dtype=torch.bool),top_short_axis_graspable_size=torch.ones(n,dtype=torch.bool))

def test_axial_coverage_follows_mount_height_without_moving_insertion_line(monkeypatch):
 root=torch.zeros(2,13);root[:,3]=1;root[:,2]=torch.tensor([.5,.7]);root[:,0]=torch.tensor([0.,3.])
 state=dict(root_states=root,object_state=root.clone(),ee_pos=torch.zeros(2,3),ee_orn=root[:,3:7])
 monkeypatch.setattr(b2z1_asset,'read_arm_mount',lambda:((.2,0.,.1),0.))
 def start(s,*a,**kw):return s['root_states'][:,:3]*torch.tensor([1.,1.,0.])+torch.tensor([.5,0.,.3]),{}
 monkeypatch.setattr(search,'insertion_start',start)
 q=torch.tensor([[2**-.5,0,2**-.5,0]]).expand(2,-1)
 p,_,allow=search.pose_candidates(state,torch.zeros(2,8,3),torch.ones(2,8,dtype=torch.bool),torch.zeros(2),q,profile(2,True),None,None,.08)
 p=p.reshape(2,27,5,3)
 torch.testing.assert_close(p[:,0,1,2],planning_tensor(torch.tensor([(.3+.5+.1+.1035)/2,(.3+.7+.1+.1035)/2])))
 torch.testing.assert_close(p[:,0,:3,:2],p[:,0,:1,:2].expand(-1,3,-1))
 torch.testing.assert_close(p[1,0,1,2]-p[0,0,1,2],planning_tensor(torch.tensor(.1)))
 assert p.numel()==2*135*3

def test_every_admitted_mode_and_perturbation_stays_at_least_30cm_above_local_ground(monkeypatch):
 root=torch.zeros(2,13);root[:,3]=1
 state=dict(root_states=root,object_state=root.clone(),ee_pos=torch.zeros(2,3),ee_orn=root[:,3:7])
 monkeypatch.setattr(b2z1_asset,'read_arm_mount',lambda:((.2,0.,.1),0.))
 ground=torch.tensor([0.,2.])
 def start(s,*a,**kw):return s['root_states'][:,:3]+torch.tensor([.5,0.,.1]),{}
 monkeypatch.setattr(search,'insertion_start',start)
 for top,q in [(True,torch.tensor([[2**-.5,0,2**-.5,0]])),(False,torch.tensor([[1.,0,0,0]]))]:
  p,_,allowed=search.pose_candidates(state,torch.zeros(2,8,3),torch.ones(2,8,dtype=torch.bool),ground,q.expand(2,-1),profile(2,top),None,None,.08)
  below = p[:,:,2] < ground[:,None]+.30-1e-6
  assert not (allowed & below).any()

def test_colliding_edges_do_not_spend_inverse_requests(monkeypatch):
 p=torch.tensor([[0.,0.,.5]]);q=torch.tensor([[1.,0,0,0]])
 state=dict(ee_pos=p,ee_orn=q,root_states=torch.zeros(1,13),arm_joint_positions=torch.zeros(1,6))
 def forbidden(*a,**kw):raise AssertionError('A colliding edge cannot contribute a route')
 monkeypatch.setattr(pose_planning,'validate_pose_path',forbidden)
 collision=SimpleNamespace(gripper_clearance=lambda g,p,q,**kw:p.new_full(p.shape[:2],-1.))
 ok=ee_planning.check_edges(state,p,q,p+torch.tensor([.1,0,0]),q,None,collision,None)
 assert not ok.any()


def test_final_grip_location_variation_preserves_insertion_alignment_for_every_wrist(monkeypatch):
 root=torch.zeros(1,13);root[:,3]=1
 state=dict(root_states=root,object_state=root.clone(),ee_pos=torch.zeros(1,3),ee_orn=root[:,3:7])
 # Keep the target near the mocked reference pose when testing width coverage.
 state['object_state'][:,:3]=torch.tensor([.5,0.,.8])
 monkeypatch.setattr(b2z1_asset,'read_arm_mount',lambda:((.2,0.,.1),0.))
 def start(s,*a,**kw):return s['root_states'][:,:3]+torch.tensor([.5,0.,.8]),{}
 monkeypatch.setattr(search,'insertion_start',start)
 cloud=torch.cartesian_prod(torch.tensor([-.03,.03]),torch.tensor([-.02,.02]),torch.tensor([-.08,.08]))[None]
 for top,qq in [(True,[2**-.5,0,2**-.5,0]),(False,[2**-.5,2**-.5,0,0])]:
  p,q,_=search.pose_candidates(state,cloud,torch.ones(1,8,dtype=torch.bool),torch.zeros(1),torch.tensor([qq]),profile(1,top),None,None,.08)
  p=p.reshape(1,27,5,3);q=q.reshape(1,27,5,4)[:,:,0]
  from gr00t.rl.pick.insertion import nominal_insertion_direction
  axis=nominal_insertion_direction(q.flatten(0,1)).reshape(1,27,3)
  for slot in [3,4]:
   delta=p[:,:,slot]-p[:,:,1]
   torch.testing.assert_close((delta*axis).sum(-1),planning_tensor(torch.zeros(1,27)),atol=1e-7,rtol=0)
  assert (p[:,:,[3,4]]-p[:,:,1:2]).norm(dim=-1).amax()>.005
