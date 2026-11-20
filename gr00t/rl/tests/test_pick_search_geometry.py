from types import SimpleNamespace
import torch

from gr00t.rl.pick import pregrasp_search as search
from gr00t.rl.robot_control import ee_planning
from gr00t.rl.robot_control import pose_planning
from gr00t.rl.utils import b2z1_asset

def profile(n,top):
 return dict(top_allowed=torch.full((n,),top),direction_sensitive=torch.zeros(n,dtype=torch.bool),top_long_axis_world_xy=torch.tensor([[1.,0]]).expand(n,-1),top_long_m=torch.full((n,),.06),object_height_m=torch.full((n,),.12),top_long_axis_graspable_size=torch.ones(n,dtype=torch.bool),top_short_axis_graspable_size=torch.ones(n,dtype=torch.bool))


def test_every_admitted_mode_and_perturbation_stays_at_least_30cm_above_local_ground(monkeypatch):
 root=torch.zeros(2,13);root[:,3]=1;root[1,2]=2
 obj=root.clone();obj[:,:3]+=torch.tensor([.6,0,.1])
 state=dict(root_states=root,object_state=obj,ee_pos=torch.zeros(2,3),ee_orn=root[:,3:7])
 monkeypatch.setattr(b2z1_asset,'read_arm_mount',lambda:((.2,0.,.1),0.))
 ground=torch.tensor([0.,2.])
 for top,q in [(True,torch.tensor([[2**-.5,0,2**-.5,0]])),(False,torch.tensor([[1.,0,0,0]]))]:
  p,_,allowed=search.pose_candidates(state,torch.cartesian_prod(*[torch.tensor([-.01,.01])]*3)[None].expand(2,-1,-1),torch.ones(2,8,dtype=torch.bool),ground,q.expand(2,-1),profile(2,top),None,None)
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
