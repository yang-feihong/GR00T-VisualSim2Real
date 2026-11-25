from types import SimpleNamespace
import pytest,torch
@pytest.mark.parametrize('blocker',['scene','handle'])
@pytest.mark.parametrize('bad_inverse',[False,True])
def test_geometric_reject_cannot_reach_inverse_but_other_owner_is_fully_checked(monkeypatch,blocker,bad_inverse):
 import gr00t.rl.auto_open.grasp_feedback as m
 from gr00t.rl.robot_control import pose_planning
 n=2;rows=torch.arange(n);f=m.CoupledGraspFeedback(n,'cpu');d=torch.float64
 state=dict(ee_pos=torch.zeros(n,3,dtype=d),ee_orn=torch.tensor([[1.,0.,0.,0.]]*n,dtype=d),gripper_position=torch.zeros(n,1,dtype=d),root_states=torch.tensor([[0.,0.,.5,1.,0.,0.,0.],[1.,0.,.5,1.,0.,0.,0.]],dtype=d),dof_pos=torch.zeros(n,6,dtype=d))
 monkeypatch.setattr(m,'original_hand_scene',lambda model,scene:scene)
 monkeypatch.setattr(m,'world_boxes',lambda model,p,q,a:p[:,None,None].expand(-1,1,8,-1))
 def pairs(rows,corners,margin):
  clear=(rows!=0)if blocker=='scene'else torch.ones(len(rows),dtype=torch.bool)
  return clear[:,None],torch.ones(len(rows),1,dtype=torch.bool)
 scene=SimpleNamespace(update=lambda state:None,clear_pairs=pairs)
 def gaps(rows,model,p,q,a,**kw):
  gap=torch.where(rows==0,p.new_full((len(rows),),-.001),p.new_full((len(rows),),.002))if blocker=='handle'else p.new_full((len(rows),),.002)
  return gap,gap,torch.zeros_like(p),torch.zeros_like(p)
 calls=[]
 def inverse(p,q,**kw):
  calls.append(kw['base_position_world'][:,0].clone())
  error=torch.zeros_like(p)
  if bad_inverse:error[p[:,0]>.003,0]=.04
  return SimpleNamespace(position_error=error,orientation_error=torch.zeros_like(p))
 monkeypatch.setattr(pose_planning,'solve_pose_targets',inverse)
 fsm=SimpleNamespace(joint_grasp_scene=scene,joint_grasp_model=object(),joint_grasp_lever=SimpleNamespace(update=lambda state:None,gaps=gaps),grasp_feedback_joint_ids=torch.arange(6),grasp_feedback_joint_limits=torch.tensor([[-3.,3.]]*6))
 f.observe(fsm,state,rows);f.elapsed[:]=2.
 p=state['ee_pos'].clone();p[:,0]=.006
 result=f.safe_segment(fsm,state,rows,p,state['ee_orn'],state['gripper_position'][:,0],.02)
 assert result.tolist()==[False,not bad_inverse]
 assert len(calls)==1 and len(calls[0])==5 and (calls[0]==1.).all()
 assert f.last_inverse_evaluated.tolist()==[False,True]
