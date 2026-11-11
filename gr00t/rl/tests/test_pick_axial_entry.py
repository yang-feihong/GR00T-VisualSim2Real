import math,torch,pytest
from gr00t.rl.pick import insertion,basket_edge_entry,pocket
from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.auto_open.motion_math import _quat_multiply

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_axial_measurement_is_frame_invariant_and_distinct_from_vertical_travel(monkeypatch,device):
 t=lambda x:torch.tensor(x,device=device,dtype=torch.float32)
 monkeypatch.setattr(pocket,'jaw_distal_limits',lambda a:t([[.1,.08]]).expand(len(a),-1))
 pitch=t([70.,85.])*math.pi/180
 q=torch.stack(((pitch/2).cos(),pitch*0,(pitch/2).sin(),pitch*0),-1)
 points=torch.cartesian_prod(t([-.005,.005]),t([-.006,.006]),t([-.007,.007]))[None].expand(2,-1,-1)
 mask=torch.ones(2,8,device=device,dtype=torch.bool)
 ee=t([[0,0,.5]]).expand(2,-1).clone();obj=ee+_quat_rotate(q,t([[.07,0,0]]).expand(2,-1))
 state=dict(ee_pos=ee,ee_orn=q,object_state=torch.cat((obj,q),-1))
 roles=torch.tensor([False,True],device=device);opening=t([math.pi/3]*2)
 d,m=basket_edge_entry.edge_entry_measurement(state,points,mask,opening,roles)
 torch.testing.assert_close(d,t([.035,.015]),atol=1e-7,rtol=0)
 state['ee_pos']=ee+t([0,0,-.01])
 deeper,_=basket_edge_entry.edge_entry_measurement(state,points,mask,opening,roles)
 torch.testing.assert_close(deeper-d,.01*pitch.sin(),atol=1e-7,rtol=0)
 # A10mm world descent is not a10mm jaw-axis insertion for a tilted wrist.
 assert ((deeper-d-.01).abs()>1e-5).all()
 turn=t([[math.cos(.37),0,0,math.sin(.37)]]).expand(2,-1);shift=t([5.,-3.,2.])
 state=dict(ee_pos=_quat_rotate(turn,state['ee_pos'])+shift,ee_orn=_quat_multiply(turn,q),object_state=torch.cat((_quat_rotate(turn,obj)+shift,_quat_multiply(turn,q)),-1))
 rotated,_=basket_edge_entry.edge_entry_measurement(state,points,mask,opening,roles)
 torch.testing.assert_close(rotated,deeper,atol=1e-6,rtol=0)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_full_opening_is_independent_of_object_width_orientation_and_old_margin(device):
 points=torch.randn(12,8,3,device=device)*torch.linspace(.001,.15,12,device=device)[:,None,None]
 mask=torch.ones(12,8,device=device,dtype=torch.bool)
 for c in [.0075,.012,.03]:
  result=insertion.object_opening_angle({},points,mask,clearance_m=c)
  torch.testing.assert_close(result,points.new_full((12,),math.pi/3))
