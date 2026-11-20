import math
import torch
from gr00t.rl.pick.pregrasp_search import pose_candidates


def test_mixed_mode_batch_matches_separate_coordinate_construction():
    ref=torch.zeros(1,dtype=torch.float64)
    points=torch.cartesian_prod(ref.new_tensor([-.02,.02]),ref.new_tensor([-.02,.02]),ref.new_tensor([-.02,.02]))[None].expand(2,-1,-1).clone()
    mask=torch.ones(2,8,dtype=torch.bool);root=ref.new_zeros(2,13);root[:,3]=1;root[1,:3]=ref.new_tensor([4.,-7.,0.])
    obj=root.clone();obj[0,:3]+=ref.new_tensor([.7,0.,.6]);obj[1,:3]+=ref.new_tensor([.7,0.,.05])
    state=dict(root_states=root,object_state=obj);profile=dict(top_allowed=torch.tensor([False,True]),direction_sensitive=torch.tensor([False,False]),direction_sensitive_two_axis=torch.tensor([False,False]),top_long_axis_graspable_size=torch.tensor([True,True]),top_short_axis_graspable_size=torch.tensor([True,True]))
    q=ref.new_tensor([[1.,0.,0.,0.],[math.sqrt(.5),0.,math.sqrt(.5),0.]])
    diag={};p,orientation,allowed=pose_candidates(state,points,mask,ref.new_zeros(2),q,profile,None,object(),diagnostics=diag)
    for i in range(2):
        separate={};a,b,c=pose_candidates({k:v[i:i+1] for k,v in state.items()},points[i:i+1],mask[i:i+1],ref.new_zeros(1),q[i:i+1],{k:v[i:i+1] for k,v in profile.items()},None,object(),diagnostics=separate)
        torch.testing.assert_close(p[i:i+1],a,atol=1e-9,rtol=0,equal_nan=True)
        torch.testing.assert_close(orientation[i:i+1],b,atol=1e-12,rtol=0)
        assert torch.equal(allowed[i:i+1],c)
        torch.testing.assert_close(diag['pregrasp_grid_y_rx_ry_rz'][i:i+1],separate['pregrasp_grid_y_rx_ry_rz'],atol=1e-9,rtol=0,equal_nan=True)
