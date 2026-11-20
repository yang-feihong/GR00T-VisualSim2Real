import torch
from gr00t.rl.auto_open.linear_yaw_sequence import sample_linear_yaw_sequence


def sample(mask,direction=1,seed=4,angles=None,lengths=None):
    n,a,y=mask.shape
    angles=torch.arange(a,dtype=torch.float64)[None].expand(n,-1) if angles is None else angles
    return sample_linear_yaw_sequence(angles,torch.linspace(-180,180,y,dtype=torch.float64),mask,
        torch.full((n,),a,dtype=torch.long) if lengths is None else lengths,direction=direction,
        generator=torch.Generator().manual_seed(seed),max_batch=3)


def test_constant_is_allowed_when_it_is_the_only_line():
    mask=torch.zeros(1,4,9,dtype=torch.bool);mask[:,:,2]=True
    r=sample(mask)
    assert r['valid'].item()
    assert (r['yaw_deg']==-90).all()
    assert r['slope_deg_per_door_deg'].item()==0


def test_direction_and_nonuniform_door_angle_spacing_and_diversity():
    mask=torch.ones(2,4,9,dtype=torch.bool)
    angles=torch.tensor([[5.,6.,11.,30.],[5.,8.,17.,30.]],dtype=torch.float64)
    results=[]
    for seed in range(8):
        r=sample(mask,torch.tensor([1.,-1.]),seed,angles)
        assert r['valid'].all()
        assert (r['yaw_deg'][0,1:]>=r['yaw_deg'][0,:-1]).all()
        assert (r['yaw_deg'][1,1:]<=r['yaw_deg'][1,:-1]).all()
        slope=(r['yaw_deg'][:,1:]-r['yaw_deg'][:,:-1])/(angles[:,1:]-angles[:,:-1])
        torch.testing.assert_close(slope,r['slope_deg_per_door_deg'][:,None].expand_as(slope))
        results.append(tuple(r['yaw_deg'][0].tolist()))
    assert len(set(results))>1
    torch.testing.assert_close(sample(mask,seed=7)['yaw_deg'],sample(mask,seed=7)['yaw_deg'])


def test_wrap_at_plus_minus_180_is_not_a_jump_or_new_branch():
    mask=torch.zeros(1,3,9,dtype=torch.bool)
    mask[0,0,7]=True  # 135
    mask[0,1,-1]=True # +180 only, not its duplicate -180 slot
    mask[0,2,1]=True  # -135 == 225
    r=sample(mask)
    assert r['valid'].item()
    torch.testing.assert_close(r['yaw_deg'],torch.tensor([[135.,180.,225.]],dtype=torch.float64))
    assert r['indices'][0,1]==8


def test_a_hole_between_supported_endpoints_rejects_the_line():
    mask=torch.zeros(1,3,9,dtype=torch.bool)
    mask[0,0,2]=True;mask[0,1,6]=True;mask[0,2,4]=True
    assert not sample(mask)['valid'].item()


def test_empty_angle_rejects_owner_and_padding_is_ignored():
    mask=torch.ones(2,4,9,dtype=torch.bool);mask[:,2:]=False
    r=sample(mask,lengths=torch.tensor([4,2]))
    assert r['valid'].tolist()==[False,True]


def test_interpolation_cannot_bridge_missing_yaw_samples():
    # The straight line crosses yaw=22.5 at its middle layer. Supporting 0
    # alone cannot certify that point; adding its neighbor45 can.
    mask=torch.zeros(1,3,9,dtype=torch.bool)
    mask[0,0,4]=True;mask[0,1,4]=True;mask[0,2,5]=True
    assert not sample(mask)['valid'].item()
    mask[0,1,5]=True
    assert sample(mask)['valid'].item()
