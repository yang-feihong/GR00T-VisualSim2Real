"""Full joint support is retained without filling holes or mixing marginals."""
import numpy as np
import torch
from gr00t.rl.auto_open import stance_sampling as s


def test_disconnected_joint_points_are_sampled_without_cross_combinations(monkeypatch):
    rate=np.zeros((2,2,2,2,2))
    rate[:,:,0,0,1]=1.
    rate[:,:,1,1,0]=1.
    table=dict(heights=np.array([1.,1.1]),motions=np.array(['push','pull']),
               x=np.array([.5,.8]),y=np.array([-.2,.2]),yaw=np.array([-30.,30.]),rates=rate)
    monkeypatch.setattr(s,'_distribution_data',lambda:table)
    sampler=s.JointStanceDistribution(torch.full((100,),1.05),'push')
    values,indices,rates=sampler.sample(torch.arange(100),(torch.arange(100)+.5)/100)
    assert sampler.count.tolist()==[2]*100
    expected=torch.tensor([[.5,-.2,30.]]*50+[[.8,.2,-30.]]*50)
    torch.testing.assert_close(values,expected)
    assert (rates==1).all()
    assert len(indices.unique())==2


def test_height_interpolates_per_joint_point_and_does_not_extrapolate(monkeypatch):
    rate=np.ones((2,2,2,2,2))*.2
    rate[0,:,0,0,1]=1.
    rate[1,:,0,0,1]=.9
    table=dict(heights=np.array([1.,1.1]),motions=np.array(['push','pull']),
               x=np.array([.5,.8]),y=np.array([-.2,.2]),yaw=np.array([-30.,30.]),rates=rate)
    monkeypatch.setattr(s,'_distribution_data',lambda:table)
    sampler=s.JointStanceDistribution(torch.tensor([.9,1.,1.05,1.1,1.2]),'pull')
    assert sampler.valid.tolist()==[False,True,True,False,False]
    torch.testing.assert_close(sampler.rates[2],(sampler.rates[1]+sampler.rates[3])/2)
    values,_,_=sampler.sample(torch.arange(5),torch.full((5,),.25))
    assert torch.isnan(values[[0,3,4]]).all()
    torch.testing.assert_close(values[1],torch.tensor([.5,-.2,30.]))


def test_complete_real_support_includes_points_outside_previous_box():
    sampler=s.JointStanceDistribution(torch.tensor([1.05]),'push')
    count=int(sampler.count[0]);rows=torch.zeros(count,dtype=torch.long)
    values,indices,rates=sampler.sample(rows,(torch.arange(count)+.5)/count)
    eligible=torch.where(sampler.rates[0]>=.95-1e-7)[0]
    assert torch.equal(indices,eligible)
    assert count>0 and (rates>=.95-1e-7).all()
    # Previously only x=.60..75, y=-.30..-.15, yaw=20..40 were retained.
    assert (values[:,0]<.6).any()
    assert (values[:,1]>0).any()
    assert (values[:,2]<0).any()


def test_sampling_is_invariant_to_batch_partition():
    height=torch.tensor([1.,1.05,1.1,1.2]);u=torch.tensor([.05,.7,.31,.99])
    full=s.JointStanceDistribution(height,'pull')
    values,_,_=full.sample(torch.arange(4),u)
    for indices in (torch.tensor([0,2]),torch.tensor([1,3])):
        subset=s.JointStanceDistribution(height[indices],'pull')
        selected,_,_=subset.sample(torch.arange(len(indices)),u[indices])
        torch.testing.assert_close(values[indices],selected)


def test_forward_margin_follows_start_direction_and_keeps_joint_randomness(monkeypatch):
    rate = np.zeros((2, 2, 5, 3, 2)); rate[:, :, 1:4] = 1.
    table = dict(heights=np.array([1., 1.1]), motions=np.array(['push', 'pull']),
                 x=np.linspace(0., .2, 5), y=np.array([-.2, 0., .2]),
                 yaw=np.array([-10., 10.]), rates=rate)
    monkeypatch.setattr(s, '_distribution_data', lambda: table)
    sampler = s.JointStanceDistribution(torch.tensor([1.05, 1.05]), 'push')
    sampler.prefer_forward_margin(torch.tensor([[.3, 0.], [-.1, 0.]]), yaw_margin_deg=0.)
    rows = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    values, _, _ = sampler.sample(rows, torch.tensor([.125, .375, .625, .875]*2))
    assert torch.allclose(values[:4, 0], torch.full((4,), .15))
    assert torch.allclose(values[4:, 0], torch.full((4,), .05))
    assert len(values[:4].unique(dim=0)) == 2
    assert len(values[4:].unique(dim=0)) == 2


def test_forward_margin_with_no_preferred_tuple_keeps_original_candidates(monkeypatch):
    rate = np.zeros((2, 2, 5, 2, 2)); rate[:, :, 2] = 1.
    table = dict(heights=np.array([1., 1.1]), motions=np.array(['push', 'pull']),
                 x=np.linspace(0., .2, 5), y=np.array([-.01, .01]),
                 yaw=np.array([-10., 10.]), rates=rate)
    monkeypatch.setattr(s, '_distribution_data', lambda: table)
    sampler = s.JointStanceDistribution(torch.tensor([1.05]), 'push')
    original = sampler.cumulative.clone()
    sampler.prefer_forward_margin(torch.tensor([[.3, 0.]]))
    assert torch.equal(sampler.cumulative, original)
    assert sampler.valid.item()


def test_forward_margin_checks_yaw_at_target_and_braking_positions(monkeypatch):
    rate = np.zeros((2, 2, 5, 3, 5))
    rate[:, :, 1:4, :, 1:4] = 1.
    table = dict(heights=np.array([1., 1.1]), motions=np.array(['push', 'pull']),
                 x=np.linspace(0., .2, 5), y=np.array([-.2, 0., .2]),
                 yaw=np.array([-20., -10., 0., 10., 20.]), rates=rate)
    monkeypatch.setattr(s, '_distribution_data', lambda: table)
    sampler = s.JointStanceDistribution(torch.tensor([1.05]), 'push')
    sampler.prefer_forward_margin(torch.tensor([[-.1, 0.]]))
    count = int(sampler.count[0])
    values, _, _ = sampler.sample(torch.zeros(count, dtype=torch.long),
                                  (torch.arange(count) + .5) / count)
    assert count > 0
    assert (values[:, 2] == 0.).all()
    assert (values[:, 0] == .05).all()


def test_unconditioned_joint_field_reuses_runtime_margin_without_eroding_rates():
    axes=[torch.linspace(0.,.2,5),torch.tensor([-.1,0.,.1]),torch.tensor([-4.,0.,4.])]
    points=torch.cartesian_prod(*axes)
    field=torch.zeros(5,3,3);field[1:4,:,:]=1.
    distribution=s.JointStanceDistribution.from_tuple_rates(points,field.flatten(),
        batch_size=2,grid_axes=axes,grid_rates=field)
    original=distribution.rates.clone()
    distribution.prefer_forward_margin(torch.tensor([[.3,0.],[-.1,0.]]))
    # Incoming direction changes the runtime subset, not the raw joint field.
    torch.testing.assert_close(distribution.rates,original)
    rows=torch.tensor([0,1]);values,_,_=distribution.sample(rows,torch.tensor([.5,.5]))
    torch.testing.assert_close(values[:,0],torch.tensor([.15,.05]))


def test_continuous_query_uses_joint_field_and_rejects_outside_table(monkeypatch):
    rate=np.zeros((2,2,2,2,2));rate[:,:,0,0,1]=1.;rate[:,:,1,1,0]=1.
    table=dict(heights=np.array([1.,1.1]),motions=np.array(['push','pull']),
               x=np.array([.5,.8]),y=np.array([-.2,.2]),yaw=np.array([-30.,30.]),rates=rate)
    monkeypatch.setattr(s,'_distribution_data',lambda:table)
    sampler=s.JointStanceDistribution(torch.full((4,),1.05),'push')
    points=torch.tensor([[.5,-.2,30.],[.5,.2,-30.],[.65,0.,0.],[.49,-.2,30.]])
    assert sampler.contains(points).tolist()==[True,False,False,False]
