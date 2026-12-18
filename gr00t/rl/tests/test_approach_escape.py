"""No seed rules: reflection, bounded initial regions and strict contact history."""
import pytest
import torch
from gr00t.rl.auto_open.approach_escape import lateral_seeds,hold_departure_arm
from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
from test_initial_contact_regions import Planes,corners


def test_departure_seed_bank_reflects_left_to_right_and_keeps_free_rows():
    fraction=torch.linspace(0,1,13,dtype=torch.float64)
    start=torch.tensor([[0.,0.,.7],[2.,-1.,-.2]],dtype=torch.float64)
    goals=torch.tensor([[[1.,2.,.2],[.8,1.,-.5]],[[3.,1.,.3],[4.,0.,-.4]]],dtype=torch.float64)
    bank=torch.lerp(start[:,None,None,None],goals[:,:,None,None],fraction[None,None,None,:,None]).expand(-1,-1,5,-1,-1).clone()
    contact=torch.tensor([True,False]);out=lateral_seeds(bank.clone(),start,goals,fraction,contact)
    torch.testing.assert_close(out[1],bank[1]);torch.testing.assert_close(out[:,:,:,0],start[:,None,None].expand(-1,2,5,-1))
    torch.testing.assert_close(out[:,:,:,-1],goals[:,:,None].expand(-1,-1,5,-1))
    reflected_start=start.clone();reflected_start[:,1:]*=-1
    reflected_goals=goals.clone();reflected_goals[:,:,1:]*=-1
    reflected_bank=bank.clone();reflected_bank[...,1:]*=-1
    mirrored=lateral_seeds(reflected_bank,reflected_start,reflected_goals,fraction,contact)
    expected=out.clone();expected[...,1:]*=-1
    torch.testing.assert_close(mirrored[0,:,1],expected[0,:,2]);torch.testing.assert_close(mirrored[0,:,2],expected[0,:,1])
    # Both departures hold yaw until the first translation is finished.
    torch.testing.assert_close(out[0,:,1:3,:4,2],start[0,2].expand(2,2,4))


def test_escape_arm_holds_only_departure_slots_of_contacting_owners():
    fraction=torch.linspace(0,1,13);j=torch.randn(2*3*5,13,6);initial=j.clone()
    out=hold_departure_arm(j,initial,torch.tensor([True,False]),fraction,3,5).reshape(2,3,5,13,6)
    torch.testing.assert_close(out[0,:,1:3,:4],initial.reshape(2,3,5,13,6)[0,:,1:3,:1].expand(-1,-1,4,-1))
    torch.testing.assert_close(out[1],initial.reshape(2,3,5,13,6)[1])


def check_region(path,dt=.2):
    scene=Planes();rows=torch.tensor([0]);history=SceneContactDeparture(scene,rows,path[:,0],0.,path.shape[1],initial_region_motion_m=.25)
    for tick in range(path.shape[1]):history.observe(rows,torch.tensor([tick]),path[:,tick],0.,dt)
    return bool(history.sample_acceptance(torch.tensor([path.shape[1]]),dt).all())


@pytest.mark.parametrize('side',[-1.,1.])
def test_left_and_right_local_departures_pass_equally(side):
    path=torch.stack([corners([[-.002,-.001]],y=[0.,0.]),corners([[-.001,-.001]],y=[side*.15,side*.15]),corners([[.01,.01]],y=[side*.2,side*.2])],1)
    assert check_region(path)


@pytest.mark.parametrize('kind',['remote','new_obstacle','late','recontact'])
def test_departure_does_not_borrow_contacts_or_renew_grace(kind):
    p0=corners([[-.002,-.001]]);contact=corners([[-.001,-.001]],y=[.15,.15]);clear=corners([[.01,.01]],y=[.2,.2])
    if kind=='remote':path=torch.stack((p0,corners([[-.001,-.001]],y=[.5,.5]),clear),1);dt=.2
    elif kind=='new_obstacle':path=torch.stack((p0,corners([[-.001,-.001]],y=[1.1,1.1]),clear),1);dt=.2
    elif kind=='late':path=torch.stack((p0,contact,clear),1);dt=1.
    else:path=torch.stack((p0,clear,contact,clear),1);dt=.2
    assert not check_region(path,dt)
