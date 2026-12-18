"""Measured dog admission cannot be replaced by a feasible arm push arc."""
import math
from types import SimpleNamespace as NS
import pytest
import torch
from gr00t.rl.auto_open.panel_base_readiness import measure_envelope,prepare_panel_base_alignment,panel_base_measurement


def geometry(device='cpu',yaw=0.,side=0.,half_width=.4):
    local=torch.tensor([[[[x,y,z] for x in(-.5,.5) for y in(-.2,.2) for z in(0.,.5)]]],device=device,dtype=torch.float64)
    root=torch.zeros(1,13,device=device,dtype=torch.float64)
    root[:,1]=side;root[:,3]=math.cos(yaw/2);root[:,6]=math.sin(yaw/2)
    return local,root,torch.zeros(1,3,device=device,dtype=torch.float64),torch.tensor([[1.,0.]],device=device,dtype=torch.float64),torch.tensor([half_width],device=device,dtype=torch.float64)


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('yaw,side,expected',[(0.,0.,True),(math.radians(10),0.,True),
    (math.radians(10.1),0.,False),(0.,.15,True),(0.,.151,False),
    (0.,-.151,False),(math.radians(9),.13,False)])
def test_heading_and_entire_body_projection_are_both_required(device,yaw,side,expected):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    result=measure_envelope(*geometry(device,yaw,side))
    assert result['ready'].item()==expected
    assert result['fits'].item()


def test_insufficient_aligned_width_is_a_distinct_failure_from_current_yaw():
    assert not measure_envelope(*geometry(half_width=.249))['fits'].item()
    result=measure_envelope(*geometry(yaw=math.pi/2))
    assert not result['ready'].item() and result['fits'].item()


def test_rotated_translated_frames_and_asymmetric_legs_keep_measured_clearances():
    local,root,center,forward,width=geometry(yaw=.08,side=.06)
    local[...,1]+=.025
    baseline=measure_envelope(local,root,center,forward,width)
    for angle in (1.2,-2.5):
        center=torch.tensor([[100.,-70.,0.]],dtype=torch.float64)
        forward=torch.tensor([[math.cos(angle),math.sin(angle)]],dtype=torch.float64)
        changed=root.clone();changed[:,:2]=center[:,:2]+.06*torch.tensor([[-math.sin(angle),math.cos(angle)]])
        changed[:,3]=math.cos((angle+.08)/2);changed[:,6]=math.sin((angle+.08)/2)
        result=measure_envelope(local,changed,center,forward,width)
        for name in baseline:torch.testing.assert_close(result[name],baseline[name],atol=1e-6,rtol=1e-6)


def test_measurement_uses_selected_actual_body_poses_and_alignment_removes_yaw_noise():
    local,root,center,forward,width=geometry(yaw=.3,side=.16)
    root=root.expand(3,-1).clone();root[:,1]=torch.tensor([0.,.16,0.])
    body=root[:,None].clone()
    # Body-local points; actual body/root rotations are supplied to the envelope.
    points=local[0]
    fsm=NS(panel_dog_motion_points=points,panel_dog_motion_body_indices=torch.tensor([0]),
        initial_door_root=center.expand(3,-1),door_forward=torch.cat((forward,torch.zeros(1,1)),1).expand(3,-1),
        door_frame_half_width=width.expand(3),panel_station_command_xy=torch.tensor([[1.,.05]]*3,dtype=torch.float64),
        panel_station_xy=torch.tensor([[1.,.05]]*3,dtype=torch.float64),panel_station_command_yaw=torch.full((3,),.08,dtype=torch.float64))
    state=dict(root_states=root,robot_body_state_w=body)
    rows=torch.tensor([2,0])
    result=panel_base_measurement(fsm,state,rows)
    assert not result['ready'].any()
    prepare_panel_base_alignment(fsm,state,rows)
    torch.testing.assert_close(fsm.panel_station_command_xy[rows,1],torch.zeros(2,dtype=torch.float64))
    torch.testing.assert_close(fsm.panel_station_command_yaw[rows],torch.zeros(2,dtype=torch.float64))
    assert fsm.panel_station_command_yaw[1]==.08
