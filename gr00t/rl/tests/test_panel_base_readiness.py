"""Measured dog admission cannot be replaced by a feasible arm push arc."""
import math
from types import SimpleNamespace as NS
import pytest
import torch
from gr00t.rl.auto_open.panel_base_readiness import measure_envelope,panel_base_measurement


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


def test_takeover_uses_runtime_default_legs_and_measured_root_without_changing_state(monkeypatch):
    from gr00t.rl.tests.test_locomotion_geometry import model_env
    from gr00t.rl.robot_control.pose_collision import RobotPoseCollision
    env,state=model_env()
    local,root,center,forward,width=geometry(yaw=.3,side=.16)
    state['root_states']=root.expand(3,-1).clone()
    before=state['dof_pos'].clone()
    rows=torch.tensor([2,0]);seen=[]
    def checker(env,normalized,obstacles):
        seen.append(normalized['dof_pos'].clone())
        # Non-arm base and leg fit; arm/jaw must not contribute to width.
        corners=local.expand(2,4,-1,-1).clone()
        corners[:,2:,:,1]=10.
        return NS(corners=corners)
    monkeypatch.setattr(RobotPoseCollision,'from_env',checker)
    fsm=NS(env=env,initial_door_root=center.expand(3,-1),
        door_forward=torch.cat((forward,torch.zeros(1,1)),1).expand(3,-1),
        door_frame_half_width=width.expand(3))
    first=panel_base_measurement(fsm,state,rows)
    assert first['fits'].all() and not first['ready'].any()
    torch.testing.assert_close(seen[0][:,0],torch.tensor([.3,.1]))
    torch.testing.assert_close(state['dof_pos'],before)
    # A different gait snapshot cannot alter the admission geometry.
    state['dof_pos'][:,0]=100.
    second=panel_base_measurement(fsm,state,rows)
    for key in first:torch.testing.assert_close(first[key],second[key])
    state['root_states'][:,1]=0.
    state['root_states'][:,3:7]=torch.tensor([1.,0.,0.,0.])
    assert panel_base_measurement(fsm,state,rows)['ready'].all()
    # Default pose has 20cm per side. A later 14cm lateral drift leaves
    # 6cm on one side: retain it, but do not newly accept that edge pose.
    state['root_states'][:,1]=.14
    assert panel_base_measurement(fsm,state,rows)['ready'].all()
    state['root_states'][:,1]=.151
    assert not panel_base_measurement(fsm,state,rows)['ready'].any()
    state['root_states'][:,1]=.14
    assert not panel_base_measurement(fsm,state,rows)['ready'].any()
    state['root_states'][:,1]=.12
    assert panel_base_measurement(fsm,state,rows)['ready'].all()
    state['root_states'][:,1]=0.
    for degrees,expected in [(9.,True),(10.1,False),(9.,False),(6.,True)]:
        angle=math.radians(degrees)
        state['root_states'][:,3]=math.cos(angle/2)
        state['root_states'][:,6]=math.sin(angle/2)
        assert panel_base_measurement(fsm,state,rows)['ready'].all().item()==expected
    # A subset update must not overwrite the unqueried row's approval.
    assert not fsm.panel_base_approved[1]
    # A feasible narrow doorway must not gain an impossible 7cm requirement.
    fsm.door_frame_half_width=torch.full((3,),.26)
    fsm.panel_base_approved[:]=False
    state['root_states'][:,3:7]=torch.tensor([1.,0.,0.,0.])
    assert panel_base_measurement(fsm,state,rows)['ready'].all()
    state['root_states'][:,1]=.011
    assert not panel_base_measurement(fsm,state,rows)['ready'].any()
    state['root_states'][:,1]=.005
    assert not panel_base_measurement(fsm,state,rows)['ready'].any()
