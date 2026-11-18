"""Measured-response contracts: near side holds, far side catches up, then both close."""
import pytest
import torch
from gr00t.rl.pick import closing


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('fixed,moving',[(.005,.025),(.025,.005),(.015,.015)])
@pytest.mark.parametrize('response', [1., .25])
def test_near_gap_is_held_until_equal_then_both_touch(monkeypatch,fixed,moving,response,device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    def gaps(s,points,mask,angle):
        x=s['ee_pos'][:,2]
        return torch.stack((fixed-x, moving+.04*(angle-.9)+x),-1)
    monkeypatch.setattr(closing,'jaw_gaps',gaps)
    monkeypatch.setattr(closing,'moving_gap_rates',lambda s,p,m,a:(torch.full_like(a,.04),torch.ones_like(a)))
    f=closing.BilateralClosingFeedback(1,device);rows=torch.tensor([0],device=device);a=torch.tensor([.9],device=device)
    f.begin(rows,a)
    s=dict(ee_pos=torch.zeros(1,3,device=device),ee_orn=torch.tensor([[1.,0,0,0]],device=device),
           object_state=torch.zeros(1,13,device=device),object_finger_forces=torch.zeros(1,2,3,device=device))
    reference=s['ee_pos'].clone();near=0 if fixed<moving else 1
    held=[];first_contact={}
    for step in range(900):
        g=gaps(s,None,None,a)
        for side in (0,1):
            if g[0,side]<=.0001:first_contact.setdefault(side,step)
        # Force qualification follows physical touch, never gap equality alone.
        s['object_finger_forces'][:,:,2]=(g<=0).float()
        offset,command=f.update(rows,s,None,None,a,.02,reference_position=reference)
        if f.phase[0] in (1,2) and not s['object_finger_forces'].any():held.append(float(g[0,near]))
        if s['object_finger_forces'][:,:,2].gt(0).all():break
        s['ee_pos']+=response*(reference+offset-s['ee_pos'])
        a+=response*(-command-a)
    assert step<899
    assert 0 in first_contact and 1 in first_contact
    assert abs(first_contact[0]-first_contact[1])<=4
    if fixed!=moving:
        assert held
        assert max(abs(v-min(fixed,moving)) for v in held)<.001
    assert f.phase[0] in (1,2,3)


def test_unknown_gaps_do_not_create_nan_commands(monkeypatch):
    monkeypatch.setattr(closing,'jaw_gaps',lambda *a:torch.full((1,2),torch.inf))
    monkeypatch.setattr(closing,'moving_gap_rates',lambda *a:(torch.tensor([float('nan')]),torch.tensor([float('nan')])))
    f=closing.BilateralClosingFeedback(1,'cpu');r=torch.tensor([0]);f.begin(r,torch.tensor([.5]))
    s=dict(ee_pos=torch.zeros(1,3),ee_orn=torch.tensor([[1.,0,0,0]]),object_state=torch.zeros(1,13),object_finger_forces=torch.zeros(1,2,3))
    x,a=f.update(r,s,None,None,torch.tensor([.5]),.02)
    assert torch.isfinite(x).all() and torch.isfinite(a).all()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('angle_rate,ee_rate', [(.006964, -.339456), (-.01, 1.), (float('nan'), float('nan'))])
def test_invalid_derivative_cannot_wait_forever_for_disabled_gap_correction(monkeypatch, device, angle_rate, ee_rate):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required')
    # Recorded seed 96: a past contact anchored the fixed gap at zero, but
    # contact was lost and the moving-surface derivative became invalid.
    monkeypatch.setattr(closing, 'jaw_gaps', lambda *a: torch.tensor([[.002606, .007210]], device=device))
    monkeypatch.setattr(closing, 'moving_gap_rates', lambda *a: (
        torch.tensor([angle_rate], device=device), torch.tensor([ee_rate], device=device)))
    f = closing.BilateralClosingFeedback(1, device)
    rows = torch.tensor([0], device=device)
    aperture = torch.tensor([1.01], device=device)
    f.begin(rows, aperture)
    f.phase[rows] = 1
    f.held_gap[rows] = 0
    state = dict(ee_pos=torch.zeros(1, 3, device=device),
                 ee_orn=torch.tensor([[1., 0, 0, 0]], device=device),
                 object_state=torch.zeros(1, 13, device=device),
                 object_finger_forces=torch.zeros(1, 2, 3, device=device))
    for _ in range(20):
        offset, command = f.update(rows, state, None, None, aperture, .02)
        assert torch.isfinite(offset).all() and torch.isfinite(command).all()
        aperture = -command
    assert aperture.item() < 1.0
    torch.testing.assert_close(offset, torch.zeros_like(offset))


def test_face_normal_rates_match_smooth_gap_geometry(monkeypatch):
    from gr00t.rl.pick import insertion
    from gr00t.rl.tests.test_pick_insertion_feedback import planar_profiles
    planar_profiles(monkeypatch)
    s=dict(ee_pos=torch.zeros(3,3),ee_orn=torch.tensor([[1.,0,0,0]]).expand(3,-1),
           object_state=torch.tensor([[.08,0,0,1.,0,0,0]]).expand(3,-1))
    p=torch.zeros(3,1,3);mask=torch.ones(3,1,dtype=torch.bool);a=torch.tensor([.3,.6,.9])
    ka,kx=insertion.moving_gap_rates(s,p,mask,a)
    eps=.0001
    g0=insertion.jaw_gaps(s,p,mask,a)[:,1]
    ga=insertion.jaw_gaps(s,p,mask,a-eps)[:,1]
    sx=dict(s,ee_pos=s['ee_pos']+torch.tensor([0.,0.,eps]))
    gx=insertion.jaw_gaps(sx,p,mask,a)[:,1]
    torch.testing.assert_close(ka,(g0-ga)/eps,atol=5e-5,rtol=.005)
    torch.testing.assert_close(kx,(gx-g0)/eps,atol=5e-5,rtol=.005)
