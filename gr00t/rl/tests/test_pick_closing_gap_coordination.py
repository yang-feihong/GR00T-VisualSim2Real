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


@pytest.mark.parametrize('load', [2., 12., 24.])
@pytest.mark.parametrize('ee_response,jaw_response', [(1., 1.), (.25, .25), (.25, .5)])
def test_moving_contact_closes_and_translates_without_moving_the_contacting_pad(
        monkeypatch, load, ee_response, jaw_response):
    # A pad between the object and basket must stay at its lateral coordinate.
    # The wrist and jaw can move individually only by violating this constraint.
    def gaps(state, points, mask, angle):
        x = state['ee_pos'][:, 2]
        return torch.stack((.027 - x, .016 + .04 * (angle - .81) + x), -1)
    monkeypatch.setattr(closing, 'jaw_gaps', gaps)
    monkeypatch.setattr(closing, 'moving_gap_rates', lambda *a: (torch.tensor([.04]), torch.ones(1)))
    f = closing.BilateralClosingFeedback(1, 'cpu')
    rows = torch.tensor([0]); aperture = torch.tensor([.81]); f.begin(rows, aperture)
    state = dict(ee_pos=torch.zeros(1, 3), ee_orn=torch.tensor([[1., 0, 0, 0]]),
                 object_state=torch.zeros(1, 13), object_finger_forces=torch.zeros(1, 2, 3))
    state['object_finger_forces'][0, 1, 0] = load
    reference = state['ee_pos'].clone()
    for step in range(900):
        offset, command = f.update(rows, state, None, None, aperture, .02,
                                   reference_position=reference)
        desired = -command
        # The commanded pad stays on the same surface while the wrist moves.
        commanded_pad = offset[0, 2] + .04 * (desired[0] - .81)
        assert abs(commanded_pad.item()) < .001
        assert desired.item() <= aperture.item() + 1e-6
        state['ee_pos'] += ee_response * (offset - state['ee_pos'])
        aperture += jaw_response * (desired - aperture)
        actual_pad = state['ee_pos'][0, 2] + .04 * (aperture[0] - .81)
        assert abs(actual_pad.item()) < .001
        if gaps(state, None, None, aperture)[0, 0] <= 0:
            break
    assert step < 899  # Fixed finger reaches the object despite moving-pad load.
    assert state['ee_pos'][0, 2] >= .027


def test_moving_contact_with_invalid_rates_keeps_ramp_and_holds_offset(monkeypatch):
    monkeypatch.setattr(closing, 'jaw_gaps', lambda *a: torch.tensor([[.027, .016]]))
    monkeypatch.setattr(closing, 'moving_gap_rates', lambda *a: (torch.tensor([float('nan')]), torch.ones(1)))
    f = closing.BilateralClosingFeedback(1, 'cpu'); rows = torch.tensor([0])
    aperture = torch.tensor([.81]); f.begin(rows, aperture)
    state = dict(ee_pos=torch.zeros(1, 3), ee_orn=torch.tensor([[1., 0, 0, 0]]),
                 object_state=torch.zeros(1, 13), object_finger_forces=torch.zeros(1, 2, 3))
    state['object_finger_forces'][0, 1, 0] = 12
    for step in range(50):
        offset, command = f.update(rows, state, None, None, aperture, .02)
        expected = aperture - closing.CLOSING_SPEED_RAD_S * .02 * (step + 1)
        torch.testing.assert_close(-command, expected)
        torch.testing.assert_close(offset, state['ee_pos'])


def test_moving_contact_keeps_kinematic_coupling_without_projection_gaps(monkeypatch):
    monkeypatch.setattr(closing, 'jaw_gaps', lambda *a: torch.full((1, 2), torch.inf))
    monkeypatch.setattr(closing, 'moving_gap_rates', lambda *a: (torch.tensor([.04]), torch.ones(1)))
    f = closing.BilateralClosingFeedback(1, 'cpu'); rows = torch.tensor([0])
    aperture = torch.tensor([.81]); f.begin(rows, aperture)
    state = dict(ee_pos=torch.zeros(1, 3), ee_orn=torch.tensor([[1., 0, 0, 0]]),
                 object_state=torch.zeros(1, 13), object_finger_forces=torch.zeros(1, 2, 3))
    state['object_finger_forces'][0, 1, 0] = 12
    for _ in range(50):
        offset, command = f.update(rows, state, None, None, aperture, .02)
        assert (-command).item() < aperture.item()
        assert abs((offset[0, 2] + .04 * (aperture[0] - .81)).item()) < 1e-6
        aperture = -command
        state['ee_pos'] = offset.clone()
    assert offset[0, 2].item() == pytest.approx(.04 * closing.CLOSING_SPEED_RAD_S * .02 * 49, abs=1e-6)


@pytest.mark.parametrize('fixed_force,moving_force', [(0., 0.), (12., 0.), (0., 121.), (12., 2.), (2., 121.), (12., 12.)])
def test_semantic_ramp_is_independent_of_contact(monkeypatch, fixed_force, moving_force):
    monkeypatch.setattr(closing,'jaw_gaps',lambda *a:torch.tensor([[.01,.01]]))
    monkeypatch.setattr(closing,'moving_gap_rates',lambda *a:(torch.tensor([.04]),torch.ones(1)))
    f=closing.BilateralClosingFeedback(1,'cpu');rows=torch.tensor([0]);a=torch.tensor([.8]);f.begin(rows,a)
    s=dict(ee_pos=torch.zeros(1,3),ee_orn=torch.tensor([[1.,0,0,0]]),object_state=torch.zeros(1,13),object_finger_forces=torch.zeros(1,2,3))
    s['object_finger_forces'][0,:,0]=torch.tensor([fixed_force,moving_force])
    # Actual jaw stays blocked while the semantic target continues to zero.
    for step in range(240):
        offset,command=f.update(rows,s,None,None,a,.02)
        if fixed_force == 0. and moving_force > 0.:
            torch.testing.assert_close(offset, torch.zeros_like(offset))
        expected = (a - closing.CLOSING_SPEED_RAD_S * .02 * (step + 1)).clamp_min(0)
        torch.testing.assert_close(-command,expected,atol=2e-6,rtol=1e-5)


def test_single_contact_relief_releases_near_side_and_resumes_closure(monkeypatch):
    # Model the recorded failure's nonzero fingertip gap at moving-pad touch.
    # The physical pad penetration, rather than tip projection, generates force.
    def gaps(s,p,m,angle):
        x=s['ee_pos'][:,2]
        moving=.016+.04*(angle-.81)+x
        return torch.stack((.027-x,moving),-1)
    monkeypatch.setattr(closing,'jaw_gaps',gaps)
    monkeypatch.setattr(closing,'moving_gap_rates',lambda *a:(torch.tensor([.04]),torch.ones(1)))
    f=closing.BilateralClosingFeedback(1,'cpu');rows=torch.tensor([0]);a=torch.tensor([.81]);f.begin(rows,a)
    s=dict(ee_pos=torch.zeros(1,3),ee_orn=torch.tensor([[1.,0,0,0]]),object_state=torch.zeros(1,13),object_finger_forces=torch.zeros(1,2,3))
    # Initial high load at a curved pad, 16mm away from the projected A tip.
    for _ in range(200):
        x=s['ee_pos'][0,2]
        penetration=(.04*(.81-a[0])-x+.0012).clamp_min(0)
        s['object_finger_forces'][0,1,2]=penetration*10000
        off,command=f.update(rows,s,None,None,a,.02)
        s['ee_pos']=off.clone();a=-command
    assert s['ee_pos'][0,2]>.002 # Fixed-finger gap is reduced, not widened.
    assert a.item()<.80       # Closing resumes after unloading.


@pytest.mark.parametrize('model_valid',[False,True])
@pytest.mark.parametrize('fixed_force',[2.,12.])
def test_fixed_only_contact_holds_dispatched_position_and_keeps_closing(monkeypatch,model_valid,fixed_force):
    gaps=torch.tensor([[.027,.016]])
    monkeypatch.setattr(closing,'jaw_gaps',lambda *a:gaps.clone())
    monkeypatch.setattr(closing,'moving_gap_rates',lambda *a:(torch.tensor([.04 if model_valid else float('nan')]),torch.ones(1)))
    f=closing.BilateralClosingFeedback(1,'cpu');rows=torch.tensor([0]);a=torch.tensor([.81]);f.begin(rows,a)
    f.offset[:]=.02  # Contact must not replace this command with measurement.
    s=dict(ee_pos=torch.tensor([[0.,0,.005]]),ee_orn=torch.tensor([[1.,0,0,0]]),object_state=torch.zeros(1,13),object_finger_forces=torch.zeros(1,2,3))
    s['object_finger_forces'][0,0,0]=fixed_force
    reference=torch.zeros(1,3)
    for _ in range(50):
        offset,command=f.update(rows,s,None,None,a,.02,reference_position=reference)
        torch.testing.assert_close(offset, torch.tensor([[0.,0.,.02]]))
        assert (-command).item()<a.item()
        a=-command
        gaps[0,0]+=.002 # Projection drift must neither move EE nor pause closure.
    assert a.item()<.74


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('residual', [-.04, .04])
def test_inherited_tracking_error_cannot_snap_closing_command(monkeypatch, device, residual):
    monkeypatch.setattr(closing, 'jaw_gaps', lambda *a: torch.full((1, 2), .01, device=device))
    monkeypatch.setattr(closing, 'moving_gap_rates', lambda *a: (
        torch.full((1,), .04, device=device), torch.ones(1, device=device)))
    f = closing.BilateralClosingFeedback(1, device)
    rows = torch.tensor([0], device=device); aperture = torch.tensor([.8], device=device)
    f.begin(rows, aperture)
    state = dict(ee_pos=torch.tensor([[0., 0., residual]], device=device),
                 ee_orn=torch.tensor([[1., 0., 0., 0.]], device=device),
                 object_state=torch.zeros(1, 13, device=device),
                 object_finger_forces=torch.zeros(1, 2, 3, device=device))
    offset, command = f.update(rows, state, None, None, aperture, .02,
                               reference_position=torch.zeros(1, 3, device=device))
    torch.testing.assert_close(offset, torch.zeros_like(offset), atol=1e-8, rtol=0)
    torch.testing.assert_close(-command, aperture-closing.CLOSING_SPEED_RAD_S*.02)
