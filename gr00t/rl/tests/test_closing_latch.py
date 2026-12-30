"""A finite strike can be compressed slowly by torque or crossed by inertia."""
import math

import pytest
import torch

from gr00t.rl.scene.closing_latch import ClosingLatchResistance, CLOSING_REFERENCE_SPEED_RAD_S


def resistance(signs=(1., -1.), inertia=(1.6, 1.6)):
    return ClosingLatchResistance(torch.full((len(signs),), .05), torch.tensor(signs), torch.tensor(inertia))


def sample(r, angle, retracted=False):
    n = len(r.angles)
    return r.step(torch.full((n,), angle)*r.opening_sign,
                  torch.full((n,), retracted, dtype=torch.bool))


def test_force_increases_continuously_and_is_finite_on_both_opening_sides():
    r = resistance()
    assert not sample(r, .05).any()
    assert not r.effort.any()
    sample(r, .05-.25*float(r.stroke[0]));first=r.effort.clone()
    sample(r, .05-.75*float(r.stroke[0]));second=r.effort.clone()
    torch.testing.assert_close(second,3*first)
    assert first[0]>0 and first[1]<0
    assert (second.abs()<r.stiffness*r.stroke).all()


def test_spring_work_is_reference_kinetic_energy_and_scales_with_actual_inertia():
    r=resistance(inertia=(1.,4.))
    torch.testing.assert_close(.5*r.stiffness*r.stroke.square(),
                              .5*torch.tensor([1.,4.])*CLOSING_REFERENCE_SPEED_RAD_S**2)
    assert r.energy[1]==pytest.approx(4*r.energy[0])


def test_passage_uses_compression_position_with_no_velocity_admission():
    r=resistance()
    assert not sample(r,.04).any()
    assert r.effort.abs().min()>0
    assert sample(r,.03).all()  # The finite stroke has been fully compressed.
    assert not r.effort.any()
    assert sample(r,.04).all()  # No second spring barrier after passage.
    assert not r.effort.any()
    assert not sample(r,.06).any()  # Reopening rearms the next closing attempt.
    assert not sample(r,.04).any()
    assert r.effort.abs().min()>0


def test_retracted_bolt_removes_resistance_without_pre_admitting_future_closing():
    r=resistance()
    assert sample(r,.04,True).all()
    assert not r.effort.any()
    assert not sample(r,.04,False).any()
    assert r.effort.abs().min()>0
    assert sample(r,.03,True).all()
    assert sample(r,0.,False).all()


def test_initial_closed_state_and_partial_reset():
    r=resistance()
    assert sample(r,0.).all()
    sample(r,.06)
    sample(r,.04)
    r.reset(torch.tensor([0]))
    assert r.effort[0]==0 and r.effort[1]<0
    assert r.step(torch.tensor([0.,-.04]),torch.zeros(2,dtype=torch.bool)).tolist()==[True,False]


def test_compression_stays_inside_zero_gap_region_even_for_thin_doors():
    r=ClosingLatchResistance(torch.tensor([.005,.1]),torch.ones(2),torch.ones(2))
    assert (r.exit_angles>0).all()
    assert (r.stroke<=r.angles*.5).all()


def test_small_force_has_a_subcrest_static_equilibrium():
    r=resistance()
    force=.2*r.stiffness*r.stroke
    position=r.angles-force/r.stiffness
    assert not r.step(position*r.opening_sign,torch.zeros(2,dtype=torch.bool)).any()
    torch.testing.assert_close(r.effort,force*r.opening_sign)
    assert (position>r.exit_angles).all()
    # The force required all the way to the crest remains finite.
    assert torch.isfinite(r.stiffness*r.stroke).all()


@pytest.mark.parametrize('sign',[-1.,1.])
@pytest.mark.parametrize('speed_deg_s,passes',[(10.,False),(30.,True)])
def test_free_motion_crosses_only_with_enough_energy(sign,speed_deg_s,passes):
    r=resistance(signs=(sign,),inertia=(1.6,))
    q=torch.tensor([sign*.06]);v=torch.tensor([-sign*math.radians(speed_deg_s)])
    ever=False
    for _ in range(4000):
        r.step(q,torch.zeros(1,dtype=torch.bool))
        v += r.effort/1.6*.0001
        q += v*.0001
        ever |= bool(r.passed.item())
    assert ever==passes


@pytest.mark.parametrize('angles,inertia',[(float('nan'),1.),(.05,0.),(.05,float('nan'))])
def test_invalid_geometry_or_mass_cannot_silently_disable_resistance(angles,inertia):
    with pytest.raises(ValueError):
        ClosingLatchResistance(torch.tensor([angles]),torch.ones(1),torch.tensor([inertia]))
