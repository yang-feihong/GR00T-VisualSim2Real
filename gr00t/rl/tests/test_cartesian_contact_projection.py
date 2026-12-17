"""Simultaneous contact constraints preserve tangents, bounds and feasibility."""
import numpy as np
import pytest
import torch
from gr00t.rl.robot_control.cartesian_contact_projection import project_contact_increment


def options(count, *, side=.0004):
    return dict(speed_step=.0004,
                axis=torch.tensor([[1., 0., 0.]]).expand(count, -1),
                transverse_step=torch.full((count,), side),
                transverse_limited=torch.full((count,), side < .0004))


def normalized(forces):
    forces=forces.double()
    return forces / forces.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def constraints(delta, forces):
    normals=normalized(forces.double())
    return normals, torch.zeros(normals.shape[:2], dtype=torch.float64)


def test_inactive_constraints_and_single_contact_preserve_tangent():
    delta=torch.tensor([[-.0003,.0002,.00001]])
    result=project_contact_increment(delta,torch.zeros(1,2,3),**options(1))
    torch.testing.assert_close(result,delta,rtol=0,atol=0)
    result=project_contact_increment(delta,torch.tensor([[[1.,0.,0.]]]),**options(1))
    expected=delta.clone();expected[:,0]=0.
    torch.testing.assert_close(result,expected,rtol=0,atol=1e-10)


def test_recorded_seed6_contact_rotation_regression():
    delta=torch.tensor([[.3999993205,-.3582537174,.0388813205]])/1000
    normals=normalized(torch.tensor([[[-.76227158,.25774914,45.128685],
                                     [-1.0771852,.33656910,-63.082951]]]))
    result=project_contact_increment(delta,normals,**options(1))
    assert torch.all((result.double()[:,None]*normals.double()).sum(-1)>=-1e-10)


def test_random_multicontact_feasibility_order_and_slew():
    generator = torch.Generator().manual_seed(61213)
    delta = (torch.rand(100, 3, generator=generator)*2-1)*.0004
    delta[:, 1:] *= (.00003 / delta[:, 1:].norm(dim=-1, keepdim=True)).clamp_max(1)
    force = torch.randn(100, 9, 3, generator=generator)*60
    selected = project_contact_increment(delta, normalized(force), **options(100, side=.00003))
    normals, lower = constraints(delta, force)
    assert torch.all((selected.double()[:, None] * normals).sum(-1) >= lower - 1e-10)
    assert selected.abs().max() <= .000400001
    assert selected[:, 1:].norm(dim=-1).max() <= .000030001
    assert torch.all(selected.norm(dim=-1) <= delta.norm(dim=-1) + 1e-10)
    reverse = project_contact_increment(delta, normalized(force.flip(1)), **options(100, side=.00003))
    torch.testing.assert_close(selected, reverse, atol=1e-10, rtol=0)


def test_opposed_duplicate_and_rank_deficient_normals_remain_feasible():
    delta = torch.tensor([[.0003, -.0002, .0001]])
    force = torch.tensor([[[80., 0., 0.], [-80., 0., 0.],
                           [80., 0., 0.], [0., 0., 0.]]])
    selected = project_contact_increment(delta, normalized(force), **options(1))
    expected = delta.clone()
    expected[:, 0] = 0.
    torch.testing.assert_close(selected, expected, atol=1e-10, rtol=0)


def test_projection_matches_independent_constrained_optimizer():
    scipy = pytest.importorskip('scipy.optimize')
    generator = torch.Generator().manual_seed(312)
    delta = (torch.rand(24, 3, generator=generator)*2-1)*.0002
    force = torch.randn(24, 5, 3, generator=generator)*35
    selected = project_contact_increment(delta, normalized(force), **options(24))
    normals, lower = constraints(delta, force)
    # Solve in millimetres so SLSQP tolerances do not dwarf the objective.
    for d, n, b, actual in zip(delta.double().numpy()*1000, normals.numpy(),
                                lower.numpy()*1000, selected.double().numpy()*1000):
        result = scipy.minimize(lambda x: .5*np.square(x-d).sum(), np.zeros(3),
            jac=lambda x: x-d, constraints=[dict(type='ineq', fun=lambda x: n@x-b,
                                               jac=lambda x: n)],
            method='SLSQP', options=dict(ftol=1e-13, maxiter=300))
        assert result.success, result.message
        np.testing.assert_allclose(actual, result.x, atol=1e-7, rtol=0)


def test_magnitude_limits_are_joint_constraints_and_do_not_reintroduce_opposition():
    generator = torch.Generator().manual_seed(413)
    previous = torch.full((50, 3), .12)
    previous[:, 1] = -.12
    delta = (torch.rand(50, 3, generator=generator)*2-1)*.0004
    delta = (previous+delta).clamp(-.12, .12)-previous
    forces = torch.randn(50, 9, 3, generator=generator)*60
    selected = project_contact_increment(delta, normalized(forces), previous=previous,
                                            correction_limit_m=.12, **options(50))
    normals, lower = constraints(delta, forces)
    assert torch.all((selected.double()[:, None]*normals).sum(-1) >= lower-1e-10)
    assert (previous+selected).abs().max() <= .12000001
    with pytest.raises(ValueError, match='pair'):
        project_contact_increment(delta, normalized(forces), previous=previous, **options(50))
