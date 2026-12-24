"""Rate allocation preserves geometry and refuses ambiguous inverse branches."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
import pytest
from gr00t.rl.auto_open import ik_path_retiming as clock

@pytest.fixture
def double_precision():
    old=torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)

def test_continuous_inverse_clock_preserves_certificates_and_gradients(double_precision):
    n, width = 4, 32
    p = torch.zeros(n, width, 3)
    values = torch.tensor([0., .02, .04, .12, .20, .28, .30, .32])
    p[:, :8, 0] = values
    p[1, :8, 0] = torch.arange(8) * .02
    p[:, 8:] = p[:, 7:8]
    q = torch.zeros(n, width, 4)
    q[..., 0] = 1
    a = torch.zeros(n, width)
    a[:, :8] = torch.tensor([0., -.1, -.2, -.3, -.3, -.2, -.1, 0.])
    # Production receives commands already rounded to publication precision.
    p, q, a = [clock.published_tensor(v) for v in (p, q, a)]
    length = torch.full((n,), 8, dtype=torch.long)

    def seeds(p, length, owners, q=None):
        return p.new_zeros((*p.shape[:2], 6))

    guide = NS(inverse_seeds=seeds, roots=torch.zeros(n, 13),
               joints=torch.zeros(n, 6), limits=torch.zeros(6, 2))
    calls = 0
    def inverse(p, q, roots, joints, limits, *, sample_seeds, query_mask):
        nonlocal calls
        value = p.new_zeros((*p.shape[:2], 6))
        value[..., 0] = p[..., 0]
        if calls % 2:
            # The transported seed reaches another branch for row2.
            value[2, :, 0] += 6
        calls += 1
        value[~query_mask] = torch.nan
        return NS(arm_joint_positions=value)

    def validate(*args, **kwargs):
        # Row3 violates the ordinary pose certificate, so slowing cannot help it.
        return torch.tensor([True, True, True, False]), {}

    with patch.object(clock, 'solve_pose_grid', inverse), patch.object(clock, 'validate_pose_path', validate):
        pp, qq, aa, ll = clock.retime_continuous_inverse(guide, p, q, a, length, dt=.02)

    assert ll[0] > length[0], 'continuous excess was not retimed'
    assert ((pp[0, 1:ll[0], 0] - pp[0, :ll[0]-1, 0]).abs() <= .0600001).all()
    for row in (1, 2, 3):
        assert ll[row] == length[row]
        assert torch.equal(pp[row], p[row])
        assert torch.equal(qq[row], q[row])
        assert torch.equal(aa[row], a[row])
    rows = torch.arange(n)
    assert torch.equal(pp[:, 0], p[:, 0])
    assert torch.equal(qq[:, 0], q[:, 0])
    assert torch.equal(aa[:, 0], a[:, 0])
    assert torch.equal(pp[rows, ll-1], p[rows, length-1])
    assert torch.equal(qq[rows, ll-1], q[rows, length-1])
    assert torch.equal(aa[rows, ll-1], a[rows, length-1])
    opening = aa[0, :ll[0]].argmin()
    assert (aa[0, 1:opening+1] <= aa[0, :opening] + 1e-12).all()
    assert (aa[0, opening+1:ll[0]] >= aa[0, opening:ll[0]-1] - 1e-12).all()
    assert torch.isfinite(pp).all() and torch.isfinite(qq).all() and torch.isfinite(aa).all()

    p_live, q_live, a_live = [v.clone().requires_grad_() for v in (p, q, a)]
    calls = 0
    with patch.object(clock, 'solve_pose_grid', inverse), patch.object(clock, 'validate_pose_path', validate):
        pp, qq, aa, _ = clock.retime_continuous_inverse(guide, p_live, q_live, a_live, length, dt=.02)
        (pp.square().sum() + qq.square().sum() + aa.square().sum()).backward()
    for value in (p_live, q_live, a_live):
        assert torch.isfinite(value.grad).all(), 'non-finite gradient from padding/clock'
