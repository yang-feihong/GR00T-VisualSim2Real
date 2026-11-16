"""GPU bounded IK steps satisfy box-QP optimality, including bound release."""
import itertools
import numpy as np
import pytest
import torch
import warp as wp
from legged_gym.utils.ee_steady_inverse_kernel import M6, V6, _constrained_delta


@wp.kernel
def _steps(jacobians: wp.array3d(dtype=wp.float64), errors: wp.array2d(dtype=wp.float64),
           bounds: wp.array3d(dtype=wp.float64), output: wp.array2d(dtype=wp.float64)):
    row = wp.tid()
    jac, error, lo, hi = M6(), V6(), V6(), V6()
    for i in range(6):
        error[i] = errors[row, i]
        lo[i] = bounds[row, i, 0] - wp.float64(.001)
        hi[i] = bounds[row, i, 1] + wp.float64(.001)
        for j in range(6):
            jac[i, j] = jacobians[row, i, j]
    delta = _constrained_delta(jac, error, V6(), lo, hi, wp.float64(.0001))
    for i in range(6):
        output[row, i] = delta[i]


def solve(jac, error, bounds):
    inputs = [torch.as_tensor(np.ascontiguousarray(x), device='cuda', dtype=torch.float64)
              for x in (jac, error, bounds)]
    out = torch.empty_like(inputs[1])
    wp.launch(_steps, dim=len(jac), inputs=[wp.from_torch(x) for x in (*inputs, out)], device='cuda')
    return out.cpu().numpy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_bound_release_recovers_feasible_descent():
    normal = np.eye(6)
    normal[:2, :2] = [[2, 1], [1, 2]]
    jac = np.linalg.cholesky(normal).T
    error = np.linalg.solve(jac.T, [1, 5, 0, 0, 0, 0])
    bounds = np.array([[0, 1], [-1, 0]] + [[-1, 1]] * 4, dtype=float)
    actual = solve(jac[None], error[None], bounds[None])[0]
    np.testing.assert_allclose(actual, [1/(2+1e-8), 0, 0, 0, 0, 0], atol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_batched_steps_match_box_optimality_and_independent_oracle():
    rng = np.random.default_rng(2026)
    jac = rng.normal(size=(512, 6, 6))
    error = rng.normal(size=(512, 6)) * 3
    bounds = np.stack((-rng.uniform(0, 2, (512, 6)), rng.uniform(0, 2, (512, 6))), -1)
    # Include bound-active zero steps and initially infeasible zero increments.
    bounds[:128, :3, 0] = 0
    bounds[128:256, :3, 1] = 0
    bounds[256:320, 0] += 3
    actual = solve(jac, error, bounds)
    normal = np.swapaxes(jac, 1, 2) @ jac + np.eye(6) * 1e-8
    rhs = np.einsum('bji,bj->bi', jac, error)
    assert np.all(actual >= bounds[..., 0]-1e-9)
    assert np.all(actual <= bounds[..., 1]+1e-9)
    grad = np.einsum('bij,bj->bi', normal, actual)-rhs
    projected = actual-np.clip(actual-grad, bounds[..., 0], bounds[..., 1])
    assert np.max(np.abs(projected)) < 1e-7
    for row in range(12):
        best = float('inf')
        for status in itertools.product((-1, 0, 1), repeat=6):
            status = np.array(status)
            free, fixed = status == 0, status != 0
            candidate = np.zeros(6)
            candidate[status < 0] = bounds[row, status < 0, 0]
            candidate[status > 0] = bounds[row, status > 0, 1]
            candidate[free] = np.linalg.solve(normal[row][np.ix_(free, free)],
                rhs[row, free]-normal[row][np.ix_(free, fixed)] @ candidate[fixed])
            if np.all(candidate >= bounds[row, :, 0]-1e-9) and np.all(candidate <= bounds[row, :, 1]+1e-9):
                best = min(best, .5*candidate @ normal[row] @ candidate-rhs[row] @ candidate)
        value = .5*actual[row] @ normal[row] @ actual[row]-rhs[row] @ actual[row]
        assert value == pytest.approx(best, abs=1e-8)
