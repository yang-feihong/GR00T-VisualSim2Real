"""The collision transform must preserve the shared FP64 tensor arithmetic."""
import pytest
import torch

from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate as reference
from gr00t.rl.robot_control.mesh_rotation import quat_rotate


@pytest.mark.parametrize("qshape", [(17, 1, 1, 4), (1, 13, 1, 4), (1, 1, 2048, 4)])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_large_cuda_original_roundings_and_broadcasts(qshape, noncontiguous):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    generator = torch.Generator(device="cuda").manual_seed(739)
    if noncontiguous:
        v = torch.randn(17, 2048, 13, 3, device="cuda", dtype=torch.float64,
                        generator=generator).transpose(1, 2)
    else:
        v = torch.randn(17, 13, 2048, 3, device="cuda", dtype=torch.float64,
                        generator=generator)
    # Include distant world coordinates, as in the parallel DoorMan scenes.
    v *= 1000
    q = torch.randn(qshape, device="cuda", dtype=torch.float64, generator=generator)
    q /= q.norm(dim=-1, keepdim=True)
    assert torch.equal(quat_rotate(q, v), reference(q, v))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_tensor_api_and_gradients_remain_available(dtype):
    v = torch.tensor([[.3, -.7, 1.1]], dtype=dtype, requires_grad=True)
    q = torch.tensor([[.5, -.5, .5, .5]], dtype=dtype, requires_grad=True)
    actual = quat_rotate(q, v)
    expected = reference(q, v)
    assert torch.equal(actual, expected)
    gradients = torch.autograd.grad(actual.sum(), (q, v), retain_graph=True)
    wanted = torch.autograd.grad(expected.sum(), (q, v))
    assert all(torch.equal(a, b) for a, b in zip(gradients, wanted))
