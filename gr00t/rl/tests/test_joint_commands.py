"""Offline command realization exactly mirrors both existing FP32 limiters."""
import pytest
import torch
from gr00t.rl.auto_open.joint_commands import filtered_joint_commands


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_two_limiter_prediction_is_bitwise_equal_to_native_torch_operations(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    generator=torch.Generator().manual_seed(16)
    raw=torch.randn(3,137,6,generator=generator).to(device)
    limited=torch.randn(3,6,generator=generator).to(device)
    safety=torch.randn(3,6,generator=generator).to(device)
    steps=torch.tensor([.02,.01,.03,.04,.02,.05],device=device)
    expected=[];ll=limited.clone();ss=safety.clone()
    for tick in range(raw.shape[1]):
        ll=ll+(raw[:,tick]-ll).clamp(-steps,steps)
        ss=ss+(ll-ss).clamp(-.06,.06)
        expected.append(ss.clone())
    actual=filtered_joint_commands(raw,limited,safety,steps,.06)
    assert torch.equal(actual,torch.stack(expected,1))
