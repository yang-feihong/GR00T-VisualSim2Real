import importlib.util
from pathlib import Path
import pytest
import torch


def limiter():
    path = Path(__file__).parents[1] / "third_party/visual_wholebody_lowlevel/legged_gym/envs/manip_loco/arm_control.py"
    spec = importlib.util.spec_from_file_location("arm_safety_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.limit_arm_joint_target_speed


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_normal_commands_pass_and_recorded_joint_spikes_are_limited(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    limit = limiter()
    previous = torch.zeros((3, 6), device=device)
    raw = previous.clone()
    raw[0] = 0.01  # 0.5 rad/s, unchanged.
    raw[1, 2] = -26.81882477 * torch.pi / 180
    raw[2, 1] = 44.54576492 * torch.pi / 180
    result = limit(raw, previous, 3.0 * 0.02)
    torch.testing.assert_close(result[0], raw[0])
    assert (result.abs() <= 0.060001).all()
    torch.testing.assert_close(result[1, 2], torch.tensor(-0.06, device=device))
    torch.testing.assert_close(result[2, 1], torch.tensor(0.06, device=device))
    # Persistent limit: every subsequent tick stays bounded, not only entry.
    for _ in range(20):
        advanced = limit(raw, result, 0.06)
        assert ((advanced - result).abs() <= 0.060001).all()
        result = advanced
    torch.testing.assert_close(result, raw)
