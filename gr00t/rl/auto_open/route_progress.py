"""Independent monotone progress for the pose and aperture search channels."""
import torch


def monotone_progress(offset, control_times, interpolate):
    """Keep endpoints exact; zero increments permit a real channel pause.

    This changes where a channel is sampled, never its execution rate. The
    ordinary shared retimer still determines every published command time.
    """
    zero = offset.new_zeros(len(offset), 1, 1)
    controls = control_times.to(offset)[..., None] + torch.cat((zero, offset, zero), 1)
    controls = controls.clamp(0, 1).cummax(1).values
    return interpolate(controls)[..., 0]


def sample_progress(value, progress, *, quaternion=False):
    """Sample an entire channel in one batch, preserving its two boundaries."""
    width = value.shape[1]
    at = progress * (width - 1)
    left = at.detach().long().clamp(0, width - 2)
    fraction = (at - left)[..., None]
    batch = torch.arange(len(value), device=value.device)[:, None]
    first, second = value[batch, left], value[batch, left + 1]
    if quaternion:
        second = torch.where((first * second).sum(-1, keepdim=True) < 0,
                             -second, second)
    result = torch.lerp(first, second, fraction.to(first))
    if quaternion:
        result = result / result.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    # Endpoint representations are part of the command contract.
    return torch.cat((value[:, :1], result[:, 1:-1], value[:, -1:]), 1)
