"""Stateless joint initialization shared by preparation and simulator reset."""
import torch


def sample_initial_joint_positions(defaults, limits, *, delta, margin, uniform, center=None):
    """Apply the same bounded perturbation to a supplied nominal joint vector."""
    if delta < 0 or margin < 0:
        raise ValueError('Initial joint delta and safety margin must be non-negative')
    nominal = defaults
    if center:
        if len(center) != defaults.shape[-1]:
            raise ValueError('Initial joint center must contain one value per joint')
        nominal = defaults.new_tensor(center)[None].expand_as(defaults)
    lower_limit, upper_limit = limits[:, 0][None]+margin, limits[:, 1][None]-margin
    if torch.any(nominal < lower_limit) or torch.any(nominal > upper_limit):
        raise ValueError('Initial joint center is outside the joint limits after safety margin')
    if delta == 0:
        return nominal.clone()
    lower = torch.maximum(nominal-delta, lower_limit)
    upper = torch.minimum(nominal+delta, upper_limit)
    if torch.any(lower >= upper):
        raise ValueError('Initial joint sampling range is empty after joint limits')
    return lower + (upper-lower)*uniform
