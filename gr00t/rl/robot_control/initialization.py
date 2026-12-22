"""Stateless joint initialization shared by preparation and simulator reset."""
import torch

INITIAL_PRESET_PROBABILITY = 0.4


def mix_initial_preset(nominal, randomized, episode_seeds):
    """Choose one whole-arm exact preset per episode using an independent stream.

    The randomized branch is computed unchanged by each caller, preserving its
    distribution, joint-limit handling and per-seed noise samples.
    """
    from gr00t.rl.robot_control.tensor_random import episode_uniform
    seeds = torch.as_tensor(episode_seeds, device=randomized.device, dtype=torch.int64).reshape(-1)
    if len(seeds) != len(randomized):
        raise ValueError("Initial arm seed count must match the joint batch")
    exact = episode_uniform(seeds, 0x505245534554, 1, 1)[:, 0, 0] < INITIAL_PRESET_PROBABILITY
    return torch.where(exact[:, None], nominal, randomized)


def sample_initial_joint_positions(defaults, limits, *, delta, margin, uniform, episode_seeds, center=None):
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
    randomized = lower + (upper-lower)*uniform
    return mix_initial_preset(nominal, randomized, episode_seeds)
