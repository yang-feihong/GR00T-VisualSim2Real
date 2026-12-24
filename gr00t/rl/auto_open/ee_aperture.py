"""Physical jaw-clearance band for joint EE/aperture proposals, never admission."""
import torch

CLEARANCE_LOW_M = .006
CLEARANCE_HIGH_M = .012
GAP_PER_RAD = .06
APERTURE_GRID = 129


def single_open_close(raw, initial, terminal, opened, *, preserve_future=False):
    """Negative angles open; retain one opening phase then one closing phase."""
    raw = torch.maximum(raw.clamp_max(0), opened[:, None])
    peak = raw.detach().argmin(-1)
    before = torch.arange(raw.shape[1], device=raw.device)[None] < peak[:, None]
    opening = raw.cummin(-1).values
    if preserve_future:
        # A grasp may start open, cross empty space, and need a useful aperture
        # again near the handle. Reserve that future opening instead of letting
        # an early empty-space closure irreversibly select the terminal angle.
        # The reverse envelope is monotone after the peak and routes gradients
        # to the future clearance requirement that actually limits closing.
        constrained = torch.minimum(raw, terminal[:, None])
        closing = constrained.flip(-1).cummin(-1).values.flip(-1)
    else:
        closing = torch.where(before, -torch.inf, torch.minimum(raw, terminal[:, None])).cummax(-1).values
    result = torch.where(before, opening, closing)
    return torch.cat((initial[:, None], result[:, 1:-1], terminal[:, None]), -1)


@torch.no_grad()
def aperture_comfort(p, q, original, rows, model, lever, opened, closed, *, grasp,
                     low_m=CLEARANCE_LOW_M, high_m=CLEARANCE_HIGH_M, grid_size=APERTURE_GRID,
                     initial_contact_fade_m=None):
    """Invert real moving-jaw/selected-handle gaps at the initial EE corridor.

    The band has zero cost throughout, rather than preferring minimum opening.
    Empty space has no aperture preference. Capture fades over the final 3 cm.
    Rows may repeat (multiple routes for the same physical scene owner).
    """
    if not 0 <= low_m <= high_m:
        raise ValueError('Expected 0 <= low clearance <= high clearance')
    if grid_size < 2:
        raise ValueError('Aperture grid requires at least two samples')
    n, width = p.shape[:2]
    aa = opened[:, None].double()*torch.linspace(0, 1, grid_size, device=p.device)[None]
    owner = torch.arange(n, device=p.device)[:, None, None].expand(n, width, grid_size).reshape(-1)
    pose = torch.arange(width, device=p.device)[None, :, None].expand(n, width, grid_size).reshape(-1)
    angles = aa[:, None].expand(n, width, grid_size).reshape(-1)
    moving_query=getattr(lever,'moving_gap',None)
    if moving_query is None:
        _,moving,*_=lever.gaps(rows[owner],model,p[owner,pose],q[owner,pose],angles,maximum_distance=.08)
    else:
        moving=moving_query(rows[owner],model,p[owner,pose],q[owner,pose],angles,maximum_distance=.08)
    moving = moving.reshape(n, width, grid_size)
    remaining = torch.cat(((p[:, 1:]-p[:, :-1]).norm(dim=-1).flip(-1).cumsum(-1).flip(-1),
                           p.new_zeros(n, 1)), -1)
    fade = (remaining/.03).clamp(0, 1) if grasp else torch.ones_like(remaining)
    lower_gap, upper_gap = low_m*fade, high_m*fade

    if initial_contact_fade_m is not None:
        from gr00t.rl.robot_control.path_acceptance import prefix_weight
        _,initial_gap,*_=lever.gaps(rows,model,p[:,0],q[:,0],original[:,0],maximum_distance=.08)
        initial_gap=initial_gap.to(lower_gap)
        weight=prefix_weight(p,q,initial_contact_fade_m).to(lower_gap)
        inherited=(initial_gap<0)&torch.isfinite(initial_gap)
        # An inherited contact cannot achieve the comfortable band instantly.
        # Fade that soft deficit as the EE departs; the independent hard scene
        # and one-second contact history still decide whether motion is valid.
        lower_gap=torch.where(inherited[:,None],torch.lerp(lower_gap,initial_gap[:,None].expand_as(lower_gap),weight),lower_gap)
        upper_gap=torch.where(inherited[:,None],torch.lerp(upper_gap,initial_gap[:,None].expand_as(upper_gap),weight),upper_gap)

    def crossing(target):
        qualifies = (moving >= target[..., None]) & torch.isfinite(moving)
        found = qualifies.any(-1)
        j = torch.where(found, qualifies.long().argmax(-1), grid_size-1)
        i = (j-1).clamp_min(0)
        x = moving.gather(-1, i[..., None])[..., 0]
        y = moving.gather(-1, j[..., None])[..., 0]
        fraction = ((target-x)/(y-x).clamp_min(1e-12)).clamp(0, 1)
        return torch.lerp(aa.gather(1, i), aa.gather(1, j), fraction)

    low, high, seed = [crossing(v) for v in (upper_gap, lower_gap, (lower_gap+upper_gap)*.5)]
    def envelope(v):
        v = v.clone(); v[:, -1] = closed
        peak = v.argmin(-1)
        before = torch.arange(width, device=p.device)[None] < peak[:, None]
        return torch.where(before, v.cummin(-1).values,
                           v.flip(-1).cummin(-1).values.flip(-1))
    seed, low, high = map(envelope, (seed, low, high))
    free = moving[:, :, 0] >= upper_gap+.002
    low = torch.where(free, opened[:, None].double(), low)
    high = torch.where(free, torch.zeros_like(high), high)
    if not grasp:
        initial = original[:, 0]
        peak = original.argmin(-1)
        oldpeak = original.amin(-1)
        phase = ((original-initial[:, None])/(oldpeak-initial).clamp_max(-1e-8)[:, None]).clamp(0, 1)
        opening = torch.arange(width, device=p.device)[None] <= peak[:, None]
        needs_opening = initial > seed.amin(-1)
        offset = (initial-seed[:, 0])[:, None]*(1-torch.arange(width, device=p.device)/8).clamp(0, 1)[None]
        seed, low, high = [torch.where(needs_opening[:, None],
            torch.where(opening, initial[:, None]+phase*(v-initial[:, None]), v), v+offset)
            for v in (seed, low, high)]
    for value in (seed, low, high):
        value.copy_(torch.maximum(value.clamp_max(0), opened[:, None]))
        value[:, 0], value[:, -1] = original[:, 0], closed
    return seed, dict(low=torch.minimum(low, high).float(), high=torch.maximum(low, high).float(), slope=GAP_PER_RAD)


def contract_opening(raw, terminal, fraction):
    """Shrink the effective opening, including a clipped maximum plateau.

    The ordinary aperture controls still choose the curve. This joint-search
    coordinate contracts it toward its prescribed grasp aperture; it does
    not assign a pose, a closing waypoint, or a phase of robot motion.
    """
    return raw + fraction.reshape(-1, 1) * (terminal[:, None]-raw).clamp_min(0)


def opening_measures(a, lengths, dt):
    """Peak radians, actual opening exposure (rad s), and open seconds.

    Zero radians is physical closure; there is no invented angle threshold.
    Integrate the published piecewise-linear command, excluding padded samples.
    """
    active = torch.arange(a.shape[1]-1, device=a.device)[None] < lengths[:, None]-1
    opening = (-a).clamp_min(0)
    exposure = ((opening[:, :-1]+opening[:, 1:])*.5).masked_fill(~active, 0).sum(-1)*dt
    duration = active & ((opening[:, :-1] > 0) | (opening[:, 1:] > 0))
    valid = torch.arange(a.shape[1], device=a.device)[None] < lengths[:, None]
    peak = opening.masked_fill(~valid, 0).amax(-1)
    return torch.stack((peak, exposure, duration.sum(-1)*dt), -1)
