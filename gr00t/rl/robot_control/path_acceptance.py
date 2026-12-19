"""Acceptance predicates for continuation from measured state; no motion generation."""

from functools import lru_cache

import torch
from gr00t.rl.robot_control.contact_regions import (
    CONTACT_SEPARATION_TOLERANCE_M, InitialContactRegions, contact_seed_margin,
)


# Simulator stops are compliant. This covers numerical stop overshoot (including
# basket seed 132's 2.28e-5 rad), not the planner's inward joint safety margin.
PHYSICAL_JOINT_TOLERANCE_RAD = 1e-4
INITIAL_CONTACT_GRACE_S = 1.0


def contact_departure_mask(gaps, active, dt, *, sample_times_s=None, allow_escape=None, initial_gaps=None, separation_mask=None):
    """Measured initial contact may last <1s; separation permanently ends it.

    No depth-monotonicity requirement. Unknown/padded samples cannot establish
    contact or separation, and a virtual path without sample zero inherits none.
    Callers retain their normal endpoint-clearance checks.
    """
    initial = active[:, :1] & (gaps[:, :1] <= 0)
    if initial_gaps is not None:
        source = torch.as_tensor(initial_gaps,device=gaps.device,dtype=gaps.dtype).reshape(-1,1)
        if len(source) != len(gaps):
            raise ValueError('Measured contact origins must match the trajectory owners')
        initial |= active[:,:1] & torch.isfinite(source) & (source <= 0)
    if allow_escape is not None:
        initial &= allow_escape[:, None]
    separation = ((gaps > CONTACT_SEPARATION_TOLERANCE_M) if separation_mask is None else separation_mask) & active
    if initial_gaps is not None:
        # A virtual command at reference zero cannot prove that the measured
        # start has already separated. Subsequent samples retain normal history.
        separation[:,0] &= ~(torch.isfinite(source[:,0]) & (source[:,0]<=0))
    separated = separation.cummax(1).values
    if sample_times_s is None:
        sample_times_s = torch.arange(gaps.shape[1], device=gaps.device,
                                      dtype=gaps.dtype)[None] * dt
    # A nominal t=1s must not slip under the deadline after float conversion.
    inherited = initial & ~separated & (sample_times_s < INITIAL_CONTACT_GRACE_S-1e-9)
    return (((gaps > 0) | inherited) & torch.isfinite(gaps)) | ~active


def contact_departure(gaps, active, dt, *, sample_times_s=None, allow_escape=None,
                      endpoint_clearance_m=None, initial_gaps=None):
    valid = contact_departure_mask(gaps, active, dt, sample_times_s=sample_times_s,
                                   allow_escape=allow_escape,initial_gaps=initial_gaps).all(1)
    if endpoint_clearance_m is None:
        return valid
    last = (torch.arange(gaps.shape[1], device=gaps.device)[None]
            .expand_as(active).masked_fill(~active, -1).amax(1))
    endpoint = gaps.gather(1, last.clamp_min(0)[:, None])[:, 0]
    return valid & ((last < 0) | (endpoint >= endpoint_clearance_m))


class SceneContactDeparture:
    """Carry measured contact identities through a sampled motion search.

    Search probes are only screens: the existing dense selected-path check
    supplies every timed sample and certifies separation/recontact history.
    Anonymous mesh queries remain strict rather than inheriting other pairs.
    """

    def __init__(self, scene, rows, corners, margin, capacity, *, allow_escape=None, terminal_corners=None, allow_arrival=None, initial_corners=(), part_bodies=None, initial_region_motion_m=0.):
        self.regions = None
        self.scene, self.rows = scene, rows
        self.initial_pairs, self.initial_strict = self._query(
            torch.arange(len(rows), device=rows.device), corners, margin)
        # Geometry inheritance and command continuity have different origins.
        # The previous command remains the trajectory start; measured contact
        # geometry additionally seeds the bounded initial neighborhood.
        if part_bodies is None:
            part_bodies = getattr(scene, 'contact_part_bodies', None)
        if part_bodies is not None:
            if callable(part_bodies):
                part_bodies = part_bodies(rows)
            starts = list(initial_corners)
            source = getattr(scene, 'contact_start_corners', None)
            if source is not None:
                actual = source(rows)
                if actual is not None:
                    starts.append(actual)
            seed_margin = contact_seed_margin(margin).to(corners)
            owners = torch.arange(len(rows), device=rows.device)
            near, _ = self._query(owners, corners, seed_margin)
            for actual in starts:
                more, finite = self._query(owners, actual, seed_margin)
                self.initial_strict &= finite
                near &= more
            world=getattr(scene,'contact_region_corners',lambda r,c:c)
            region_corners=world(rows,starts[-1] if starts else corners)
            parts=region_corners.shape[1]
            if near.shape[-1] % parts:
                raise ValueError('Contact identities must preserve moving-part ownership')
            shape = (len(rows), parts, near.shape[-1]//parts)
            allowed = ~near.reshape(shape)
            if allow_escape is not None:
                allowed &= allow_escape[:, None, None]
            # The measured start establishes part adjacency when available.
            bounds = getattr(scene, 'contact_obstacle_bounds', None)
            bounds = None if bounds is None else bounds(rows)
            if bounds is not None and bounds.shape[:2] != (len(rows),shape[-1]):
                raise ValueError('Contact obstacle metadata must follow authored pair order')
            obstacle_bodies=getattr(scene,'contact_obstacle_bodies',None)
            obstacle_bodies=None if obstacle_bodies is None else obstacle_bodies(rows)
            self.regions = InitialContactRegions(allowed, region_corners, part_bodies, bounds,
                obstacle_bodies=obstacle_bodies,
                additional_corners=tuple(world(rows,v) for v in [corners]+starts[:-1]),
                patch_margin=seed_margin,motion_bound_m=initial_region_motion_m)
            self.initial_pairs = ~self.regions.allowed
            self.region_margin = seed_margin + CONTACT_SEPARATION_TOLERANCE_M
        if allow_escape is not None:
            self.initial_pairs = self.initial_pairs | ~allow_escape[:,None]
        self.initial_clear = self.initial_strict & self.initial_pairs.all(-1)
        self.start_pairs = self.initial_pairs
        self.terminal_pairs = None
        if terminal_corners is not None:
            # A certified destination is a boundary condition, not a new gate.
            self.terminal_pairs, _ = self._query(
                torch.arange(len(rows), device=rows.device), terminal_corners, margin)
            if allow_arrival is not None:
                self.terminal_pairs |= ~allow_arrival[:,None]
            self.initial_pairs = self.initial_pairs & self.terminal_pairs
        # Initially clear pairs can never inherit contact. Their complete
        # contribution is a per-sample strict bit; only initial contacts need
        # a pair-specific separation/recontact history.
        counts = (~self.initial_pairs).sum(-1)
        width = int(counts.max()) if len(rows) else 0
        self.contact_indices = torch.zeros((len(rows), width),device=rows.device,dtype=torch.long)
        self.contact_present = torch.arange(width,device=rows.device)[None] < counts[:,None]
        owner, pair = torch.where(~self.initial_pairs)
        offsets = counts.cumsum(0)-counts
        slot = torch.arange(len(owner),device=rows.device)-offsets[owner]
        self.contact_indices[owner,slot] = pair
        shape = (len(rows), capacity)
        self.pairs = self.initial_pairs.new_ones((*shape, width))
        self.separations = self.pairs.clone()
        self.strict = self.initial_strict.new_ones(shape)
        self.observed = self.initial_strict.new_zeros(shape)
        self.pair_clear = self.initial_strict.new_ones(shape)

    def _query(self, owners, corners, margin):
        pairs,strict,_=self._query_with_separation(owners,corners,margin)
        return pairs,strict

    def _query_with_separation(self, owners, corners, margin):
        pairs, strict = self._query_pairs(owners, corners, margin)
        separation=pairs
        if self.regions is not None and self.regions.count:
            farther,finite=self._query_pairs(owners,corners,self.region_margin)
            world=getattr(self.scene,'contact_region_corners',lambda r,c:c)(self.rows[owners],corners)
            local=self.regions.local_pairs(owners,world)
            eligible=self.regions.allowed[owners]
            terminal=getattr(self,'terminal_pairs',None)
            arrival=torch.zeros_like(local) if terminal is None else ~terminal[owners] & ~local
            strict &= (pairs | local | ~eligible | arrival).all(-1)
            nominal=self.regions.clear(owners,pairs | ~local)
            confirmed=self.regions.clear(owners,farther | ~local)
            separation=torch.where(eligible,confirmed,pairs)
            grouped=torch.where(eligible,nominal,pairs)
            separation=torch.where(arrival,pairs,separation)
            pairs=torch.where(arrival,pairs,grouped)
            strict &= finite
        if self.regions is not None:
            strict &= self.initial_strict[owners]
        return pairs,strict,separation

    def _query_pairs(self, owners, corners, margin):
        rows = self.rows[owners]
        if (getattr(self,'boolean_when_no_contacts',False)
                and bool(self.initial_pairs[owners].all())):
            strict=self.scene.clear(rows,corners,margin).reshape(len(owners),-1).all(-1)
            # With no inherited contacts, any collision must reject the sample;
            # its authored identity cannot affect acceptance or departure rules.
            return strict.new_ones((len(owners),self.initial_pairs.shape[-1])),strict
        if hasattr(self.scene, 'clear_pairs'):
            result = self.scene.clear_pairs(rows, corners, margin)
            if isinstance(result, tuple):
                pairs, strict = result
            else:
                pairs, strict = result, result.new_ones(result.shape[:2])
        else:
            strict = self.scene.clear(rows, corners, margin)
            pairs = strict.new_ones((*strict.shape, 0))
        return pairs.reshape(len(owners), -1), strict.reshape(len(owners), -1).all(-1)

    def screen(self, owners, corners, margin, times_s, *, remaining_s=None):
        pairs, strict = self._query(owners, corners, margin)
        inherited = ~self.initial_pairs[owners] & (times_s[:, None] < INITIAL_CONTACT_GRACE_S-1e-9)
        if remaining_s is not None and self.terminal_pairs is not None:
            # A conservative screen does not infer separation from unsampled
            # times. Dense validation still certifies departure and recontact.
            inherited |= ~self.terminal_pairs[owners] & (remaining_s[:,None] < INITIAL_CONTACT_GRACE_S-1e-9)
        return strict & (pairs | inherited).all(-1)

    def record(self, owners, samples, pairs, strict, *, separations=None):
        """Store exactly the full predicate, factoring out non-inherited pairs."""
        required = (pairs | ~self.initial_pairs[owners]).all(-1)
        contacts = pairs.gather(1,self.contact_indices[owners]) | ~self.contact_present[owners]
        self.pairs[owners,samples] = contacts
        separation=pairs if separations is None else separations
        self.separations[owners,samples]=separation.gather(1,self.contact_indices[owners]) | ~self.contact_present[owners]
        self.strict[owners,samples] = strict & required
        self.observed[owners,samples] = True
        self.pair_clear[owners,samples] = pairs.all(-1)

    def observe(self, owners, samples, corners, margin, dt, *, sample_times_s=None):
        pairs, strict, separation = self._query_with_separation(owners, corners, margin)
        self.record(owners,samples,pairs,strict,separations=separation)
        times = samples*dt if sample_times_s is None else sample_times_s
        inherited = ~self.initial_pairs[owners] & (times[:, None] < INITIAL_CONTACT_GRACE_S-1e-9)
        return strict & (pairs | inherited).all(-1)

    def finish(self, lengths, dt, *, sample_times_s=None):
        return self.sample_acceptance(lengths,dt,sample_times_s=sample_times_s).all(-1)

    def sample_acceptance(self, lengths, dt, *, sample_times_s=None):
        """Expose the same history predicate to lazy searches without resetting it."""
        times = torch.arange(self.observed.shape[1], device=lengths.device)[None]
        active = times < lengths[:, None]
        valid = ~active | (self.observed & self.strict)
        count = self.pairs.shape[-1]
        if count:
            # Reduce bounded batches of collider pairs. Materializing every
            # pair x time float field and cummax index at once cost GiB for
            # 100 environments, although the final result is only [env,time].
            failures = torch.zeros_like(valid, dtype=torch.int32)
            for begin in range(0, len(lengths)*count, 256):
                flat = torch.arange(begin, min(begin+256,len(lengths)*count),device=lengths.device)
                owner, pair = flat//count, flat%count
                pairs = self.pairs[owner, :, pair]
                gaps = torch.where(pairs, 1., -1.)
                okay = contact_departure_mask(gaps, active[owner], dt,
                    allow_escape=self.contact_present[owner,pair] & ~self.start_pairs[owner,self.contact_indices[owner,pair]],
                    sample_times_s=None if sample_times_s is None else sample_times_s[owner],
                    separation_mask=self.separations[owner,:,pair],
                    initial_gaps=None if self.regions is None else gaps.new_full((len(owner),),-1.))
                if self.terminal_pairs is not None:
                    reverse = (lengths[owner,None]-1-times).clamp(0, pairs.shape[1]-1)
                    reverse_gaps = gaps.gather(1, reverse)
                    reverse_times = None
                    if sample_times_s is not None:
                        clock = sample_times_s[owner]
                        reverse_times = clock.gather(1,(lengths[owner]-1)[:,None])-clock.gather(1,reverse)
                    arrival = contact_departure_mask(reverse_gaps, active[owner], dt,
                        allow_escape=self.contact_present[owner,pair] & ~self.terminal_pairs[owner,self.contact_indices[owner,pair]],
                        sample_times_s=reverse_times)
                    okay |= arrival.gather(1,reverse)
                failures.scatter_add_(0,owner[:,None].expand_as(okay),(~okay).to(torch.int32))
            valid &= failures == 0
        last = (lengths-1).clamp(0, self.pairs.shape[1]-1).long()
        batch=torch.arange(len(lengths),device=lengths.device)
        if self.terminal_pairs is None:
            valid[batch,last] &= self.pair_clear[batch,last]
        return valid


def packed_contact_departure(gaps, positions, owner, sample, dt, *, allow_escape=None,
                             endpoint_clearance_m=0., sample_times_s=None):
    """Same predicate for packed IK collision queries; preserve original indices."""
    dense = gaps.new_zeros(positions.shape[:2])
    active = torch.zeros(positions.shape[:2], device=gaps.device, dtype=torch.bool)
    dense[owner, sample], active[owner, sample] = gaps, True
    okay = contact_departure_mask(dense, active, dt, allow_escape=allow_escape,
                                  sample_times_s=sample_times_s)
    last = torch.arange(dense.shape[1], device=gaps.device)[None].expand_as(active).masked_fill(~active, -1).amax(1)
    okay[owner, sample] &= (sample != last[owner]) | (gaps >= endpoint_clearance_m)
    return okay[owner, sample]


def prefix_weight(positions, orientations=None, distance_m=.05):
    """Numerical inverse-residual allowance fades over travelled distance.

    Rotation uses a 10cm reference radius. Accumulated travel prevents a return
    to the initial pose from renewing the allowance. A stationary hold inherits
    the same allowance throughout; neither length nor endpoint creates a veto.
    """
    step = (positions[:, 1:] - positions[:, :-1]).norm(dim=-1)
    if orientations is not None:
        # Chord-to-angle form is well conditioned near identity; q and -q agree.
        a, b = orientations[:, 1:], orientations[:, :-1]
        chord = torch.minimum((a - b).norm(dim=-1), (a + b).norm(dim=-1))
        step = step + .4 * torch.asin((chord / 2).clamp(0, 1))
    travel = torch.cat((step.new_zeros(len(step), 1), step.cumsum(-1)), -1)
    span = torch.as_tensor(distance_m, device=step.device, dtype=step.dtype)
    return (1 - travel / span[..., None].clamp_min(1e-8)).clamp(0, 1) * (span[..., None] > 0)


def packed_prefix_allowance(values, nominal, positions, orientations, owner, sample,
                            *, lower=False, distance_m=.05, start_mask=None):
    """Return per-sample inherited allowance for packed, row-major path solves.

    Paths without a queried initial sample get no allowance. Virtual candidate
    targets must not use this function: only continuations of the real start
    (measured state or the last published EE command) inherit its residual.
    """
    initial = values.new_full((len(positions),), nominal)
    first = sample == 0
    initial[owner[first]] = values[first]
    excess = (nominal - initial if lower else initial - nominal).clamp_min(0)
    if start_mask is not None:
        excess = torch.where(start_mask, excess, torch.zeros_like(excess))
    weight = prefix_weight(positions, orientations, distance_m)[owner, sample]
    return excess[owner] * weight.to(values.dtype)


@lru_cache(maxsize=16)
def _urdf_physical_limits(device, dtype):
    from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
    from gr00t.rl.utils.b2z1_asset import ROBOT_URDF

    return torch.as_tensor(read_arm_joint_limits(ROBOT_URDF, margin_rad=0).copy(),
                           device=device, dtype=dtype)


def physical_arm_margin(env, state, rows):
    """Actual physical stops, never the planner's inward safety margin."""
    arms = state["dof_pos"][rows][:, env.arm_joint_ids]
    bounds = getattr(env, "hard_dof_pos_limits", None)
    bounds = (_urdf_physical_limits(arms.device, arms.dtype) if bounds is None
              else bounds[env.arm_joint_ids].to(arms))
    return torch.minimum(arms - bounds[:, 0], bounds[:, 1] - arms).amin(-1)


def terminal_weight(positions, orientations, lengths, distance_m=.05):
    """Fade a fixed destination's inherited residual over the final travel.

    Ragged padding contributes no travel. Returning earlier to the same pose
    does not renew the allowance; only the final approach inherits it.
    """
    ticks = torch.arange(positions.shape[1], device=positions.device)[None]
    reverse = (lengths[:,None]-1-ticks).clamp(0,positions.shape[1]-1)
    p = positions.gather(1,reverse[...,None].expand(-1,-1,3))
    q = orientations.gather(1,reverse[...,None].expand(-1,-1,4))
    weight = prefix_weight(p,q,distance_m)
    return weight.gather(1,reverse) * (ticks<lengths[:,None])
