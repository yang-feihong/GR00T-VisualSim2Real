"""Nested deterministic sparse coverage about one default surface frame.

Only y and three small fixed-base rotations are sampled. x is the nearest
hard-admissible axial coordinate; z is solved by the closing-axis alignment
protocol. There is no random/quasirandom generator or stratum replacement.
"""
import math
from functools import lru_cache
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.motion_math import _quat_multiply

# Nested deterministic sparse index shells. Index cost bounds simultaneous
# perturbations, rather than allocating the corners of a Cartesian rectangle.
# y indices: 0, +/-0.5, +/-1, mapped to the analytic allowed interval.
# Rotation levels: 0, +/-5, +/-10,
# +/-20, +/-40 degrees. All rules are shared by every object and scene.
# Encoding scale for normalized y indices; actual y comes from the admissible domain.
NORMAL_OFFSET_LIMIT_M=.025
MIN_RETREAT_M=.05
# Geometrically admitted coordinate charts, with a common local 4D sampler.
# Primary chart has rank budget4; each alternative has budget3. The default
# gets one extra refinement level, not a different hand-tuned sampling rule.
from itertools import product
_LOCAL_INDEX=tuple(sorted(product(range(-2,3),range(-4,5),range(-4,5),range(-4,5)),key=lambda v:(sum(abs(x) for x in v),v)))
_CHART_BANK=tuple((base,v) for base in range(4) for v in _LOCAL_INDEX if sum(abs(x) for x in v)<=(4 if base==0 else 3))
SAMPLE_COUNT=len(_CHART_BANK)
assert SAMPLE_COUNT==686

def uniform_pose_grid(reference):
    """Local parameters for all chart slots; disabled charts never enter IK."""
    index=torch.tensor([v for _,v in _CHART_BANK],device=reference.device,dtype=torch.long)
    angles=reference.new_tensor([0.,5.,10.,20.,40.])*(math.pi/180)
    return torch.cat((index[:,:1].to(reference.dtype)*.0125,angles[index[:,1:].abs()]*index[:,1:].sign()),-1)

def sampling_base_indices(reference):
    return torch.tensor([base for base,_ in _CHART_BANK],device=reference.device,dtype=torch.long)

def sampling_shells(reference):
    return torch.tensor([sum(abs(x) for x in v)+(base!=0) for base,v in _CHART_BANK],device=reference.device,dtype=torch.long)


def grid_orientations(default, frames, grid):
    """Extrinsic rotations about fixed base axes: Rx, then Ry, then Rz.

    q = Rz(rz)*Ry(ry)*Rx(rx)*q_default; axes are expressed in the task frame.
    """
    q = default[:,None].expand(-1,len(grid),-1) if default.ndim==2 else default
    for i in range(3):
        half=grid[:,i+1]/2
        axis=frames[:,:,i] if frames.ndim==3 else frames[...,i]
        turn=torch.cat((half.cos()[None,:,None].expand(len(default),-1,-1),
            (axis[:,None] if frames.ndim==3 else axis)*half.sin()[None,:,None]),-1)
        q=_quat_multiply(turn,q)
    return q


def grasp_bases(state, nominal, profile, *, target_centers=None):
    """Return four padded bases and their count, in the current task frame.

    Insensitive: closing is arm mount->target bearing rotated +90deg in top view.
    At zero horizontal distance, use body heading for the undefined bearing.
    Sensitive: nominal already obeys the object's admissible face; enumerate
    its equivalent signs and, only when admitted, the other broad face pair.
    Top/side affect this function only, never the local sampler below.
    """
    top=profile['top_allowed']; sensitive=profile['direction_sensitive']
    from gr00t.rl.utils.b2z1_asset import read_arm_mount
    root=state['root_states']
    mount=root[:,:3]+_quat_rotate(root[:,3:7],nominal.new_tensor(read_arm_mount()[0]))
    # Surface O is on the entry ray through the geometric volume center.
    # Its horizontal bearing from M matches this center for top and side entry.
    target=state['object_state'][:,:3] if target_centers is None else target_centers
    toward=target[:,:2]-mount[:,:2]
    body=_quat_rotate(state['root_states'][:,3:7],nominal.new_tensor([1,0,0]))
    toward=torch.where((toward.norm(dim=-1)>1e-8)[:,None],toward,body[:,:2])
    bearing=torch.atan2(toward[:,1],toward[:,0])
    # Looking down from +vertical, closing/tool Z is MO rotated +90deg.
    # Top enters vertically down; side enters horizontally along MO.
    # Fix the sign geometrically, independently of the measured wrist.
    yaw=bearing+torch.where(top,bearing.new_full(bearing.shape,math.pi/2),0.)
    half=yaw/2
    turn=torch.stack((half.cos(),half*0,half*0,half.sin()),-1)
    c=math.sqrt(.5)
    canonical=torch.where(top[:,None],nominal.new_tensor([c,0.,c,0.]),
                          nominal.new_tensor([c,-c,0.,0.]))
    primary=torch.where(sensitive[:,None],nominal,_quat_multiply(turn,canonical))
    both=(profile.get('direction_sensitive_two_axis',torch.zeros_like(top))
          &profile['top_long_axis_graspable_size']&profile['top_short_axis_graspable_size'])
    # A direction-insensitive top object also admits the orthogonal closing
    # axis. Cover the periodic spin by four equal sectors about the same
    # arm-mount-to-object reference; the first base remains the scoring reference.
    # Every candidate still passes its measured closing-width constraint.
    count=torch.where(sensitive,torch.where(both,4,2),torch.where(top,4,1))
    # First base is always primary. The remaining bases are symmetry operations
    # on the supported face system, independent of a particular scene or seed.
    offset=nominal.new_tensor([0.,math.pi,math.pi/2,-math.pi/2])
    h=offset/2
    symmetry=torch.stack((h.cos(),h*0,h*0,h.sin()),-1)
    bases=_quat_multiply(symmetry[None],primary[:,None])
    return bases,count


@lru_cache(maxsize=512)
def _cached_hull_planes(shape, data):
    """CPU topology cache for geometry-free offline callers, not sample search."""
    import numpy as np
    from scipy.spatial import ConvexHull
    return ConvexHull(np.frombuffer(data, dtype=np.float64).reshape(shape)).equations


def surface_base_frames(state, points, mask, bases, centers, target_geometry=None):
    """Fixed surface origins and (x,y,z) axes for all admitted grasp bases.

    Production uses one batched target ray query. The offline fallback caches
    convex-hull topology; its ray/plane intersections are batched tensor math.
    No origin is recomputed for a perturbed candidate wrist.
    """
    from gr00t.rl.pick.insertion import nominal_insertion_direction
    from gr00t.rl.pick.reference_placement import _open_fingertips
    x = nominal_insertion_direction(bases.flatten(0, 1)).reshape(*bases.shape[:2], 3)
    tips = _open_fingertips().to(points)
    z = _quat_rotate(bases, tips[1]-tips[0])
    z = z-(z*x).sum(-1, keepdim=True)*x
    z = z/z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    y = torch.linalg.cross(z, x)
    world = _quat_rotate(state['object_state'][:,None,3:7], points)+state['object_state'][:,None,:3]
    if target_geometry is not None:
        radius = (world-centers[:,None]).norm(dim=-1).masked_fill(~mask, 0).amax(-1)+.01
        start = centers[:,None]-x*radius[:,None,None]
        end = centers[:,None]+x*radius[:,None,None]
        origins, _, distances = target_geometry.rays(start, end)
        found = torch.isfinite(distances) & (distances >= 0) & (distances <= 2*radius[:,None]+1e-6)
    else:
        # Mesh preprocessing only; all four base intersections run together.
        import numpy as np
        clouds = points.detach().cpu().double().numpy()
        masks = mask.detach().cpu().numpy()
        planes = [_cached_hull_planes(v[m].shape, np.ascontiguousarray(v[m]).tobytes())
                  for v,m in zip(clouds,masks)]
        count = max(len(p) for p in planes)
        eq = points.new_zeros(len(points),count,4)
        live = torch.zeros(len(points),count,device=points.device,dtype=torch.bool)
        for i,p in enumerate(planes):
            eq[i,:len(p)] = points.new_tensor(p);live[i,:len(p)] = True
        inverse = state['object_state'][:,3:7].clone();inverse[:,1:] *= -1
        local_x = _quat_rotate(inverse[:,None], x)
        local_g = _quat_rotate(inverse, centers-state['object_state'][:,:3])
        den = torch.einsum('nfi,nbi->nbf',eq[...,:3],local_x)
        value = (eq[...,:3]*local_g[:,None]).sum(-1)+eq[...,3]
        safe = torch.where(den.abs()>1e-12,den,torch.ones_like(den))
        entry = (-value[:,None]/safe).masked_fill(~live[:,None] | (den>=-1e-12),-torch.inf).amax(-1)
        origins = centers[:,None]+entry[...,None]*x
        found = torch.isfinite(entry)
    return origins, torch.stack((x,y,z),-1), found


def intersect_sample_interval(lower, upper, intercept, slope, minimum):
    """Intersect a parameter DOMAIN with intercept+slope*t >= minimum.

    This never receives or clips a sampled position.
    """
    safe = torch.where(slope.abs()>1e-10,slope,torch.ones_like(slope))
    bound = (minimum-intercept)/safe
    lower = torch.where(slope>1e-10,torch.maximum(lower,bound),lower)
    upper = torch.where(slope<-1e-10,torch.minimum(upper,bound),upper)
    impossible = (slope.abs()<=1e-10) & (intercept<minimum)
    lower = torch.where(impossible,torch.full_like(lower,torch.inf),lower)
    return lower, upper


def nearest_aligned_positions(origins, frames, centers, orientations, world, mask,
                              minimum_height, grid):
    """Keep grid y; solve z alignment and nearest x analytically, never sample them.

    e is AF's component perpendicular to insertion. Solve (G-C).e=0 by
    translating along base z. It is the existing centering protocol expressed
    in the agreed base coordinates, with y held fixed.
    C(r)=O+y*by+z0*bz-r*(bx-z1*bz).
    """
    from gr00t.rl.pick.insertion import nominal_insertion_direction
    from gr00t.rl.pick.reference_placement import _open_fingertips
    bx,by,bz=(frames[:,:,i][:,None] for i in range(3)) if frames.ndim==3 else (frames[...,i] for i in range(3))
    coordinates=grid[None] if grid.ndim==2 else grid
    directions=nominal_insertion_direction(orientations.flatten(0,1)).reshape(len(origins),orientations.shape[1],3)
    tips=_quat_rotate(orientations[:,:,None],_open_fingertips().to(origins)[None,None])
    mean=tips.mean(-2)
    e=tips[:,:,1]-tips[:,:,0]
    e=e-(e*directions).sum(-1,keepdim=True)*directions
    e=e/e.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    denominator=(bz*e).sum(-1)
    safe=torch.where(denominator.abs()>1e-8,denominator,torch.ones_like(denominator))
    seed=(origins[:,None] if origins.ndim==2 else origins)+by*coordinates[...,0,None]
    reference = centers[:,None] if centers.ndim == 2 else centers
    z0=((reference-seed)*e).sum(-1)/safe
    z1=(bx*e).sum(-1)/safe
    c0=seed+bz*z0[...,None]
    retreat_vector=bx-bz*z1[...,None]
    zero=c0-mean
    near=torch.einsum('npi,nci->ncp',world,directions).masked_fill(~mask[:,None],torch.inf).amin(-1)
    front=((tips-mean[:,:,None])*directions[:,:,None]).sum(-1).amax(-1)
    intercept=near-(c0*directions).sum(-1)-front
    coefficient=(retreat_vector*directions).sum(-1)
    lower=torch.zeros_like(intercept);upper=torch.full_like(lower,torch.inf)
    lower,upper=intersect_sample_interval(lower,upper,intercept,coefficient,MIN_RETREAT_M)
    lower,upper=intersect_sample_interval(lower,upper,zero[...,2],-retreat_vector[...,2],minimum_height)
    valid=(denominator.abs()>1e-8)&(coefficient>1e-8)&torch.isfinite(lower)&(lower<=upper)
    # The nearest member of the legal interval; no axial random/grid coordinate.
    r=torch.where(valid,lower,torch.zeros_like(lower))
    z=z0+r*z1
    positions=zero-retreat_vector*r[...,None]
    positions=positions.masked_fill(~valid[...,None],torch.nan)
    details=dict(pregrasp_candidate_position_domain_valid=valid,
        pregrasp_axial_coordinate_m=r,pregrasp_normal_shift_m=coordinates[...,0].expand_as(r),
        pregrasp_alignment_z_m=z,pregrasp_axial_intercept_world_m=zero,
        pregrasp_axial_retreat_vector_world=retreat_vector,
        pregrasp_candidate_axial_sample_lower_m=lower,
        pregrasp_candidate_axial_sample_upper_m=upper,
        pregrasp_closing_alignment_error_m=((reference-(positions+mean))*e).sum(-1))
    return positions,directions,valid,details


def raise_top_candidate_bank(positions, valid, top, ground):
    """Translate each top-grasp bank as a whole, preserving every pair delta."""
    lowest = positions[...,2].masked_fill(~valid,torch.inf).amin(-1)
    shift = torch.where(top & valid.any(-1),(ground+.30-lowest).clamp_min(0),0.)
    delta = torch.zeros_like(positions[:,0]);delta[:,2] = shift
    return positions+delta[:,None], shift


def base_z_references(state, world, mask, origins, frames, bases, centers,
                      base_valid, geometry=None, basket_model=None,
                      maximum_query_points=32768):
    """Determine the existing nominal wall accommodation once per base.

    Origins and axes stay on the object. This is an unsampled z protocol,
    resolved BEFORE constructing local four-dimensional candidates. The scalar
    reference is shared by the entire base bank; no candidate is repaired.
    """
    z = centers.new_zeros(base_valid.shape)
    conflict = torch.zeros_like(base_valid)
    evaluated = torch.zeros_like(base_valid)
    if geometry is None and basket_model is None:
        return z, conflict, evaluated
    if basket_model is None and not hasattr(geometry, 'rays'):
        return z, conflict, evaluated
    count = bases.shape[1]
    grid = centers.new_zeros(count,4)
    probe, axes, valid, _ = nearest_aligned_positions(
        origins, frames, centers, bases, world, mask,
        centers.new_full(base_valid.shape,-torch.inf),grid)
    from gr00t.rl.pick.grasp_band import target_edges
    topology = target_edges(world, mask)
    ids = torch.where((base_valid & valid).flatten())[0]
    chunk = max(1, maximum_query_points // max(1,world.shape[1]))
    from gr00t.rl.pick.straight_insertion import plane_side_placement
    for begin in range(0,len(ids),chunk):
        selected = ids[begin:begin+chunk]
        owner = selected // count
        _, detail = plane_side_placement(
            {k:v[owner] for k,v in state.items()}, world_points=world[owner],
            points=None, mask=mask[owner],
            target_topology=tuple(e[owner] for e in topology), q=bases.flatten(0,1)[selected],
            start=probe.flatten(0,1)[selected], axis=axes.flatten(0,1)[selected],
            basket=basket_model,
            obstacle_geometry=geometry.select(owner) if geometry is not None else None)
        bad = detail['start_plane_side_conflict']
        offset = (detail['start_wall_adjustment_world_m'] * frames[...,2].flatten(0,1)[selected]).sum(-1)
        z.flatten()[selected] = torch.where(bad,torch.zeros_like(offset),offset)
        conflict.flatten()[selected] = bad
        evaluated.flatten()[selected] = True
    return z, conflict, evaluated
