"""A fixed insertion line, followed by Cartesian feedback; no feasibility gate."""
import math
from types import SimpleNamespace
import torch
from gr00t.rl.auto_open.motion_math import _quat_distance
from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.pick.insertion import balanced_placement, tool_cloud, nominal_insertion_direction
from gr00t.rl.pick.pocket import gripper_pocket_geometry, gripper_contact_profiles
from gr00t.rl.pick.root_clearance import root_surface_clearance, root_surface_triangles
from gr00t.rl.pick.planning import retime_grasp_approach_batch

ROOT_DISTANCE_M = .006
TIP_SUPPORT_DISTANCE_M = .006


def finger_surfaces(collision, reference):
    from gr00t.rl.pick.basket_edge_entry import edge_fixed_surfaces
    fixed, _ = edge_fixed_surfaces(collision, reference)
    _, moving = collision._gripper_local_surfaces(reference)
    return fixed, moving


def insertion_start(state, points, mask, q, standoff, collision, *, basket=None):
    """Choose lateral placement ONCE, before approaching the line's start."""
    local_state = dict(state, ee_orn=q)
    # This is solely a geometric centering seed, never a minimum-entry rule.
    local_state.pop('basket_edge_active', None)
    local, _ = tool_cloud(local_state, points, mask)
    lo = local.masked_fill(~mask[..., None], torch.inf).amin(1)
    hi = local.masked_fill(~mask[..., None], -torch.inf).amax(1)
    pocket = gripper_pocket_geometry(str(points.device), points.dtype)
    center = points.new_zeros(len(points), 1, 1, 3)
    center[:, 0, 0, 0] = pocket['front_x'] - (hi[:, 0]-lo[:, 0])/2
    center[:, 0, 0, 1] = -(lo[:, 1]+hi[:, 1])/2
    local_state['open_angle'] = points.new_full((len(points),), torch.pi/3)
    placed, _, _, _, _ = balanced_placement(
        local_state, local, center, pocket, gripper_contact_profiles(str(points.device)))
    capture = state['object_state'][:, :3] - _quat_rotate(q, placed[:, 0, 0])
    axis = nominal_insertion_direction(q)
    # Same axial standoff as pregrasp; only its transverse placement changes.
    relative = placed[:, 0, 0].clone()
    relative[:, 0] = pocket['front_x'] + standoff - lo[:, 0]
    start = state['object_state'][:, :3] - _quat_rotate(q, relative)
    diagnostic = {}
    if basket is not None:
        roots = state['root_states']
        inverse = roots[:, 3:7].clone(); inverse[:, 1:] *= -1
        world = _quat_rotate(state['object_state'][:, None, 3:7], points)+state['object_state'][:, None, :3]
        body = _quat_rotate(inverse[:, None], world-roots[:, None, :3])
        low = body.masked_fill(~mask[..., None], torch.inf).amin(1)
        high = body.masked_fill(~mask[..., None], -torch.inf).amax(1)
        mid = (low+high)/2
        directions = points.new_tensor([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0]])
        probes = mid[:, None, None].expand(-1,4,3,-1).clone()
        probes[:,:,:,2] = torch.stack((low[:,2],mid[:,2],high[:,2]),-1)[:,None]
        _, normals, distances = basket.geometry.rays(probes, probes+directions[None,:,None]*.6)
        halfwidth = torch.stack((high[:,0]-low[:,0],high[:,0]-low[:,0],high[:,1]-low[:,1],high[:,1]-low[:,1]),-1)/2
        gaps = (distances-halfwidth[:,:,None]).masked_fill(normals[...,:2].norm(dim=-1)<.8, torch.inf).amin(-1)
        gap, side = gaps.min(-1)
        inward = _quat_rotate(roots[:,3:7],-directions[side])
        fixed, moving = finger_surfaces(collision, start)
        clouds = [fixed,moving]
        centers=[]
        # Two physical jaws, not per-environment iteration.
        for cloud in clouds:
            section = (cloud[None,:,0]>=lo[:,0:1]+center[:,0,:,0]-1e-6) & (cloud[None,:,0]<=hi[:,0:1]+center[:,0,:,0]+1e-6)
            section = torch.where(section.any(-1)[:,None],section,torch.ones_like(section))
            cloud_world = _quat_rotate(q[:,None], cloud[None])+capture[:,None]-state['object_state'][:,None,:3]
            projection = (cloud_world*inward[:,None]).sum(-1)
            lower = projection.masked_fill(~section, torch.inf).amin(-1)
            upper = projection.masked_fill(~section,-torch.inf).amax(-1)
            centers.append((lower+upper)/2)
        jaw_center = torch.stack(centers,-1).amin(-1)
        obj_proj = ((world-state['object_state'][:,None,:3])*inward[:,None]).sum(-1)
        object_near = obj_proj.masked_fill(~mask,torch.inf).amin(-1)
        # If the nominal equal-margin pose does not fit, place the wall jaw
        # toward the middle of the actual gap. Intersections are permitted.
        desired_center = object_near-gap/2
        move = (desired_center-jaw_center).clamp_min(0)
        move = torch.where(torch.isfinite(gap),move,0)
        transverse = inward-(inward*axis).sum(-1,keepdim=True)*axis
        shift = transverse*move[:,None]/transverse.square().sum(-1,keepdim=True).clamp_min(1e-8)
        start = start+shift
        diagnostic.update(start_wall_gap_m=gap,start_wall_side=side,start_wall_adjustment_world_m=shift,
                          start_wall_finger_center_target_m=desired_center)
    diagnostic['lateral_placement_world_m'] = start
    return start, diagnostic


def plan_straight_insertion(state, points, mask, dt, *, capacity=4096, collision, target_geometry):
    """Use the measured start and wrist; solve only distance along one axis."""
    start = state['ee_pos'].clone()
    q = state['ee_orn'].clone()
    axis = state.get('insertion_axis_world', nominal_insertion_direction(q))
    axis = axis/axis.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    top = axis[:,2] < -.7
    fixed, moving = finger_surfaces(collision,start)
    # Distal caps of both jaws at the commanded 60deg aperture.
    tips = torch.cat((fixed[fixed[:,0]>=fixed[:,0].max()-1e-5],moving[moving[:,0]>=moving[:,0].max()-1e-5]))
    tip_world = _quat_rotate(q[:,None],tips[None])+start[:,None]
    normal = state.get('support_normal_world',start.new_tensor([0,0,1]).expand_as(start))
    support_point = state.get('support_point_world',torch.cat((start[:,:2],state['support_z'][:,None]),-1))
    height = ((tip_world-support_point[:,None])*normal[:,None]).sum(-1).amin(-1)
    toward = -(axis*normal).sum(-1)
    floor_length = ((height-TIP_SUPPORT_DISTANCE_M)/toward.clamp_min(1e-8)).clamp_min(0)
    floor_length = torch.where(top,floor_length,torch.inf)
    world = _quat_rotate(state['object_state'][:,None,3:7],points)+state['object_state'][:,None,:3]
    distance = start.new_zeros(len(start))
    complete = torch.zeros(len(start),device=start.device,dtype=torch.bool)
    # Trace in the target-relative world frame: millimetre steps must not be
    # rounded away by kilometre-scale environment translations.
    query_target = target_geometry
    query_start = start
    if hasattr(target_geometry,'origins'):
        query_target = SimpleNamespace(**vars(target_geometry))
        query_start = start-target_geometry.origins
        query_target.origins = torch.zeros_like(target_geometry.origins)
    # Sphere tracing measures the same finite inner-palm surface. It cannot
    # generate transverse motion, rotate the wrist, or reject an environment.
    trace_iterations = 0
    for trace_step in range(256):
        if bool(complete.all()):break
        pos = query_start+distance[:,None]*axis
        gap = root_surface_clearance(query_target,pos,q,maximum_distance_m=.08,query_mask=~complete)
        trace_iterations += 1
        complete |= (gap<=ROOT_DISTANCE_M+.00002)|(distance>=floor_length)
        advance = (gap-ROOT_DISTANCE_M).clamp_min(0)
        distance = torch.where(complete,distance,torch.minimum(distance+advance,floor_length))
    if not bool(complete.all()):
        raise RuntimeError('Root-distance iteration exceeded 256 steps; inspect frozen reference geometry')
    goal = start+distance[:,None]*axis
    root_gap = root_surface_clearance(query_target,query_start+distance[:,None]*axis,q,maximum_distance_m=.08)
    support_gap = height-distance*toward
    path,_ = retime_grasp_approach_batch(torch.stack((start,goal),1),q[:,None].expand(-1,2,-1),goal,dt,
                                       capacity=capacity,transit_speed_m_s=.035,capture_speed_m_s=.035)
    inverse=q.clone();inverse[:,1:]*=-1
    local = _quat_rotate(inverse[:,None],world-goal[:,None])
    near = local[...,0].masked_fill(~mask,torch.inf).amin(-1)
    far = local[...,0].masked_fill(~mask,-torch.inf).amax(-1)
    tip = fixed[:,0].max()
    return path,dict(insertion_start_world_m=start,grasp_goal_world_m=goal,grasp_orientation_world_wxyz=q,
                     insertion_axis_world=axis,insertion_distance_m=distance,opening_angle_rad=start.new_full((len(start),),torch.pi/3),
                     root_distance_m=root_gap,tip_support_distance_m=support_gap,
                     endpoint_at_support=top&(support_gap<=TIP_SUPPORT_DISTANCE_M+.00002),
                     endpoint_at_root=root_gap<=ROOT_DISTANCE_M+.00002,
                     object_entry_depth_m=tip-near,object_axis_extent_m=far-near,
                     depth_search_found=torch.ones(len(start),device=start.device,dtype=torch.bool),
                     reference_object_state_world=state['object_state'],root_trace_iterations=trace_iterations,
                     selection_policy='fixed_start_direction_wrist_root_or_top_support_endpoint',
                     length_source='single_straight_line_no_feasibility_rejection')


class StraightInsertionFeedback:
    """Correct axial and transverse error; stalled tracking completes insertion."""
    def __init__(self,count,device):
        self.offset=torch.zeros(count,3,device=device)
        self.anchor=torch.zeros_like(self.offset)
        self.orientation_anchor=torch.zeros(count,4,device=device);self.orientation_anchor[:,0]=1
        self.still_time=torch.zeros(count,device=device)
        self.correction_time=torch.zeros(count,device=device)
        self.stalled=torch.zeros(count,device=device,dtype=torch.bool)

    def begin(self,rows,actual,orientation=None):
        self.offset[rows]=0;self.anchor[rows]=actual
        if orientation is not None:self.orientation_anchor[rows]=orientation
        self.still_time[rows]=0;self.correction_time[rows]=0;self.stalled[rows]=False

    def command(self,rows,reference,actual,dt):
        error=reference-actual
        error=torch.where(error.abs()<=.0005,0.,error)
        delta=(1.5*dt*error).clamp(-.02*dt,.02*dt)
        self.offset[rows]+=delta
        return reference+self.offset[rows]

    def observe(self,rows,actual,reference,dt,actual_orientation=None,reference_orientation=None):
        moved=(actual-self.anchor[rows]).norm(dim=-1)>=.001
        if actual_orientation is not None:
            moved |= _quat_distance(actual_orientation,self.orientation_anchor[rows])>=.01
            self.orientation_anchor[rows]=torch.where(moved[:,None],actual_orientation,self.orientation_anchor[rows])
        self.anchor[rows]=torch.where(moved[:,None],actual,self.anchor[rows])
        correcting=(reference-actual).norm(dim=-1)>.004
        if actual_orientation is not None:
            correcting |= _quat_distance(actual_orientation,reference_orientation)>.06
        self.still_time[rows]=torch.where(moved|~correcting,0.,self.still_time[rows]+dt)
        self.correction_time[rows]=torch.where(correcting,self.correction_time[rows]+dt,0.)
        self.stalled[rows]=(self.still_time[rows]>=1.5)&(self.correction_time[rows]>=1.5)
        return self.stalled[rows]
