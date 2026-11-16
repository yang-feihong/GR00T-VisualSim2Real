"""Passive base-first, arm-second approach planner.

The base route is immutable during arm search. Arm targets are constant-EE-
orientation rearward offsets relative to the measured initial body frame.
No actor writes, real-time replanning, fixed stow, or task recovery occurs here.
"""
import torch

from gr00t.rl.robot_control.precision import planning_precision, command_tensor, published_tensor
from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
from gr00t.rl.robot_control.motion_math import _quat_rotate, _yaw_from_wxyz
from gr00t.rl.robot_control.pose_collision import rotate_z
from gr00t.rl.robot_control.pose_planning import solve_pose_targets
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian


def arm_mask(model, env):
    changes = torch.zeros(1, len(env.dof_names), device=env.device, dtype=torch.bool)
    changes[:, env.arm_joint_ids] = True
    affected = model.affected_colliders(changes)[0]
    # The fixed arm pedestal precedes the first actuated arm joint. It belongs
    # to the arm envelope too; the dog base itself must remain in body queries.
    first_arm = int(env.arm_joint_ids[0])
    parent = next(parent for parent,joint,*_ in model.joints if joint == first_arm)
    if parent != 0:
        affected |= model.body_indices == parent
    return affected


@planning_precision
def plan_arm(env, state, goal, routes, body_valid, obstacles, *, rows=None):
    """Layered 1cm retraction search along a fixed, time-indexed base route.

    Graph layers are five control frames apart, with adjacent displacement
    transitions only. Minimize final retraction first, then integrated retraction.
    Every candidate edge and the selected route are checked at each control frame, with conservative
    FK joint-motion/SE2 sweep padding; rejected edges never get executed.
    """
    roots, allq = state['root_states'], state['dof_pos']
    if rows is not None:
        roots, allq = roots[rows], allq[rows]
        source_obstacles = obstacles
        source_rows = rows

        class SelectedObstacles:
            def clear(self, owners, corners, **kwargs):
                return source_obstacles.clear(source_rows[owners], corners, **kwargs)

        obstacles = SelectedObstacles()
    n, device = len(roots), roots.device
    rows = torch.arange(n, device=device)
    start = torch.cat((roots[:,:2], _yaw_from_wxyz(roots[:,3:7])[:,None]), -1)
    timeline = BasePoseTrajectory(n, device)
    timeline.install(rows, start, routes, float(env.dt))
    model = env._shared_robot_collision_model
    mask = arm_mask(model, env)
    # Actual initial FK is used, rather than a prescribed posture or nominal EE.
    q0 = allq[:,env.arm_joint_ids]
    p0, r0, _ = b2z1_gripper_pose_and_jacobian(
        roots[:,:3].double(), roots[:,[4,5,6,3]].double(), q0.double())
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    ori = _matrix_to_quaternion_wxyz(r0)
    d = roots.new_tensor([i*.01 for i in range(61)])
    k = len(d)
    yaw = start[:,2]
    direction = torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), -1).double()
    targets = p0[:,None]-d.double()[None,:,None]*direction[:,None]
    solved = solve_pose_targets(targets.reshape(-1,3), ori[:,None].expand(-1,k,-1).reshape(-1,4),
        base_position_world=roots[:,None,:3].double().expand(-1,k,-1).reshape(-1,3),
        base_orientation_world_xyzw=roots[:,None,[4,5,6,3]].double().expand(-1,k,-1).reshape(-1,4),
        initial_arm_joint_positions=q0[:,None].double().expand(-1,k,-1).reshape(-1,6),
        joint_limits=env.dof_pos_limits[env.arm_joint_ids].double())
    q = solved.arm_joint_positions.reshape(n,k,6).to(roots)
    reachable = solved.exact.reshape(n,k)
    # Zero withdrawal exactly preserves measured joints, independently of IK branch.
    q[:,0] = q0
    reachable[:,0] = True
    q = torch.nan_to_num(q)
    joint_bank = allq[:,None].expand(-1,k,-1).clone()
    joint_bank[:,:,env.arm_joint_ids] = q
    centers, axes = model.local_boxes(joint_bank.flatten(0,1))
    centers, axes = centers.to(roots), axes.to(roots)
    signs = roots.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    local = centers[:,mask,None]+torch.einsum('nbij,bkj->nbki', axes[:,mask], signs[None]*model.half.to(roots)[mask,None])
    local = local.reshape(n,k,*local.shape[1:])
    # Preserve initial measured roll/pitch, vary only ideal yaw/XY.
    initial_q = roots[:,None,None,None,3:7].expand(*local.shape[:-1],4)
    rotated = _quat_rotate(initial_q.reshape(-1,4),local.reshape(-1,3)).reshape_as(local)
    local = rotate_z(rotated, -yaw[:,None,None,None])
    stride = 5
    length = timeline.length
    ticks = int((int(length.max())-1+stride-1)//stride)+1
    columns = torch.arange(k,device=device)
    offsets = torch.tensor([-1,0,1],device=device)
    predecessors = columns[:,None]+offsets[None]
    boundary = (predecessors>=0)&(predecessors<k)
    predecessors = predecessors.clamp(0,k-1)
    previous_q = q[:,predecessors]
    next_q = q[:,:,None].expand_as(previous_q)
    radii = model.joint_motion_radii[env.arm_joint_ids]
    joint_motion = ((next_q-previous_q).abs()*radii).sum(-1)
    arm_radius = local.norm(dim=-1).amax((1,2,3))
    # Precompute all joint-edge geometries once. Durations 1..5 cover shortened
    # final layers exactly; each edge is subsequently checked at EVERY control
    # frame, before it is admitted to the dynamic program.
    edge_cache = {}
    def edge_geometry(duration):
        if duration in edge_cache:
            return edge_cache[duration]
        fraction = torch.arange(stride+1,device=device).to(roots).clamp_max(duration)/duration
        edge_q = torch.lerp(previous_q[:,:,:,None],next_q[:,:,:,None],fraction[None,None,None,:,None])
        owners = rows[:,None,None,None].expand(edge_q.shape[:-1]).reshape(-1)
        flat = edge_q.reshape(-1,6)
        pieces = []
        for begin in range(0,len(flat),2048):
            owner = owners[begin:begin+2048]
            joints = allq[owner].clone(); joints[:,env.arm_joint_ids] = flat[begin:begin+2048]
            center, ax = model.local_boxes(joints)
            center, ax = center.to(roots), ax.to(roots)
            cloud = center[:,mask,None]+torch.einsum('nbij,bkj->nbki',ax[:,mask],signs[None]*model.half.to(roots)[mask,None])
            quat = roots[owner,None,None,3:7].expand(*cloud.shape[:-1],4)
            cloud = _quat_rotate(quat.reshape(-1,4),cloud.reshape(-1,3)).reshape_as(cloud)
            pieces.append(rotate_z(cloud,-yaw[owner,None,None]))
        result = torch.cat(pieces).reshape(n,k,3,stride+1,*local.shape[2:])
        edge_cache[duration] = result
        return result

    def query(owner,cloud,poses,padding):
        world = rotate_z(cloud,poses[:,None,None,2])
        world += torch.cat((poses[:,:2],roots[owner,2:3]),-1)[:,None,None]
        center = world.mean(-2)
        vectors = torch.stack((world[:,:,4]-world[:,:,0],world[:,:,2]-world[:,:,0],world[:,:,1]-world[:,:,0]),-1)
        widths = vectors.norm(dim=-2).clamp_min(1e-8)
        axes = vectors/widths[...,None,:]
        half = widths/2+padding[:,None,None]
        world = center[:,:,None]+torch.einsum('nbij,nbkj->nbki',axes,signs[None,None]*half[:,:,None])
        result = torch.ones(len(owner),device=device,dtype=torch.bool)
        for begin in range(0,len(owner),1024):
            result[begin:begin+1024] = obstacles.clear(owner[begin:begin+1024],world[begin:begin+1024],margin=roots.new_full((3,),.006)).all(-1)
        return result

    initial_clear = query(rows,local[:,0],start,roots.new_zeros(n))
    costs = roots.new_full((n,k),float('inf'))
    costs[:,0] = torch.where(body_valid & initial_clear,0.,float('inf'))
    parents = torch.zeros(n,ticks,k,device=device,dtype=torch.long)
    endpoint_poses = goal.to(roots)
    endpoint_poses = torch.where(body_valid[:,None],endpoint_poses,start)
    endpoint_clear = query(rows[:,None].expand(-1,k).flatten(),local.flatten(0,1),
                           endpoint_poses[:,None].expand(-1,k,-1).reshape(-1,3),roots.new_zeros(n*k)).reshape(n,k)&reachable
    for tick in range(1,ticks):
        before = torch.minimum(torch.full_like(length,(tick-1)*stride),length-1)
        after = torch.minimum(torch.full_like(length,tick*stride),length-1)
        duration = after-before
        candidate = torch.isfinite(costs[:,predecessors]) & boundary[None] & reachable[:,:,None] & reachable[:,predecessors]
        candidate &= ((next_q-previous_q).abs().amax(-1) <= (duration*float(env.dt))[:,None,None]+1e-7)
        candidate &= (duration>0)[:,None,None]
        edge_clear = torch.zeros_like(candidate)
        for steps in range(1,stride+1):
            owner,target,edge = torch.where(candidate & (duration==steps)[:,None,None])
            if not len(owner):
                continue
            cloud = edge_geometry(steps)[owner,target,edge]
            time = before[owner,None]+torch.arange(stride+1,device=device)[None].clamp_max(steps)
            poses = timeline.poses[owner[:,None],time]
            # The same sweep bound used by the final selected-route validator.
            velocity = timeline.velocities[owner[:,None],time]
            sweep = float(env.dt)*(velocity[...,:2].norm(dim=-1)+arm_radius[owner,None]*velocity[...,2].abs())
            sweep += joint_motion[owner,target,edge,None]/steps
            padding = .5*sweep.amax(-1,keepdim=True).expand_as(time)
            ok = query(owner[:,None].expand_as(time).flatten(),cloud.flatten(0,1),poses.flatten(0,1),padding.flatten())
            edge_clear[owner,target,edge] = ok.reshape(len(owner),stride+1).all(-1)
        alternatives = costs[:,predecessors].masked_fill(~edge_clear,float('inf'))
        best, parent = alternatives.min(-1)
        parents[:,tick] = predecessors[columns[None],parent]
        finished = duration==0
        parents[finished,tick] = columns
        costs = torch.where(finished[:,None],costs,best+d[None])
    final_reachable = torch.isfinite(costs)
    valid = body_valid & final_reachable.any(-1)
    chosen = final_reachable.long().argmax(-1)  # ascending d => minimum endpoint
    minimum_endpoint = endpoint_clear.long().argmax(-1)
    indices = torch.zeros(n,ticks,device=device,dtype=torch.long)
    indices[:,-1] = chosen
    for tick in range(ticks-1,0,-1):
        indices[:,tick-1] = parents[rows,tick,indices[:,tick]]
    # Interpolate the selected joint realization; both commands share the exact clock.
    times = torch.arange(timeline.capacity,device=device)
    left = (times//stride).clamp_max(ticks-1)
    right = (left+1).clamp_max(ticks-1)
    remaining = (length[:,None]-1-left[None]*stride).clamp(1,stride)
    fraction = ((times%stride)[None].to(roots.dtype)/remaining).clamp_max(1)
    commands = torch.lerp(q[rows[:,None],indices[:,left]],q[rows[:,None],indices[:,right]],fraction[:,:,None])
    commands = torch.where((times[None]>=length[:,None]-1)[...,None],q[rows,chosen][:,None],commands)
    command_speed = (commands[:,1:]-commands[:,:-1]).abs().amax(-1)/float(env.dt)
    speed_ok = (command_speed <= 1.0001).all(-1)
    dense_ok = valid & speed_ok
    # Dense validation of actual interpolated commands, not just the graph nodes.
    for begin in range(0,int(length.max()),16):
        rr, tt = torch.where((times[None,begin:begin+16]<length[:,None]) & dense_ok[:,None])
        if not len(rr):
            continue
        tt = tt+begin
        joints = allq[rr].clone(); joints[:,env.arm_joint_ids] = commands[rr,tt]
        center, axes = model.local_boxes(joints)
        center, axes = center.to(roots), axes.to(roots)
        corners = center[:,mask,None]+torch.einsum('nbij,bkj->nbki',axes[:,mask],signs[None]*model.half.to(roots)[mask,None])
        initial_q = roots[rr,None,None,3:7].expand(*corners.shape[:-1],4)
        corners = _quat_rotate(initial_q.reshape(-1,4),corners.reshape(-1,3)).reshape_as(corners)
        corners = rotate_z(corners,(timeline.poses[rr,tt,2]-yaw[rr])[:,None,None])
        corners += torch.cat((timeline.poses[rr,tt,:2],roots[rr,2:3]),-1)[:,None,None]
        after = (tt+1).minimum(length[rr]-1)
        bound = ((commands[rr,after]-commands[rr,tt]).abs()*radii).sum(-1)
        velocity = timeline.velocities[rr,tt]
        radius = local[rr].norm(dim=-1).amax((1,2,3))
        bound += float(env.dt)*(velocity[:,:2].norm(dim=-1)+radius*velocity[:,2].abs())
        # Scene API accepts shared xyz margin; per-query sweep represented in OBB corners.
        center_world = corners.mean(-2)
        vectors = torch.stack((corners[:,:,4]-corners[:,:,0],corners[:,:,2]-corners[:,:,0],corners[:,:,1]-corners[:,:,0]),-1)
        lengths = vectors.norm(dim=-2).clamp_min(1e-8)
        world_axes = vectors/lengths[...,None,:]
        half = lengths/2+.5*bound[:,None,None]
        corners = center_world[:,:,None]+torch.einsum('nbij,nbkj->nbki',world_axes,signs[None,None]*half[:,:,None])
        ok = obstacles.clear(rr,corners,margin=roots.new_full((3,),.006)).all(-1)
        bad = rr[~ok]; dense_ok[bad] = False
    commands = published_tensor(commands)
    positions, orientations = ee_paths(roots, timeline, commands)
    env.coupled_approach_ee_positions = positions
    env.coupled_approach_ee_orientations = orientations
    report = dict(arm_graph_valid=valid,arm_joint_speed_valid=speed_ok,arm_dense_valid=dense_ok,
        arm_retraction_m=d[chosen],arm_peak_retraction_m=d[indices].amax(-1),arm_initial_clear=initial_clear,arm_minimum_endpoint_retraction_m=d[minimum_endpoint],
        arm_endpoint_available=endpoint_clear.any(-1),arm_endpoint_candidates=endpoint_clear,
        arm_ik_candidates=reachable,base_path_frames=length)
    return timeline, commands, dense_ok, report


@planning_precision
def ee_paths(roots, timeline, commands):
    """Convert certified joint realizations to the existing Cartesian interface."""
    from gr00t.rl.robot_control.motion_math import _quat_multiply, _yaw_quat
    n = len(roots)
    rows = torch.arange(n,device=roots.device)
    length = timeline.length
    times = torch.arange(timeline.capacity,device=roots.device)
    yaw = _yaw_from_wxyz(roots[:,3:7])
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    positions = roots.new_zeros(n,timeline.capacity,3)
    orientations = roots.new_zeros(n,timeline.capacity,4); orientations[:,:,0] = 1.
    owner,time = torch.where(times[None]<length[:,None])
    for begin in range(0,len(owner),4096):
        rr,tt = owner[begin:begin+4096],time[begin:begin+4096]
        base = torch.cat((timeline.poses[rr,tt,:2],roots[rr,2:3]),-1)
        quat = _quat_multiply(_yaw_quat(timeline.poses[rr,tt,2]-yaw[rr]),roots[rr,3:7])
        p,r,_ = b2z1_gripper_pose_and_jacobian(base.double(),quat[:,[1,2,3,0]].double(),commands[rr,tt].double())
        positions[rr,tt] = p.to(roots)
        orientations[rr,tt] = _matrix_to_quaternion_wxyz(r).to(roots)
    active = times[None]<length[:,None]
    positions = torch.where(active[:,:,None],positions,positions[rows,length-1][:,None])
    orientations = torch.where(active[:,:,None],orientations,orientations[rows,length-1][:,None])
    return positions, orientations


class CoupledRouteAcceptance:
    """Certify each sampled body route with the arm before accepting its target.

    Calls contain only pending rows. Successful rows are never overwritten;
    obstacle owners always refer back to the original environment batch.
    """

    def __init__(self, env, state, obstacles):
        self.env, self.state, self.obstacles = env, state, obstacles
        roots = state['root_states']
        n = len(roots)
        self.timeline = BasePoseTrajectory(n, roots.device)
        start = torch.cat((roots[:,:2], _yaw_from_wxyz(roots[:,3:7])[:,None]), -1)
        self.timeline.install(torch.arange(n, device=roots.device), start, start[:,None], float(env.dt))
        self.commands = state['dof_pos'][:,env.arm_joint_ids][:,None].expand(-1,self.timeline.capacity,-1).clone()
        self.positions = roots.new_zeros(n,self.timeline.capacity,3)
        self.orientations = roots.new_zeros(n,self.timeline.capacity,4)
        self.orientations[:,:,0] = 1.
        self.valid = torch.zeros(n, device=roots.device, dtype=torch.bool)
        self.report = {}
        self.body_candidates = torch.zeros(n, device=roots.device, dtype=torch.long)
        self.arm_rejections = torch.zeros_like(self.body_candidates)
        self.timing_attempts = torch.zeros_like(self.body_candidates)
        self.timing_successes = torch.zeros_like(self.body_candidates)
        self.timing_extra_s = roots.new_zeros(n)

    def __call__(self, rows, goal, routes):
        timeline, commands, valid, report = plan_arm(
            self.env, self.state, goal, routes,
            torch.ones(len(rows),device=rows.device,dtype=torch.bool),
            self.obstacles, rows=rows)
        # The nominal-speed graph gets first priority. Only rejected rows enter
        # the existing bounded local rhythm search, before resampling the target.
        from gr00t.rl.auto_open.coupled_timing import plan_local_timing
        nominal_valid = valid.clone()
        eligible = torch.where(~valid & report['arm_initial_clear'] & report['arm_endpoint_available'])[0]
        if len(eligible):
            owners = rows[eligible]
            self.timing_attempts[owners] += 1
            result = plan_local_timing(self.env, self.state, owners,
                                      timeline.poses[eligible], timeline.length[eligible], self.obstacles)
            selected = eligible[result.valid]
            original = rows[selected]
            poses = result.poses[result.valid]
            timeline.poses[selected] = poses
            timeline.velocities[selected] = 0.
            delta = poses[:, 1:] - poses[:, :-1]
            delta[..., 2] = torch.atan2(delta[..., 2].sin(), delta[..., 2].cos())
            timeline.velocities[selected, :-1] = delta / float(self.env.dt)
            timeline.length[selected] = result.lengths[result.valid]
            commands[selected] = result.joints[result.valid].to(commands)
            valid[selected] = True
            for name in ('arm_graph_valid', 'arm_joint_speed_valid', 'arm_dense_valid'):
                report[name][selected] = True
            report['arm_retraction_m'][selected] = result.endpoint_retraction_m[result.valid].to(report['arm_retraction_m'])
            report['arm_peak_retraction_m'][selected] = result.peak_retraction_m[result.valid].to(report['arm_peak_retraction_m'])
            report['base_path_frames'][selected] = result.lengths[result.valid]
            self.timing_successes[original] += 1
            self.timing_extra_s[original] = result.extra_time_s[result.valid]
        report['arm_nominal_graph_valid'] = nominal_valid
        if len(eligible):
            # Use exactly the retimed base/joint clock for the executed EE path.
            positions, orientations = ee_paths(self.state['root_states'][rows],timeline,commands)
            self.env.coupled_approach_ee_positions = positions
            self.env.coupled_approach_ee_orientations = orientations
        self.body_candidates[rows] += 1
        self.arm_rejections[rows] += (~valid).long()
        # Retain the last rejected plan for diagnostics only. It is never executed.
        for name in ('poses','velocities','length','index','first_segment_end'):
            getattr(self.timeline,name)[rows] = getattr(timeline,name)
        self.commands[rows] = command_tensor(commands)
        self.positions[rows] = command_tensor(self.env.coupled_approach_ee_positions)
        self.orientations[rows] = command_tensor(self.env.coupled_approach_ee_orientations)
        self.valid[rows] = valid
        for name,value in report.items():
            if name not in self.report:
                self.report[name] = value.new_zeros((len(self.valid),*value.shape[1:]))
            self.report[name][rows] = value
        return valid

    def finish(self):
        self.env.coupled_approach_ee_positions = self.positions
        self.env.coupled_approach_ee_orientations = self.orientations
        self.report.update(body_route_candidates=self.body_candidates,
                           arm_plan_rejections=self.arm_rejections,
                           body_route_available=self.body_candidates>0,
                           local_timing_attempts=self.timing_attempts,
                           local_timing_successes=self.timing_successes,
                           local_timing_extra_s=self.timing_extra_s)
        return self.timeline, self.commands, self.valid, self.report
