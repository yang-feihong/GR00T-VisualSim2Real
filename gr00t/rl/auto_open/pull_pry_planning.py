"""Certify and execute the selected separated EE trajectory without yaw re-search."""
import math
import torch

from gr00t.rl.auto_open.pull_entry_gpu import quat_rotate, _yaw_rotate
from gr00t.rl.robot_control.precision import planning_precision
from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture


class PanelArcDeparture(SceneContactDeparture):
    """Use the shared pair history while querying hardware at future hinge angles."""
    def __init__(self,scene,rows,corners,margin,capacity,hinge,panel_index):
        self.hinge,self.panel_index=hinge,panel_index
        self.query_delta=hinge.new_zeros(len(rows))
        super().__init__(scene,rows,corners,margin,capacity)

    def _query(self,owners,corners,margin):
        if hasattr(self.scene,'clear_pairs_at_panel_angle'):
            pairs,strict=self.scene.clear_pairs_at_panel_angle(
                self.rows[owners],corners,margin,self.hinge[owners],self.query_delta,self.panel_index)
        else:
            strict=self.scene.clear_at_panel_angle(self.rows[owners],corners,margin,
                self.hinge[owners],self.query_delta,self.panel_index)
            pairs=strict.new_ones((*strict.shape,0))
        return pairs.reshape(len(owners),-1),strict.reshape(len(owners),-1).all(-1)

    def screen_at(self,owners,corners,margin,delta,times):
        self.query_delta=delta
        return self.screen(owners,corners,margin,times)

    def observe_at(self,owners,samples,corners,margin,delta,times,dt):
        self.query_delta=delta
        return self.observe(owners,samples,corners,margin,dt,sample_times_s=times)


def arc_reference_clock(p,q,delta,angular_speed,dt):
    """Planned reference times from the existing door-speed and EE slew limits.

    Geometry subdivisions are not separate control ticks. Feedback may take
    longer in simulation; this is a planning clock, not measured execution time.
    """
    angle=2*(q[:,1:]*q[:,:-1]).sum(-1).abs().clamp_max(1).acos()
    duration=torch.maximum((p[:,1:]-p[:,:-1]).norm(dim=-1)*dt/.003,angle*dt/.025)
    duration=torch.maximum(duration,(delta[:,1:]-delta[:,:-1]).abs()/angular_speed[:,None])
    return torch.cat((duration.new_zeros(len(p),1),duration.cumsum(-1)),-1)


def coupled_tip_pose(surface, tip_local, hinge, delta, orientation):
    contact = hinge+_yaw_rotate(delta,surface-hinge)
    return contact-quat_rotate(orientation,tip_local)


def yaw_rotate_quaternion(q, delta):
    c,s = (delta/2).cos(),(delta/2).sin()
    w,x,y,z = q.unbind(-1)
    return torch.stack((c*w-s*z,c*x-s*y,c*y+s*x,c*z+s*w),-1)


@planning_precision
def certify_linear_arc(state, rows, arc, geometry, scene, hinge, panel_index,
                       limits, joint_ids, reference, comfort_radius, angular_speed, dt):
    """Certify only the selected line; no yaw lattice or edge-search retries."""
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid
    from gr00t.rl.robot_control.motion_math import _quat_conjugate
    from gr00t.rl.robot_control.convex_mesh_collision import OriginalMeshScene
    scene=OriginalMeshScene(scene,geometry.mesh_spec)
    p, q, delta = (arc[k] for k in ('positions', 'orientations', 'delta'))
    n, t = p.shape[:2]
    if t != 721:
        raise ValueError('Selected pry certification requires 181 nodes with four subdivisions per edge')
    if not torch.isfinite(angular_speed).all() or (angular_speed<=0).any():
        raise ValueError('Pry planning needs positive finite configured angular speeds')
    # Certify the interpolation actually used by PaddedPathBank.sample_at,
    # including the float32 command publication, rather than a different curve.
    from gr00t.rl.robot_control.precision import published_tensor
    from gr00t.rl.robot_control.planning_geometry import _nlerp
    bank_p, bank_q = published_tensor(p[:,::4]), published_tensor(q[:,::4])
    index=torch.arange(t,device=p.device)
    lower=(index//4).clamp_max(180);upper=(lower+1).clamp_max(180)
    weight=(index%4).to(p)/4
    p=published_tensor(torch.lerp(bank_p[:,lower],bank_p[:,upper],weight[None,:,None]))
    q=published_tensor(_nlerp(bank_q[:,lower],bank_q[:,upper],weight[None]))
    signs = p.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    boxes_local = geometry.centers[:,:,None]+torch.einsum('njac,njka->njkc',
        geometry.axes, signs[None,None]*geometry.halves[:,:,None])
    initial = p[:,:1,None]+quat_rotate(q[:,:1,None],boxes_local)
    departure = PanelArcDeparture(scene, rows, initial, p.new_full((3,),.003), t, hinge, panel_index)
    clock = arc_reference_clock(p,q,delta,angular_speed.to(p),dt)
    clear = arc['valid'][:,None].expand(n,t).clone()
    owners, samples = torch.where(clear)
    for begin in range(0,len(owners),1024):
        oi,ss = owners[begin:begin+1024],samples[begin:begin+1024]
        boxes = p[oi,ss,None,None]+quat_rotate(q[oi,ss,None,None],boxes_local[oi])
        # Match candidate separation and insertion: one local 3mm OBB padding.
        from gr00t.rl.auto_open.gap_panel_separation import panel_margin_corners
        measured = hinge[oi,None,None]+_yaw_rotate(-delta[oi,ss,None,None].expand(boxes.shape[:-1]), boxes-hinge[oi,None,None])
        clear[oi,ss] &= scene.panel_clear(rows[oi],measured,p.new_full((3,),.003-1e-7),panel_index).all(-1)
        departure.observe_at(oi,ss,boxes,p.new_full((3,),.003),delta[oi,ss],clock[oi,ss],dt)
    diagnostics = dict(panel_clear_samples=clear.sum(-1))
    clear &= departure.sample_acceptance(torch.full((n,),t,device=rows.device,dtype=torch.long),dt,sample_times_s=clock)
    diagnostics['scene_clear_samples'] = clear.sum(-1)
    origin, ref, offset = reference
    local = quat_rotate(_quat_conjugate(ref)[:,None],p-origin[:,None])-offset[:,None]
    clear &= local[...,:2].norm(dim=-1)<=comfort_radius[:,None]
    diagnostics['comfort_clear_samples'] = clear.sum(-1)
    diagnostics['max_horizontal_radius_m'] = local[...,:2].norm(dim=-1).amax(-1)
    inverse = solve_pose_grid(p,q,state['root_states'][rows],state['dof_pos'][rows][:,joint_ids],limits,
                              query_mask=clear)
    if inverse is None:
        clear[:]=False
    else:
        joints=inverse.arm_joint_positions
        pe=inverse.position_error.norm(dim=-1)
        qe=2*torch.asin(inverse.orientation_error.norm(dim=-1).clamp(0,1))
        clear &= (pe<=.004)&(qe<=math.radians(1))&torch.isfinite(pe)&torch.isfinite(qe)
        clear &= ((joints>=limits[:,0])&(joints<=limits[:,1])).all(-1)
    diagnostics['final_clear_samples'] = clear.sum(-1)
    valid = arc['valid'] & clear.all(-1)
    return dict(positions=p[:,::4],orientations=q[:,::4],
        lengths=torch.where(valid,181,1),valid=valid,
        contact=p[:,0]+quat_rotate(q[:,0],arc['tip_local']),tip_local=arc['tip_local'],
        start_hinge_angle=arc['angles'][:,0],end_hinge_angle=arc['angles'][:,-1],
        diagnostics=diagnostics)


def selected_pose_step(position, orientation, target_position, target_orientation,
                       *, max_position_step=.003, max_rotation_step=.025):
    """Follow the selected EE bank with one shared translation/rotation clock."""
    from gr00t.rl.robot_control.planning_geometry import _slerp
    distance=(target_position-position).norm(dim=-1)
    angle=2*(target_orientation*orientation).sum(-1).abs().clamp_max(1).acos()
    progress=torch.minimum((max_position_step/distance.clamp_min(1e-12)).clamp_max(1),
                           (max_rotation_step/angle.clamp_min(1e-12)).clamp_max(1))
    return torch.lerp(position,target_position,progress[:,None]),_slerp(orientation,target_orientation,progress),progress
