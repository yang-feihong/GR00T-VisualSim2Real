"""Shared target-handle soft objective and stage-specific path certificates.

The surface witness field guides descent/rotation/aperture jointly. It is not
an approximation of the hard validator: final selection calls that validator
unmodified on the actual retimed paths, until the first feasible iterate.
"""
import torch
from copy import copy
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.motion_math import _quat_conjugate
from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots
from gr00t.rl.auto_open.ee_release import release_path_clear
from gr00t.rl.robot_control.pose_planning import validate_pose_path
from .red_handle_acceptance import red_handle_rejection_counts


from .gripper_soft_objective import clearance_penalty


@torch.no_grad()
def certify_continuous_ik(p,q,length,roots,joints,limits,dt,*,witness=None,checked_mask=None,terminal_fade=False):
    """Check the published path on one continuous inverse branch.

    The previous Cartesian target stays fixed. Feedback is an inverse seed,
    not an EE boundary or implicit waypoint. Joint limits, pose tolerances,
    and the existing 3 rad/s adjacent-step standard remain unchanged.
    """
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid,solve_pose_targets
    seed=joints if witness is None else torch.where(
        torch.isfinite(witness[:,0]).all(-1,keepdim=True),witness[:,0],joints)
    initial=solve_pose_targets(p[:,0],q[:,0],base_position_world=roots[:,:3],
        base_orientation_world_xyzw=roots[:,[4,5,6,3]],
        initial_arm_joint_positions=seed,joint_limits=limits).arm_joint_positions
    seeds=initial[:,None].expand(-1,p.shape[1],-1).clone() if witness is None else witness.clone()
    seeds=torch.where(torch.isfinite(seeds).all(-1,keepdim=True),seeds,initial[:,None])
    seeds[:,0]=initial
    active=torch.arange(p.shape[1],device=p.device)[None]<length[:,None]
    query=active if checked_mask is None else checked_mask.clone()
    query[torch.arange(len(p),device=p.device),(length-1).clamp(0,p.shape[1]-1)]=True
    inverse=solve_pose_grid(p,q,roots,initial,limits,sample_seeds=seeds,query_mask=query)
    # Reference knots are numerical inverse seeds, never executed joints.
    # Validate continuity of the solved witness; nearest-reference seed jumps
    # must not add a second, unrelated hard rejection of an already smooth IK.
    valid,metrics=validate_pose_path(p,q,length,roots,initial,limits,
        sample_seeds=inverse.arm_joint_positions,inverse_result=inverse,checked_mask=checked_mask,
        start_residual_fade_m=.05,terminal_residual_fade_m=.05 if terminal_fade else None,
        max_joint_step_rad=3*dt)
    return valid,inverse,metrics


class JointRouteGuide:
    def retime(self,p,q,initial,opened,closed,**kwargs):
        if getattr(self,'in_place_release',False):
            from .release_constraints import release_departure_sample
            count=torch.full((len(p),),p.shape[1],device=p.device,dtype=torch.long)
            kwargs['command_boundary']=release_departure_sample(p,q,count)
        result=retime_grasp_knots(p,q,initial,opened,closed,**kwargs)
        if getattr(self,'in_place_release',False):
            from .release_constraints import release_departure_sample
            rp,rq,_,length=result
            self.release_phase_samples=release_departure_sample(rp,rq,length)
        return result

    def __init__(self,model,scene,nonhandle,lever,rows,opened,closed,dt,roots,joints,limits,*,future_levers=(),sweep_slack=None):
        self.model=copy(model)
        if model is not None:
            self.model.fixed=getattr(model,'withdrawal_fixed',model.fixed)
        self.scene,self.nonhandle,self.lever=scene,nonhandle,lever
        self.rows,self.opened,self.closed,self.dt=rows,opened,closed,dt
        self.roots,self.joints,self.limits=roots,joints,limits
        self.future_levers=()  # The optimization task concerns the given geometry.
        self.sweep_slack=roots.new_zeros(len(rows)) if sweep_slack is None else sweep_slack
        self.query_cap=.08
        self.future_clearance_history=[]
        self.certificate_attempts=torch.zeros_like(rows)
        self.mesh_valid=torch.zeros_like(rows,dtype=torch.bool)
        self.inverse_valid=torch.zeros_like(self.mesh_valid)
        self.inverse_checked=torch.zeros_like(self.mesh_valid)
        self.inverse_witness=None

    def inverse_seeds(self,p,length,owners,q=None):
        if not hasattr(self,'reference_positions'):
            return None
        ref=self.reference_positions[owners]
        score=(p[:,:,None]-ref[:,None]).square().sum(-1)
        if q is not None:
            dot=(q[:,:,None]*self.reference_orientations[owners,None]).sum(-1).abs().clamp_max(1)
            score=score+.02*(1-dot)
        nearest=score.argmin(-1)
        seeds=self.reference_joints[owners].gather(1,nearest[...,None].expand(-1,-1,6))
        return torch.where(torch.isfinite(seeds).all(-1,keepdim=True),seeds,self.joints[owners,None])

    def remember_inverse(self,owners,result):
        value=result.arm_joint_positions.detach()
        if self.inverse_witness is None or self.inverse_witness.shape[1]!=value.shape[1]:
            self.inverse_witness=value.new_full((len(self.rows),value.shape[1],6),torch.nan)
        self.inverse_witness[owners]=value

    def __call__(self,p,q,a):
        n=len(p);device=p.device
        # Differentiate spatial interpolation AND its rate-limited clock.
        # Frozen clocks can reverse the aperture gradient: opening changes
        # which part of the curve is evaluated at every controller tick.
        rp_live,rq_live,ra_live,rl=self.retime(p,q,a[:,0],self.opened,self.closed,
            dt=self.dt,capacity=getattr(self,'publication_capacity',None),aperture_knots=a.double(),continuous_clock=True,
            differentiable_clock=True)
        with torch.no_grad():
            rp,rq,ra=rp_live.detach(),rq_live.detach(),ra_live.detach()
            tick=torch.arange(rp.shape[1],device=device)[None]
            active=tick<rl[:,None];owner,sample=torch.where(active)
            actualp,actualq,actuala=rp[owner,sample],rq[owner,sample],ra[owner,sample]
            fg,mg,fn,mn,contacts=self.lever.gaps(self.rows[owner],self.model,
                actualp,actualq,actuala,maximum_distance=self.query_cap,return_points=True,distance_gradients=True)
            gaps=torch.stack((fg,mg),-1);normals=torch.stack((fn,mn),1)
            witness=actualp[:,None]+rotate(actualq[:,None],contacts)
            if self.future_levers:
                fields=[gaps];directions=[normals];touches=[contacts]
                for target in self.future_levers:
                    tf,tg,tn,tm,tc=target.gaps(self.rows[owner],self.model,actualp,actualq,actuala,
                        maximum_distance=self.query_cap,return_points=True,distance_gradients=True)
                    fields.append(torch.stack((tf,tg),-1));directions.append(torch.stack((tn,tm),1));touches.append(tc)
                worst=torch.stack(fields,1)-self.sweep_slack[owner,None,None]
                future_gaps,choice=worst.min(1)
                take=choice[:,None,:,None].expand(-1,1,-1,3)
                future_normals=torch.stack(directions,1).gather(1,take)[:,0]
                future_contacts=torch.stack(touches,1).gather(1,take)[:,0]
                future_witness=actualp[:,None]+rotate(actualq[:,None],future_contacts)
            # Hard start/end allowances belong to the stage certificate only.
            # Every actual published sample still owes the complete soft cost.
            certified=torch.ones(n,device=device,dtype=torch.bool)
        self.published_values=(rp_live,rq_live,ra_live,rl)

        wp=rp_live[owner,sample];wq=rq_live[owner,sample]
        ca=ra_live[owner,sample]
        local=rotate(_quat_conjugate(wq)[:,None],witness-wp[:,None])
        livegaps=gaps+((local-contacts)*normals).sum(-1)
        axis=rotate(self.model.moving_pose(actuala),self.model.axis.expand(len(owner),-1))
        velocity=torch.cross(axis,contacts[:,1]-self.model.pivot,dim=-1)
        angular_gap=-(velocity*normals[:,1]).sum(-1)
        angular_delta=(ca-ca.detach()).double()
        livegaps=livegaps+torch.stack((angular_delta*0,angular_delta*angular_gap),-1)
        # Inherited contacts are a hard-certificate allowance, never free
        # optimization cost. Both sides must be encouraged to separate.
        # Preserve distances until the optimizer combines body and red geometry.
        body_gaps=p.new_full((*rp_live.shape[:2],2),torch.inf)
        body_gaps[owner,sample]=livegaps.to(body_gaps)
        self.published_body_gaps=body_gaps
        comfort=torch.zeros_like(livegaps[:,0])
        if self.future_levers:
            future_local=rotate(_quat_conjugate(wq)[:,None],future_witness-wp[:,None])
            future_live=future_gaps+((future_local-future_contacts)*future_normals).sum(-1)
            future_velocity=torch.cross(axis,future_contacts[:,1]-self.model.pivot,dim=-1)
            future_angular_gap=-(future_velocity*future_normals[:,1]).sum(-1)
            future_live=future_live+torch.stack((angular_delta*0,angular_delta*future_angular_gap),-1)
            # Current measured clearance remains owed; add the worst clearance
            # over the return range without imposing a new hard admission gate.
            comfort=clearance_penalty(future_live).mean(-1)
        # Identical time-integrated target-handle cost in grasp and retract.
        # Start/end incursions are included; no inherited-contact mask enters.
        barrier=p.new_zeros(n)
        band=p.new_zeros(n).index_add_(0,owner,comfort)*self.dt
        self.future_clearance_history.append(band.detach())
        return barrier.float(),band.float(),certified


class ReleaseGuide(JointRouteGuide):
    @torch.no_grad()
    def certify(self,p,q,a,length,*,owners=None):
        if owners is None:
            owners=torch.arange(len(self.rows),device=self.rows.device)
        self.certificate_attempts[owners]+=1
        if getattr(self,'in_place_release',False):
            from .release_constraints import release_departure_sample
            if not hasattr(self,'release_phase_samples'):
                self.release_phase_samples=torch.zeros_like(self.rows)
            # A certificate belongs to these commands, never the last trial.
            self.release_phase_samples[owners]=release_departure_sample(p,q,length)
        mesh=torch.zeros_like(length,dtype=torch.bool)
        rates=torch.zeros_like(mesh);monotone=torch.zeros_like(mesh)
        release_counts=torch.zeros_like(length);collisions=torch.zeros_like(length)
        transits=torch.zeros((len(length),2),device=length.device,dtype=torch.long)
        fits=torch.where((length>0)&(length<=p.shape[1]))[0]
        if len(fits):
            phase={}
            if getattr(self,'in_place_release',False):
                phase=dict(panel_index=self.release_panel_index,handoff=self.release_phase_samples[owners[fits]])
            from .grasp_connection_search import published_rates_valid
            from .grasp_capture import closure_is_monotone
            rates[fits]=published_rates_valid(p[fits],q[fits],a[fits],length[fits],dt=self.dt)
            monotone[fits]=closure_is_monotone(a[fits],length[fits])
            mesh[fits]=rates[fits]&monotone[fits]
            if getattr(self,'in_place_release',False):
                from .release_constraints import release_constraint_counts
                release_counts[fits]=release_constraint_counts(self,p[fits],q[fits],a[fits],length[fits],owners=owners[fits])
                mesh[fits] &= release_counts[fits]==0
            from .route_collision_acceptance import collision_counts
            collision = collision_counts(self.model,self.scene,self.lever,self.rows[owners[fits]],
                p[fits],q[fits],a[fits],length[fits],self.dt,
                panel_index=phase.get('panel_index'),release_handoff=phase.get('handoff'))
            mesh[fits] &= collision==0
            collisions[fits]=collision
        from .jaw_transit_acceptance import jaw_transit_counts
        check=torch.where(mesh)[0]
        if len(check):
            transits[check]=jaw_transit_counts(self.model,self.lever,self.rows[owners[check]],
                p[check],q[check],a[check],length[check])
            mesh[check] &= transits[check].sum(-1)==0
        inverse=torch.zeros_like(mesh);check=torch.where(mesh)[0]
        if len(check):
            source=owners[check]
            inverse[check],solved,_=certify_continuous_ik(p[check].double(),q[check].double(),length[check],
                self.roots[source],self.joints[source],
                self.limits if self.limits.ndim==2 else self.limits[source],self.dt,
                witness=self.inverse_seeds(p[check],length[check],source,q=q[check]),
                terminal_fade=getattr(self,'terminal_residual_fade',False))
            self.remember_inverse(source,solved)
        self.mesh_valid[owners]=mesh
        self.inverse_checked[owners]=mesh
        self.inverse_valid[owners]=inverse
        if not hasattr(self,'certificate_components'):self.certificate_components=[]
        components={}
        for key,value in dict(rates=rates,monotone=monotone,release_counts=release_counts,
                              collisions=collisions,jaw_fixed_transits=transits[:,0],
                              jaw_moving_transits=transits[:,1],ik=inverse,admitted=mesh&inverse).items():
            full=torch.full((len(self.rows),),-1,device=value.device,dtype=torch.long)
            full[owners]=value.long();components[key]=full
        self.certificate_components.append(components)
        return mesh&inverse


class GraspGuide(JointRouteGuide):
    """The same objective; the existing grasp mesh/IK certificate adapter."""
    def __init__(self,*args,center,axis,half,radius,witness,reference_length,**kwargs):
        super().__init__(*args,**kwargs)
        self.center,self.axis,self.half,self.radius=center,axis,half,radius
        self.witness,self.reference_length=witness,reference_length

    def inverse_seeds(self,p,length,owners,q=None):
        if hasattr(self,'reference_positions'):
            return super().inverse_seeds(p,length,owners,q=q)
        ticks=torch.arange(p.shape[1],device=p.device)[None]
        time=ticks.to(p)/(length[:,None]-1).clamp_min(1)*(self.reference_length[owners,None]-1)
        left=time.long().clamp(0,self.witness.shape[1]-1)
        right=(left+1).clamp_max(self.witness.shape[1]-1)
        batch=owners[:,None]
        seeds=torch.lerp(self.witness[batch,left],self.witness[batch,right],(time-left)[...,None])
        return seeds

    @torch.no_grad()
    def certify(self,p,q,a,length,*,owners=None):
        from .grasp_connection_search import published_rates_valid
        from .grasp_capture import closure_is_monotone
        if owners is None:owners=torch.arange(len(self.rows),device=self.rows.device)
        self.certificate_attempts[owners]+=1
        active=torch.arange(p.shape[1],device=p.device)[None]<length[:,None]
        mesh=(length>0)&(length<=p.shape[1])&published_rates_valid(p,q,a,length,dt=self.dt)
        mesh &= closure_is_monotone(a,length)
        from .route_collision_acceptance import collision_counts
        collision = collision_counts(self.model,self.scene,self.lever,self.rows[owners],
                                     p,q,a,length,self.dt)
        mesh &= collision==0
        inverse=torch.zeros_like(mesh);check=torch.where(mesh)[0]
        if len(check):
            source=owners[check]
            limits=self.limits if self.limits.ndim==2 else self.limits[source]
            seeds=self.inverse_seeds(p[check],length[check],source,q=q[check])
            inverse[check],solved,_=certify_continuous_ik(p[check],q[check],length[check],self.roots[source],
                self.joints[source],limits,self.dt,witness=seeds,checked_mask=active[check],terminal_fade=True)
            self.remember_inverse(source,solved)
        self.mesh_valid[owners]=mesh;self.inverse_checked[owners]=mesh;self.inverse_valid[owners]=inverse
        return mesh&inverse


def smooth_execution_seconds(p,q,a,dt):
    """Differentiable upper bound of concurrent motion time at publication rates.

    max(segment times) <= norm4(times) <= 3**.25*max(segment times).
    This is an optimization objective, never a wall-clock search cutoff.
    """
    from gr00t.rl.robot_control import motion_limits
    from gr00t.rl.robot_control.motion_math import _quat_multiply
    if dt<=0:raise ValueError('Positive control timestep required')
    relative=_quat_multiply(q[:,1:],_quat_conjugate(q[:,:-1]))
    turn=2*torch.atan2(relative[...,1:].norm(dim=-1),relative[...,0].abs().clamp_min(1e-12))
    parts=torch.stack(((p[:,1:]-p[:,:-1]).norm(dim=-1)/motion_limits.EE_TRANSLATION_SPEED_M_S,
        turn/(motion_limits.EE_ROTATION_STEP_RAD/dt),
        (a[:,1:]-a[:,:-1]).abs()/motion_limits.GRIPPER_COMMAND_MAX_SPEED_RAD_S),-1)
    return torch.linalg.vector_norm(parts,ord=4,dim=-1).sum(-1)
