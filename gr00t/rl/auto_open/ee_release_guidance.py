"""Release surface guidance and final original-mesh/IK certification.

The surface witness field guides descent/rotation/aperture jointly. It is not
an approximation of the hard validator: final selection calls that validator
unmodified on the actual retimed paths, until the first feasible iterate.
"""
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.motion_math import _quat_conjugate
from gr00t.rl.auto_open.ee_gradient_route import nlerp
from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots
from gr00t.rl.auto_open.ee_release import release_path_clear,release_handoff
from gr00t.rl.robot_control.pose_planning import validate_pose_path


class ReleaseGuide:
    def __init__(self,model,scene,nonhandle,lever,rows,opened,closed,dt,roots,joints,limits,*,eligible=None):
        self.model,self.scene,self.nonhandle,self.lever=model,scene,nonhandle,lever
        self.rows,self.opened,self.closed,self.dt=rows,opened,closed,dt
        self.roots,self.joints,self.limits=roots,joints,limits
        self.eligible=torch.ones_like(rows,dtype=torch.bool) if eligible is None else eligible
        self.comfort_history=[]
        self.certificate_attempts=torch.zeros_like(rows)
        self.mesh_valid=torch.zeros_like(rows,dtype=torch.bool)
        self.inverse_valid=torch.zeros_like(self.mesh_valid)
        self.inverse_checked=torch.zeros_like(self.mesh_valid)

    def __call__(self,p,q,a):
        n=len(p);device=p.device
        with torch.no_grad():
            rp,rq,ra,rl=retime_grasp_knots(p.detach(),q.detach(),a[:,0].detach(),self.opened,self.closed,
                dt=self.dt,capacity=None,aperture_knots=a.detach().double())
            tick=torch.arange(rp.shape[1],device=device)[None]
            active=tick<rl[:,None];owner,sample=torch.where(active)
            # Map actual published samples back onto the differentiable carrier.
            # No ceil/float32-publication gradients enter the objective.
            anchor=p.detach()[:,:1]
            reference=q[:,:1].detach()
            sourceq=q.detach()*torch.where((q.detach()*reference).sum(-1,keepdim=True)<0,-1.,1.)
            targetq=rq[owner,sample]*torch.where((rq[owner,sample]*reference[owner,0]).sum(-1,keepdim=True)<0,-1.,1.)
            features=torch.cat((p.detach()-anchor,sourceq*.05,a.detach()[...,None]*.02),-1)
            target=torch.cat((rp[owner,sample]-anchor[owner,0],targetq*.05,ra[owner,sample,None]*.02),-1)
            left=features[owner,:-1];edge=features[owner,1:]-left
            fraction=(((target[:,None]-left)*edge).sum(-1)/edge.square().sum(-1).clamp_min(1e-20)).clamp(0,1)
            error=(target[:,None]-left-fraction[...,None]*edge).square().sum(-1)
            segment=error.argmin(-1);index=torch.arange(len(owner),device=device)
            fraction=fraction[index,segment]
            actualp,actualq,actuala=rp[owner,sample],rq[owner,sample],ra[owner,sample]
            fg,mg,fn,mn,contacts=self.lever.gaps(self.rows[owner],self.model,
                actualp,actualq,actuala,maximum_distance=.08,return_points=True)
            gaps=torch.stack((fg,mg),-1);normals=torch.stack((fn,mn),1)
            witness=actualp[:,None]+rotate(actualq[:,None],contacts)
            # This is a proposal guide only. Exact pair-specific inherited
            # contacts, new pairs, permanent separation and 1s clocks are all
            # evaluated by the unmodified full original-mesh predicate below.
            dense=p.new_full((n,rp.shape[1],2),.08);dense[owner,sample]=gaps.double()
            handoff=release_handoff(rp,rq,rl)
            clocks=(tick-handoff[:,None]).clamp_min(0)*self.dt
            inherited_dense=(dense[:,:1]<=0)&~((dense>0)&active[...,None]).cummax(1).values&(clocks[...,None]<1.-1e-9)
            inherited=inherited_dense[owner,sample]
            _,closed_gap,*_=self.lever.gaps(self.rows[owner],self.model,actualp,actualq,
                torch.zeros_like(actuala),maximum_distance=.08)
            free=closed_gap>=.014
            ramp=(sample.to(p.dtype)/handoff[owner].clamp_min(1)).clamp(0,1)
            # Dense selected-handle history is a guide/screen, never the
            # final original-convex/scene certificate. No full mesh/IK loop.
            certified=(((dense>=0)|inherited_dense)|~active[...,None]).all((-1,-2))

        cp=torch.lerp(p[owner,segment],p[owner,segment+1],fraction[:,None])
        cq=nlerp(q[owner,segment],q[owner,segment+1],fraction)
        ca=torch.lerp(a[owner,segment],a[owner,segment+1],fraction.to(a.dtype))
        wp=actualp+(cp-cp.detach());wq=actualq+(cq-cq.detach())
        local=rotate(_quat_conjugate(wq)[:,None],witness-wp[:,None])
        livegaps=gaps+((local-contacts)*normals).sum(-1)
        axis=rotate(self.model.moving_pose(actuala),self.model.axis.expand(len(owner),-1))
        velocity=torch.cross(axis,contacts[:,1]-self.model.pivot,dim=-1)
        angular_gap=-(velocity*normals[:,1]).sum(-1)
        angular_delta=(ca-ca.detach()).double()
        livegaps=livegaps+torch.stack((angular_delta*0,angular_delta*angular_gap),-1)
        violation=torch.where(inherited,torch.zeros_like(livegaps),(.0005-livegaps).clamp_min(0)).square().amax(-1)
        barrier=p.new_zeros(n).scatter_reduce_(0,owner,violation,reduce='amax',include_self=True)
        moving=livegaps[:,1]
        comfort=torch.where(free,torch.zeros_like(moving),(.006*ramp-moving).clamp_min(0)+(moving-.012).clamp_min(0)).square()
        comfort=torch.where(inherited[:,1],torch.zeros_like(comfort),comfort)
        band=p.new_zeros(n).index_add_(0,owner,comfort)/active.sum(-1).clamp_min(1)
        self.comfort_history.append(band.detach())
        return barrier.float(),band.float(),certified

    @torch.no_grad()
    def certify(self,p,q,a,length,*,owners=None):
        if owners is None:
            owners=torch.arange(len(self.rows),device=self.rows.device)
        self.certificate_attempts[owners]+=1
        mesh=torch.zeros_like(length,dtype=torch.bool)
        fits=torch.where((length>0)&(length<=p.shape[1]))[0]
        if len(fits):
            mesh[fits]=release_path_clear(self.model,self.scene,self.nonhandle,self.rows[owners[fits]],
                p[fits],q[fits],a[fits],length[fits],self.dt)
        inverse=torch.zeros_like(mesh);check=torch.where(mesh)[0]
        if len(check):
            source=owners[check]
            inverse[check],_=validate_pose_path(p[check].double(),q[check].double(),length[check],
                self.roots[source],self.joints[source],
                self.limits if self.limits.ndim==2 else self.limits[source],
                start_residual_fade_m=.05,deduplicate_requests=True)
        self.mesh_valid[owners]=mesh
        self.inverse_checked[owners]=mesh
        self.inverse_valid[owners]=inverse
        return mesh&inverse


def smooth_execution_seconds(p,q,a,dt):
    """Differentiable upper bound of concurrent motion time at publication rates.

    max(segment times) <= norm4(times) <= 3**.25*max(segment times).
    This is an optimization objective, never a wall-clock search cutoff.
    """
    from .grasp_routes import EE_TRANSLATION_SPEED_M_S, EE_ROTATION_STEP_RAD
    from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
    from gr00t.rl.robot_control.motion_math import _quat_multiply
    if dt<=0:raise ValueError('Positive control timestep required')
    relative=_quat_multiply(q[:,1:],_quat_conjugate(q[:,:-1]))
    turn=2*torch.atan2(relative[...,1:].norm(dim=-1),relative[...,0].abs().clamp_min(1e-12))
    parts=torch.stack(((p[:,1:]-p[:,:-1]).norm(dim=-1)/EE_TRANSLATION_SPEED_M_S,
        turn/(EE_ROTATION_STEP_RAD/dt),
        (a[:,1:]-a[:,:-1]).abs()/min(.5,GRIPPER_COMMAND_MAX_SPEED_RAD_S)),-1)
    return torch.linalg.vector_norm(parts,ord=4,dim=-1).sum(-1)
