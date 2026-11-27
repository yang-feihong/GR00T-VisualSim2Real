"""Closure-axis feedback over an admitted joint EE/aperture trajectory."""
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.motion_math import _quat_conjugate
from gr00t.rl.robot_control.planning_geometry import _slerp


def _closure_axis(model, orientation, opened):
    fixed=model.fixed_triangles.reshape(-1,3).mean(0)
    moving=rotate(model.moving_pose(opened.double())[:,None],model.moving_triangles.reshape(-1,3)).mean(1)+model.pivot
    axis=rotate(orientation,moving-fixed)
    shaft=rotate(orientation,axis.new_tensor([1.,0.,0.]).expand(len(axis),-1))
    axis-=shaft*(axis*shaft).sum(-1,keepdim=True)
    norm=axis.norm(dim=-1,keepdim=True)
    return axis/norm.clamp_min(1e-12),norm


class CoupledGraspFeedback:
    def __init__(self,count,device):
        self.initialized=torch.zeros(count,device=device,dtype=torch.bool)
        self.closing=torch.zeros_like(self.initialized)
        self.pause_route=torch.zeros_like(self.initialized)
        self.position=torch.zeros(count,3,device=device,dtype=torch.float64)
        self.orientation=torch.zeros(count,4,device=device,dtype=torch.float64)
        self.angle=torch.zeros(count,device=device,dtype=torch.float64)
        self.offset=torch.zeros_like(self.position)
        self.rejection_names=('moving_contact_model','force_limit','invalid_correction')
        self.rejection_counts=torch.zeros(count,len(self.rejection_names),device=device,dtype=torch.long)
        self.recovery_steps=torch.zeros(count,device=device,dtype=torch.long)
        self.recenter_steps=torch.zeros_like(self.recovery_steps)

    def begin(self,rows):
        self.initialized[rows]=False
        self.closing[rows]=False
        self.pause_route[rows]=False
        self.offset[rows]=0
        self.rejection_counts[rows]=0
        self.recovery_steps[rows]=0
        self.recenter_steps[rows]=0

    def propose(self,rows,state,p,q,a,closure,closed,opened,present,forces,points,model,dt):
        p,q,a=p.double(),q.double(),a.double()
        measured=state['ee_pos'][rows].double();mq=state['ee_orn'][rows].double()
        actual=state['gripper_position'][rows,0].double()
        fresh=~self.initialized[rows]
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        command_p, command_q = ee_command_start(state, rows)
        self.position[rows]=torch.where(fresh[:,None],command_p.double(),self.position[rows])
        self.orientation[rows]=torch.where(fresh[:,None],command_q.double(),self.orientation[rows])
        self.angle[rows]=torch.where(fresh,torch.maximum(torch.minimum(actual,closed.double()),opened.double()),self.angle[rows])
        self.closing[rows] |= closure
        closing=self.closing[rows]
        self.pause_route[rows]=False
        # Identical transverse convention to Pick: fixed pad -> open moving
        # pad, with the insertion component removed.
        axis,axis_norm=_closure_axis(model,mq,opened)
        single=present[:,0]^present[:,1]
        fixed_only=single&present[:,0]&closing
        moving_only=single&present[:,1]&closing
        bilateral=present.all(-1)&closing
        previous=self.angle[rows]
        angle=torch.where(closing,torch.maximum(a,previous),a)
        # Once the route finishes, a missed/thin contact may still require
        # closure. Single-contact closure uses Pick's 0.18rad/s rate.
        end=state['_grasp_route_complete']
        continue_close=closing&~bilateral&(single|end)
        step=angle.new_full(angle.shape,.18*dt)
        step=torch.where((forces.amax(-1)>8),step*(.002/.008),step)
        angle=torch.where(continue_close,torch.minimum(closed.double(),previous+step),angle)
        # Pick's 0.012rad measured lead cap, without ever backing off a
        # previously dispatched closing command if the actuator falls behind.
        angle=torch.where(continue_close,torch.maximum(previous,torch.minimum(angle,actual+.012)),angle)
        angle=torch.where(bilateral,previous,angle)
        # Moving-pad material contact, in the jaw joint frame. The future
        # orientation is included before projecting its displacement.
        tip=rotate(_quat_conjugate(mq),torch.nan_to_num(points[:,1].double())-measured)
        local=rotate(_quat_conjugate(model.moving_pose(actual)),tip-model.pivot)
        eps=actual.new_full(actual.shape,1e-4)
        def material(angles,orientation):
            return rotate(orientation,rotate(model.moving_pose(angles),local)+model.pivot)
        sensitivity=-((material(actual+eps,mq)-material(actual-eps,mq))*axis).sum(-1)/(2*eps)
        rates_valid=torch.isfinite(sensitivity)&(sensitivity>1e-6)&(axis_norm[:,0]>1e-6)
        budget=torch.where(forces[:,1]>8,angle.new_full(angle.shape,.002),angle.new_full(angle.shape,.008))*dt
        step_limit=torch.minimum(step,budget/sensitivity.clamp_min(1e-6))
        angle=torch.where(moving_only,torch.minimum(angle,previous+step_limit),angle)
        angle=torch.where(moving_only&~rates_valid,previous,angle)
        angle=torch.maximum(torch.minimum(angle,closed.double()),opened.double())
        angle=torch.where(closing,torch.maximum(angle,previous),angle)
        # Carry only the prior closure-axis correction. Every orthogonal
        # position component and the orientation still follow the nominal path.
        offset=(self.offset[rows]*axis).sum(-1)
        target=p+offset[:,None]*axis
        # A transient contact correction is not a new permanent grasp goal.
        # If contact disappears, return to the admitted nominal path before
        # spending more aperture or advancing its clock. Limit the correction
        # against the last dispatched EE coordinate, including nominal motion.
        recenter=closing&~present.any(-1)&(offset.abs()>1e-8)
        self.recenter_steps[rows]+=recenter.long()
        prior_coordinate=((self.position[rows]-p)*axis).sum(-1)
        recentered=prior_coordinate+(-prior_coordinate).clamp(-.012*dt,.012*dt)
        target=torch.where(recenter[:,None],p+recentered[:,None]*axis,target)
        angle=torch.where(recenter,previous,angle)
        self.pause_route[rows]=recenter
        # Apply material-point rotation compensation on the closure axis
        # only. Measurements determine contact geometry, but every correction
        # is rate-limited from the previous command, never a measured reset.
        contact_mode=fixed_only|moving_only|bilateral
        base_safe=torch.ones_like(closing)
        if len(torch.where(contact_mode)[0]):
            fixed_mode=fixed_only|bilateral
            fixed_local=rotate(_quat_conjugate(mq),torch.nan_to_num(points[:,0].double())-measured)
            previous_fixed_offset=rotate(self.orientation[rows],fixed_local)
            previous_coordinate=((self.position[rows]-p)*axis).sum(-1)
            nominal_delta=p-(self.position[rows]-self.offset[rows])
            nominal_delta-=axis*(nominal_delta*axis).sum(-1,keepdim=True)
            bilateral_base=self.position[rows]+nominal_delta
            desired_angle,desired_q=angle,q
            def trial(fraction):
                trial_a=previous+fraction*(desired_angle-previous)
                trial_q=_slerp(self.orientation[rows],desired_q,fraction)
                moving_offset=material(trial_a,trial_q)
                fixed_offset=rotate(trial_q,fixed_local)
                offset=torch.where(fixed_mode[:,None],fixed_offset,moving_offset)
                contact=torch.where(fixed_mode[:,None],points[:,0].double(),points[:,1].double())
                coordinate=((torch.nan_to_num(contact)-p-offset)*axis).sum(-1)
                # Both pads already carry contact: preserve the preceding
                # command's preload. Compensate only NEW commanded rotation,
                # rather than repeatedly reanchoring to a measured tracking
                # error while aperture and orientation commands are held.
                bilateral_coordinate=previous_coordinate+(
                    (previous_fixed_offset-fixed_offset)*axis).sum(-1)
                coordinate=torch.where(bilateral,bilateral_coordinate,coordinate)
                movement=coordinate-((self.position[rows]-p)*axis).sum(-1)
                return trial_a,trial_q,coordinate,movement.abs()<=.012*dt+1e-9
            zero=angle*0
            zero_a,zero_q,zero_coordinate,base_safe=trial(zero)
            _,_,_,full_safe=trial(zero+1)
            low,high=zero.clone(),zero+1
            for _ in range(8):
                mid=(low+high)/2
                *_,fits=trial(mid)
                low=torch.where(fits,mid,low);high=torch.where(fits,high,mid)
            fraction=torch.where(full_safe,zero+1,low)
            limited_a,limited_q,coordinate,_=trial(fraction)
            angle=torch.where(moving_only,limited_a,angle)
            q=torch.where(contact_mode[:,None],limited_q,q)
            # A measured actuator lag can require more than one control step
            # of wrist compensation even with no NEW jaw command. Rejecting
            # fraction zero deadlocks every subsequent frame. Hold the already
            # issued aperture and catch up at the same closure-axis speed limit.
            recovering=contact_mode&~base_safe&~full_safe
            self.pause_route[rows] |= recovering
            self.recovery_steps[rows]+=recovering.long()
            recovery_coordinate=previous_coordinate+(zero_coordinate-previous_coordinate).clamp(-.012*dt,.012*dt)
            coordinate=torch.where(recovering,recovery_coordinate,coordinate)
            angle=torch.where(recovering,zero_a,angle)
            q=torch.where(recovering[:,None],zero_q,q)
            target=torch.where(contact_mode[:,None],p+coordinate[:,None]*axis,target)
            held_target=bilateral_base+(
                coordinate-((bilateral_base-p)*axis).sum(-1))[:,None]*axis
            target=torch.where(bilateral[:,None],held_target,target)
        invalid=(moving_only&~rates_valid)|(forces.amax(-1)>50)|~torch.isfinite(target).all(-1)
        invalid |= ~torch.isfinite(q).all(-1)|~torch.isfinite(angle)
        invalid |= contact_mode&(axis_norm[:,0]<=1e-6)
        invalid |= ((target-p)*axis).sum(-1).abs()>.06
        self.rejection_counts[rows,0]+=(moving_only&~rates_valid).long()
        self.rejection_counts[rows,1]+=(forces.amax(-1)>50).long()
        self.rejection_counts[rows,2]+=(invalid&~(moving_only&~rates_valid)&~(forces.amax(-1)>50)).long()
        return target,q,angle,~invalid

    def commit(self,rows,p,q,a,nominal,accepted):
        self.position[rows]=torch.where(accepted[:,None],p,self.position[rows])
        self.orientation[rows]=torch.where(accepted[:,None],q,self.orientation[rows])
        self.angle[rows]=torch.where(accepted,a,self.angle[rows])
        self.offset[rows]=torch.where(accepted[:,None],p-nominal.double(),self.offset[rows])
        self.initialized[rows]=True
