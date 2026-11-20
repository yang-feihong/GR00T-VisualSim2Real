"""Closure-axis feedback over an admitted joint EE/aperture trajectory."""
import torch
from gr00t.rl.auto_open.joint_grasp import rotate,_quat_conjugate,world_boxes,HANDLE_CONTACT_TOLERANCE_M
from gr00t.rl.robot_control.planning_geometry import _slerp


class CoupledGraspFeedback:
    def __init__(self,count,device):
        self.initialized=torch.zeros(count,device=device,dtype=torch.bool)
        self.closing=torch.zeros_like(self.initialized)
        self.pause_route=torch.zeros_like(self.initialized)
        self.position=torch.zeros(count,3,device=device,dtype=torch.float64)
        self.orientation=torch.zeros(count,4,device=device,dtype=torch.float64)
        self.angle=torch.zeros(count,device=device,dtype=torch.float64)
        self.offset=torch.zeros_like(self.position)
        self.elapsed=torch.zeros_like(self.angle)
        self.initial_pairs=None
        self.separated=None
        self.rejection_names=('moving_contact_model','force_limit','invalid_correction',
                              'scene_collision','target_contact_geometry','inverse')
        self.rejection_counts=torch.zeros(count,len(self.rejection_names),device=device,dtype=torch.long)
        self.recovery_steps=torch.zeros(count,device=device,dtype=torch.long)
        self.recenter_steps=torch.zeros_like(self.recovery_steps)
        self.last_segment_gaps=torch.full((count,2),torch.nan,device=device,dtype=torch.float64)

    def begin(self,rows):
        self.initialized[rows]=False
        self.closing[rows]=False
        self.pause_route[rows]=False
        self.offset[rows]=0
        self.elapsed[rows]=0
        self.rejection_counts[rows]=0
        self.recovery_steps[rows]=0
        self.recenter_steps[rows]=0

    def propose(self,rows,state,p,q,a,closure,closed,opened,present,forces,points,model,dt):
        p,q,a=p.double(),q.double(),a.double()
        measured=state['ee_pos'][rows].double();mq=state['ee_orn'][rows].double()
        actual=state['gripper_position'][rows,0].double()
        fresh=~self.initialized[rows]
        self.position[rows]=torch.where(fresh[:,None],measured,self.position[rows])
        self.orientation[rows]=torch.where(fresh[:,None],mq,self.orientation[rows])
        self.angle[rows]=torch.where(fresh,torch.maximum(torch.minimum(actual,closed.double()),opened.double()),self.angle[rows])
        self.closing[rows] |= closure
        closing=self.closing[rows]
        self.pause_route[rows]=False
        # Identical transverse convention to Pick: fixed pad -> open moving
        # pad, with the insertion component removed.
        fixed=model.fixed_triangles.reshape(-1,3).mean(0)
        moving=rotate(model.moving_pose(opened.double())[:,None],model.moving_triangles.reshape(-1,3)).mean(1)+model.pivot
        axis=rotate(mq,moving-fixed)
        shaft=rotate(mq,p.new_tensor([1.,0.,0.]).expand(len(rows),-1))
        axis-=shaft*(axis*shaft).sum(-1,keepdim=True)
        axis_norm=axis.norm(dim=-1,keepdim=True)
        axis=axis/axis_norm.clamp_min(1e-12)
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
        # only. With unchanged orientation the fixed-side target is exactly
        # the measured EE coordinate, as in Pick.
        contact_mode=fixed_only|moving_only|bilateral
        base_safe=torch.ones_like(closing)
        if len(torch.where(contact_mode)[0]):
            fixed_mode=fixed_only|bilateral
            fixed_local=rotate(_quat_conjugate(mq),torch.nan_to_num(points[:,0].double())-measured)
            desired_angle,desired_q=angle,q
            def trial(fraction):
                trial_a=previous+fraction*(desired_angle-previous)
                trial_q=_slerp(self.orientation[rows],desired_q,fraction)
                moving_offset=material(trial_a,trial_q)
                fixed_offset=rotate(trial_q,fixed_local)
                offset=torch.where(fixed_mode[:,None],fixed_offset,moving_offset)
                contact=torch.where(fixed_mode[:,None],points[:,0].double(),points[:,1].double())
                coordinate=((torch.nan_to_num(contact)-p-offset)*axis).sum(-1)
                movement=coordinate-((measured-p)*axis).sum(-1)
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
            # issued aperture and catch up at the same closure-axis speed limit;
            # safe_segment still certifies the actual measured-to-command path.
            recovering=contact_mode&~base_safe&~full_safe
            self.pause_route[rows] |= recovering
            self.recovery_steps[rows]+=recovering.long()
            measured_coordinate=((measured-p)*axis).sum(-1)
            recovery_coordinate=measured_coordinate+(zero_coordinate-measured_coordinate).clamp(-.012*dt,.012*dt)
            coordinate=torch.where(recovering,recovery_coordinate,coordinate)
            angle=torch.where(recovering,zero_a,angle)
            q=torch.where(recovering[:,None],zero_q,q)
            target=torch.where(contact_mode[:,None],p+coordinate[:,None]*axis,target)
        invalid=(moving_only&~rates_valid)|(forces.amax(-1)>50)|~torch.isfinite(target).all(-1)
        invalid |= ~torch.isfinite(q).all(-1)|~torch.isfinite(angle)
        invalid |= contact_mode&(axis_norm[:,0]<=1e-6)
        invalid |= ((target-p)*axis).sum(-1).abs()>.06
        self.rejection_counts[rows,0]+=(moving_only&~rates_valid).long()
        self.rejection_counts[rows,1]+=(forces.amax(-1)>50).long()
        self.rejection_counts[rows,2]+=(invalid&~(moving_only&~rates_valid)&~(forces.amax(-1)>50)).long()
        changed=(target-p).norm(dim=-1)>1e-8
        changed |= (angle-a).abs()>1e-8
        changed |= fixed_only|moving_only|bilateral
        return target,q,angle,changed,~invalid

    def commit(self,rows,p,q,a,nominal,accepted,dt):
        self.position[rows]=torch.where(accepted[:,None],p,self.position[rows])
        self.orientation[rows]=torch.where(accepted[:,None],q,self.orientation[rows])
        self.angle[rows]=torch.where(accepted,a,self.angle[rows])
        self.offset[rows]=torch.where(accepted[:,None],p-nominal.double(),self.offset[rows])
        self.initialized[rows]=True
        self.elapsed[rows]+=dt

    def certify(self,fsm,state,rows,p,q,a,dt):
        """Shorten rejected feedback steps without changing any certificate.

        Anchoring at the last dispatched command preserves monotone closure.
        Each retry still certifies the entire measured-to-command segment,
        including its scene history, handle geometry and inverse solution.
        """
        accepted=self.safe_segment(fsm,state,rows,p,q,a,dt)
        desired_p,desired_q,desired_a=p.clone(),q.clone(),a.clone()
        previous_p=self.position[rows]
        previous_q=self.orientation[rows]
        previous_a=self.angle[rows]
        for fraction in (.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625):
            retry=torch.where(~accepted)[0]
            if not len(retry):break
            trial_p=torch.lerp(previous_p[retry],desired_p[retry],fraction).float().double()
            trial_q=_slerp(previous_q[retry],desired_q[retry],desired_a.new_full((len(retry),),fraction)).float().double()
            trial_a=torch.lerp(previous_a[retry],desired_a[retry],fraction).float().double()
            valid=self.safe_segment(fsm,state,rows[retry],trial_p,trial_q,trial_a,dt)
            passed=retry[valid]
            p[passed]=trial_p[valid];q[passed]=trial_q[valid];a[passed]=trial_a[valid]
            accepted[passed]=True
            # A shortened correction is not completion of this route sample.
            self.pause_route[rows[passed]]=True
        return accepted

    def _query(self,scene,rows,corners,margin):
        if hasattr(scene,'clear_pairs'):
            result=scene.clear_pairs(rows,corners,margin)
            if isinstance(result,tuple):pairs,strict=result
            else:pairs,strict=result,result.new_ones(len(rows),1)
            return pairs.reshape(len(rows),-1),strict.reshape(len(rows),-1).all(-1)
        strict=scene.clear(rows,corners,margin).reshape(len(rows),-1).all(-1)
        return strict.new_ones(len(rows),0),strict

    def observe(self,fsm,state,rows):
        """Measured contact identity and elapsed time survive all corrections."""
        scene=fsm.joint_grasp_scene;scene.update(state)
        boxes=world_boxes(fsm.joint_grasp_model,state['ee_pos'][rows].double(),
            state['ee_orn'][rows].double(),state['gripper_position'][rows,0].double())
        pairs,_=self._query(scene,rows,boxes,boxes.new_full((3,),.003))
        if self.initial_pairs is None:
            self.initial_pairs=pairs.new_ones(len(self.initialized),pairs.shape[-1])
            self.separated=pairs.new_zeros(self.initial_pairs.shape)
        fresh=~self.initialized[rows]
        self.initial_pairs[rows]=torch.where(fresh[:,None],pairs,self.initial_pairs[rows])
        self.separated[rows]=torch.where(fresh[:,None],pairs,self.separated[rows]|pairs)

    def safe_segment(self,fsm,state,rows,p,q,a,dt):
        """Dense short-segment CAD/IK certification; no fresh contact grace."""
        from gr00t.rl.robot_control.pose_planning import solve_pose_targets,PLANNING_POSITION_TOLERANCE_M
        from gr00t.rl.robot_control.path_acceptance import packed_prefix_allowance
        current=state['ee_pos'][rows].double();orientation=state['ee_orn'][rows].double()
        actual=state['gripper_position'][rows,0].double()
        steps=torch.maximum(((p-current).norm(dim=-1)/.0015).ceil(),
            (2*(q*orientation).sum(-1).abs().clamp_max(1).acos()/.025).ceil())
        steps=torch.maximum(steps,((a-actual).abs()/.01).ceil()).long().clamp_min(1)
        valid=steps<128
        owner,tick=torch.where(torch.arange(129,device=rows.device)[None]<=steps.clamp_max(128)[:,None])
        f=tick.to(p)/steps[owner]
        pp=torch.lerp(current[owner],p[owner],f[:,None]);qq=_slerp(orientation[owner],q[owner],f)
        aa=torch.lerp(actual[owner],a[owner],f)
        model=fsm.joint_grasp_model;scene=fsm.joint_grasp_scene
        corners=world_boxes(model,pp,qq,aa)
        pairs,strict=self._query(scene,rows[owner],corners,pp.new_full((3,),.003))
        # Path samples occur within this control step; inherited pairs use the
        # original stage clock, and separation permanently removes exemption.
        cube=pairs.new_zeros(len(rows),129,pairs.shape[-1])
        cube[owner,tick]=pairs
        seen=cube.cummax(1).values|self.separated[rows,None]
        inherited=(~self.initial_pairs[rows[owner]]&~seen[owner,tick]
            &((self.elapsed[rows[owner]]+f*dt)<1.-1e-9)[:,None])
        okay_scene=strict&(pairs|inherited).all(-1)
        scene_bad=torch.zeros(len(rows),device=rows.device,dtype=torch.long)
        scene_bad.scatter_reduce_(0,owner,(~okay_scene).long(),reduce='amax')
        valid &= scene_bad==0
        lever=fsm.joint_grasp_lever;lever.update(state)
        fg,mg,fn,mn=lever.gaps(rows[owner],model,pp,qq,aa,maximum_distance=.003)
        okay=(fg>=-HANDLE_CONTACT_TOLERANCE_M)&(mg>=-HANDLE_CONTACT_TOLERANCE_M)&((fg>.001)|(fn[:,0].abs()<.65))&((mg>.001)|(mn[:,0].abs()<.65))
        target_bad=torch.zeros(len(rows),device=rows.device,dtype=torch.long)
        target_bad.scatter_reduce_(0,owner,(~okay).long(),reduce='amax')
        minimum=p.new_full((len(rows),2),torch.inf)
        minimum.scatter_reduce_(0,owner[:,None].expand(-1,2),torch.stack((fg,mg),-1),reduce='amin')
        self.last_segment_gaps[rows]=minimum
        root=state['root_states'][rows[owner]]
        inverse=solve_pose_targets(pp,qq,base_position_world=root[:,:3],
            base_orientation_world_xyzw=root[:,[4,5,6,3]],
            initial_arm_joint_positions=state['dof_pos'][rows[owner]][:,fsm.grasp_feedback_joint_ids],
            joint_limits=fsm.grasp_feedback_joint_limits)
        positions=current[:,None].expand(-1,129,-1).clone();quats=orientation[:,None].expand(-1,129,-1).clone()
        positions[owner,tick]=pp;quats[owner,tick]=qq
        pe=inverse.position_error.norm(dim=-1);qe=inverse.orientation_error.norm(dim=-1)
        pe-=packed_prefix_allowance(pe,PLANNING_POSITION_TOLERANCE_M,positions,quats,owner,tick)
        qe-=packed_prefix_allowance(qe,1e-4,positions,quats,owner,tick)
        inverse_okay=torch.isfinite(pe)&torch.isfinite(qe)&(pe<=PLANNING_POSITION_TOLERANCE_M+1e-9)&(qe<=1e-4+1e-9)
        inverse_bad=torch.zeros_like(target_bad)
        inverse_bad.scatter_reduce_(0,owner,(~inverse_okay).long(),reduce='amax')
        okay &= inverse_okay
        self.rejection_counts[rows,3]+=(scene_bad>0).long()
        self.rejection_counts[rows,4]+=target_bad
        self.rejection_counts[rows,5]+=inverse_bad
        failed=torch.zeros(len(rows),device=rows.device,dtype=torch.long)
        failed.scatter_reduce_(0,owner,(~okay).long(),reduce='amax')
        valid &= failed==0
        self.separated[rows]=torch.where(valid[:,None],seen[:,-1],self.separated[rows])
        return valid
