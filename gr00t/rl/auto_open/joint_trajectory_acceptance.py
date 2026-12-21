"""Original detailed geometry/continuous arm sweep on candidate joint trajectories."""
from gr00t.rl.startup_timing import startup_phase
import time,torch
from gr00t.rl.robot_control.coupled_arm_sweep_parallel import ParallelDepartureSweep as CoupledArmSweep
from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture, INITIAL_CONTACT_GRACE_S
from gr00t.rl.robot_control.robot_collision_model import arm_mask
from gr00t.rl.robot_control.scene_collision import SelectedScene, DistanceScene
from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz


@startup_phase('planning.certify_original_geometry')
def certify(f,poses,commands,length,owners,*,realized_commands=False,preset_start=None):
    if f.phase=='traversal' and not realized_commands:
        from .traversal_reference import certify as certify_reference
        return certify_reference(f,poses,commands,length,owners,certify)
    begin=time.perf_counter();env=f.env;device=poses.device;n=len(poses);rows=torch.arange(n,device=device);model=f.model;ids=env.arm_joint_ids
    roots=f.state['root_states'][owners];allq=f.state['dof_pos'][owners].clone();arm=arm_mask(model,env)
    raw_commands=commands
    reference_valid=torch.ones(n,device=device,dtype=torch.bool)
    if f.phase=='approach':
        from gr00t.rl.auto_open.approach_reference import realize_reference
        commands,reference_valid=realize_reference(f,owners,poses,commands,length)
    limits=env.dof_pos_limits[ids];speed=torch.minimum(env.teleop_arm_joint_speed_limits,commands.new_full((len(ids),),min(1.,env.arm_joint_target_speed_limit))) if f.phase=='traversal' else commands.new_ones(len(ids))
    valid=torch.isfinite(poses).all((-1,-2))&torch.isfinite(commands).all((-1,-2))
    valid &= reference_valid

    first=poses[:,0].double()-f.start[owners]
    first[:,2]=torch.atan2(first[:,2].sin(),first[:,2].cos())
    valid&=(first.abs().amax(-1)<=5e-5)
    last=poses[rows,length-1].double()
    if f.phase=='traversal':
        assert f.phase=='traversal' and hasattr(f,'task')
        from gr00t.rl.robot_control.coupled_arm_sweep import CoupledArmSweep as GeometrySweep
        from gr00t.rl.auto_open.traversal_planning import crossing_clearance
        probe=GeometrySweep.__new__(GeometrySweep);probe.model=model;probe.roots=roots.double();probe.joints=allq.double();probe.ids=ids;probe.mask=torch.ones_like(model.nonfoot,dtype=torch.bool);probe.yaw=_yaw_from_wxyz(probe.roots[:,3:7])
        terminal_corners=probe.world(rows,commands[rows,length-1].double(),last)
        from gr00t.rl.robot_control.locomotion_geometry import clip_boxes
        terminal_corners,empty,_=clip_boxes(terminal_corners,f.ground_z[owners])
        valid&=crossing_clearance(terminal_corners,f.task['plane'][owners],f.task['forward'][owners],active=~empty)>=.10
    elif f.phase=='approach':
        difference=last[:,None]-f.goals[owners].float().double()
        difference[...,2]=torch.atan2(difference[...,2].sin(),difference[...,2].cos())
        valid&=((difference.abs().amax(-1)<=5e-5)&f.goal_mask[owners]).any(-1)
    else:raise ValueError('Unknown terminal contract')
    initial_arm=f.q0[owners]
    start_ok=((commands[:,0]-initial_arm).abs()<=speed[None]*env.dt+1e-5).all(-1)
    if preset_start is not None:start_ok |= preset_start==0
    valid &= start_ok
    if f.phase=='traversal':
        from gr00t.rl.auto_open.traversal_planning import passage_side_allowed
        valid&=passage_side_allowed(poses,owners,f.task).all(-1)
    base_delta=poses[:,1:]-poses[:,:-1]
    base_delta[...,2]=torch.atan2(base_delta[...,2].sin(),base_delta[...,2].cos())
    # Published world XY is FP32. At translated batch origins, one ULP can
    # exceed 10um; compare motion limits with the actual rounding bound.
    inf=torch.full_like(poses,float('inf'));ulp=(torch.nextafter(poses,inf)-poses).abs().amax(1)
    xy_rounding=2*ulp[:,:2].norm(dim=-1)+1e-6;yaw_rounding=2*ulp[:,2]+1e-6
    valid&=(base_delta[...,:2].norm(dim=-1)<=.25*env.dt+xy_rounding[:,None]).all(-1)&(base_delta[...,2].abs()<=.4*env.dt+yaw_rounding[:,None]).all(-1)
    step_ok=((commands[:,1:]-commands[:,:-1]).abs()<=speed[None,None]*env.dt+1e-5).all(-1)
    if preset_start is not None:
        step_ok |= torch.arange(step_ok.shape[1],device=device)[None]+1==preset_start[:,None]
    valid &= step_ok.all(-1)
    valid&=(commands>=limits[None,None,:,0]).all((-1,-2))&(commands<=limits[None,None,:,1]).all((-1,-2))
    if f.phase=='traversal':valid&=(commands[rows,length-1]-f.target[owners]).abs().amax(-1)<=1e-6
    precheck=valid.clone()
    published_poses,published_commands=poses,raw_commands if f.phase=='approach' else commands
    poses=poses.double();commands=commands.double();roots=roots.double();allq=allq.double()
    # Reject an arm endpoint that the original final sweep must reject,
    # before paying for a full body sweep. This is the SAME exact endpoint,
    # CAD geometry and margin; it never admits a trajectory.
    arm_endpoint_valid=torch.ones(n,device=device,dtype=torch.bool)
    if f.phase=='approach' and valid.any():
        eligible=torch.where(valid)[0]
        endpoint_probe=CoupledArmSweep.__new__(CoupledArmSweep)
        endpoint_probe.model=model;endpoint_probe.roots=roots;endpoint_probe.joints=allq
        endpoint_probe.ids=ids;endpoint_probe.mask=arm;endpoint_probe.yaw=_yaw_from_wxyz(roots[:,3:7])
        endpoint=endpoint_probe.world(eligible,commands[eligible,length[eligible]-1],poses[eligible,length[eligible]-1])
        arm_endpoint_valid[eligible]=SelectedScene(f.fullscene,owners).clear(
            eligible,endpoint,poses.new_full((3,),.006)).all(-1)
        valid &= arm_endpoint_valid
    waypoint_screen_valid=torch.ones(n,device=device,dtype=torch.bool)
    if f.phase=='approach' and valid.any():
        # Cheap exact-pose rejection before long interval sweeps. These are
        # necessary conditions of the ORIGINAL continuous certificate, never
        # substitutes for it. Skip the timed contact-departure window entirely.
        fractions=torch.linspace(0.,1.,9,device=device,dtype=poses.dtype)[1:-1]
        ticks=((length[:,None]-1)*fractions[None]).long()
        for which in ('body','arm'):
            rr,slot=torch.where(valid[:,None] & (ticks*env.dt>=INITIAL_CONTACT_GRACE_S-1e-9))
            if not len(rr):break
            tt=ticks[rr,slot]
            if which=='body':
                from gr00t.rl.robot_control.pose_collision import rotate_z
                cloud=rotate_z(f.checker.corners[owners[rr]].to(poses),poses[rr,tt,2,None,None])
                cloud+=torch.cat((poses[rr,tt,:2],roots[rr,2:3]),-1)[:,None,None]
                clear=SelectedScene(DistanceScene(f.fullscene),owners).clear(
                    rr,cloud,poses.new_tensor([.05,.05,.025])).all(-1)
            else:
                cloud=endpoint_probe.world(rr,commands[rr,tt],poses[rr,tt])
                clear=SelectedScene(f.fullscene,owners).clear(rr,cloud,poses.new_full((3,),.006)).all(-1)
            failures=torch.zeros(n,device=device,dtype=torch.long)
            failures.scatter_add_(0,rr,(~clear).long())
            okay=failures==0
            waypoint_screen_valid &= okay
            valid &= okay
    stages=[]
    for which in ('body','arm'):
        if not bool(valid.any()):break
        mask=~arm if which=='body' else arm
        if which=='body':
            scene=DistanceScene(f.fullscene)
            margin=poses.new_tensor([.05,.05,.025])
        else:
            scene=f.fullscene if f.phase=='approach' else DistanceScene(f.fullscene)
            margin=poses.new_full((3,),.006) if f.phase=='approach' else poses.new_tensor([.05,.05,.025])
        repeated=SelectedScene(scene,owners)
        # Initialize history from actual initial commanded/measured joint state.
        probe=CoupledArmSweep.__new__(CoupledArmSweep);probe.model=model;probe.roots=roots;probe.joints=allq;probe.ids=ids;probe.mask=mask
        probe.yaw=_yaw_from_wxyz(roots[:,3:7])
        def body_world(selected,joints,base_poses):
            from gr00t.rl.robot_control.pose_collision import rotate_z
            local=f.checker.corners[owners[selected]].to(base_poses)
            cloud=rotate_z(local,base_poses[:,None,None,2])
            cloud+=torch.cat((base_poses[:,:2],roots[selected,2:3]),-1)[:,None,None]
            return cloud
        if which=='body':probe.world=body_world
        initial=probe.world(rows,commands[:,0],poses[:,0])
        actual = probe.world(rows,f.state['dof_pos'][owners][:,ids].double(),poses[:,0])
        departure=SceneContactDeparture(repeated,rows,initial,margin,int(length.max()),
            initial_corners=(actual,),part_bodies=model.body_indices[mask],
            initial_region_motion_m=(.25*INITIAL_CONTACT_GRACE_S if f.phase=='approach' and which=='body' else 0.))
        # Anonymous geometric predicates cannot inherit contact exemptions.
        departure.boolean_when_no_contacts=True
        valid&=departure.initial_strict
        sweep=CoupledArmSweep(model,roots,allq,ids,mask,departure,margin,env.dt)
        if which=='body':sweep.radii=torch.zeros_like(sweep.radii);sweep.world=body_world
        T=int(length.max());first_failed=torch.full((n,),-1,device=device,dtype=torch.long)
        # Reject only actual violating poses, before dense interval sweeps.
        # Initial contacts retain the exact same timed departure exemption.
        endpoint=sweep.world(rows,commands[rows,length-1],poses[rows,length-1])
        endpoint_valid=repeated.clear(rows,endpoint,margin).all(-1)
        first_failed[valid & ~endpoint_valid]=length[valid & ~endpoint_valid]-1
        valid &= endpoint_valid
        selected=torch.where(valid)[0]
        if len(selected):
            fractions=poses.new_tensor([.25,.5,.75])
            ticks=((length[selected,None]-1)*fractions[None]).long()
            rr=selected[:,None].expand_as(ticks).flatten();tt=ticks.flatten()
            exact=sweep.world(rr,commands[rr,tt],poses[rr,tt])
            screened=departure.screen(rr,exact,margin,tt.to(poses)*env.dt).reshape(len(selected),-1)
            bad_ticks=ticks.masked_fill(screened,int(length.max())).amin(1)
            first_failed[selected[~screened.all(-1)]]=bad_ticks[~screened.all(-1)]
            valid[selected] &= screened.all(-1)
        # Preserve chronological 16-tick blocks throughout initial-contact
        # departure. Once the grace window has expired, intervals are strict
        # and independent; pack more of the SAME intervals per GPU call.
        departure_end=16*int((INITIAL_CONTACT_GRACE_S/env.dt+15)//16)
        blocks=[(b,min(b+16,T))for b in range(0,min(departure_end,T),16)]
        strict_block=128 if f.phase=='approach' else 16
        blocks.extend((b,min(b+strict_block,T))for b in range(departure_end,T,strict_block))
        for block,end in blocks:
            rr,tt=torch.where((torch.arange(block,end,device=device)[None]<length[:,None])&valid[:,None])
            if not len(rr):break
            tt+=block;after=(tt+1).minimum(length[rr]-1);p0=poses[rr,tt];p1=poses[rr,after]
            c0=sweep.world(rr,commands[rr,tt],p0);c1=sweep.world(rr,commands[rr,after],p1)
            if which=='arm' and preset_start is not None:
                # Reset is a discrete existing action. Do not invent or sweep
                # a joint interpolation across its mode switch.
                reset_edge=after==preset_start[rr]
                c1=torch.where(reset_edge[:,None,None,None],c0,c1)
                end_joints=torch.where(reset_edge[:,None],commands[rr,tt],commands[rr,after])
            else:end_joints=commands[rr,after]
            okay=sweep.check(rr,commands[rr,tt],end_joints,p0,p1,c0,c1,tt.to(poses)*env.dt,samples=tt,block_start=block)
            bad=first_failed.new_full((n,),T)
            bad.scatter_reduce_(0,rr[~okay],tt[~okay],reduce='amin')
            first_failed[bad<T]=bad[bad<T]
            valid[rr[~okay]]=False
        history_valid=departure.sample_acceptance(length,env.dt).all(-1);valid&=history_valid
        valid&=endpoint_valid
        stages.append(dict(stage=which,valid=valid.clone(),first_failed_sample=first_failed,
                           initial_contact_count=(~departure.initial_pairs).sum(-1)))
    return valid,dict(total_s=time.perf_counter()-begin,precheck=precheck,arm_endpoint_valid=arm_endpoint_valid,waypoint_screen_valid=waypoint_screen_valid,
                      ee_reference_valid=reference_valid,stages=stages),dict(
        poses=published_poses,commands=published_commands,length=length,raw_commands=raw_commands)
