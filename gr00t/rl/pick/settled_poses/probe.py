"""GPU-batched native-object settling on a clean plane; no robot or grasp filter."""
import argparse
import json
import math
from pathlib import Path


def settling_origins(count):
    """World XY release locations, also authored before PhysX initialization."""
    if count <= 0:
        raise ValueError('A settling batch must contain at least one body')
    width = math.ceil(math.sqrt(count))
    return [((i % width - width // 2) * 2., (i // width - width // 2) * 2.)
            for i in range(count)]


def main():
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=12.)
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args();args.headless=True
    launcher=AppLauncher(args)
    try:
        import numpy as np
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObject,RigidObjectCfg
        from isaaclab.utils.math import matrix_from_quat
        from pxr import UsdGeom
        from gr00t.rl.pick.pocket import PICK_OBJECT_CONTACT_OFFSET_M
        job=json.loads(args.job.read_text());cases=job['cases'];n=len(cases);dt=.005
        release_origins=settling_origins(n)
        sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt,device=args.device,create_stage_in_memory=True,physx=sim_utils.PhysxCfg(gpu_max_rigid_contact_count=2**24,gpu_max_rigid_patch_count=2**22,gpu_found_lost_pairs_capacity=2**23,gpu_total_aggregate_pairs_capacity=2**23)))
        with sim_utils.use_stage(sim.get_initial_stage()):
            stage=sim.get_initial_stage()
            for i in range(n):
                # Disperse before sim.reset(): compound bodies must never be
                # temporarily instantiated on top of one another at the origin.
                env=UsdGeom.Xform.Define(stage,f'/World/envs/env_{i}')
                env.AddTranslateOp().Set((*release_origins[i],0.))
            floor=sim_utils.CuboidCfg(size=(400.,400.,.1),collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=PICK_OBJECT_CONTACT_OFFSET_M,rest_offset=0.),physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.8,dynamic_friction=.6,restitution=0.))
            floor.func('/World/Ground',floor,translation=(0.,0.,-.05))
            objects=RigidObject(RigidObjectCfg(prim_path='/World/envs/env_.*/Object',spawn=sim_utils.MultiUsdFileCfg(usd_path=[job['assets'][c['asset']]['usd_path'] for c in cases],random_choice=False,rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16,solver_velocity_iteration_count=2,max_depenetration_velocity=1.),collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=PICK_OBJECT_CONTACT_OFFSET_M,rest_offset=0.)),init_state=RigidObjectCfg.InitialStateCfg(pos=(0,0,1))))
            sim_utils.attach_stage_to_usd_context();sim.reset()
        states=torch.zeros(n,13,device=args.device)
        states[:,:2]=states.new_tensor(release_origins)
        origins=states[:,:2].clone();states[:,2]=states.new_tensor([c['height'] for c in cases]);states[:,3:7]=states.new_tensor([c['quaternion_wxyz'] for c in cases])
        objects.write_root_state_to_sim(states);objects.reset()
        positions=[];normals=[];speeds=[]
        frames=round(args.seconds/dt);tail=round(1./dt)
        for step in range(frames):
            sim.step(render=False);objects.update(dt)
            if step>=frames-tail:
                state=objects.data.root_state_w
                positions.append(state[:,:3].clone());normals.append(matrix_from_quat(state[:,3:7])[:,2,:].clone());speeds.append(torch.linalg.vector_norm(state[:,7:10],dim=-1))
            if step%400==0:print('SETTLE_FRAME',step,'/',frames,'bodies',n,flush=True)
        position=torch.stack(positions);normal=torch.stack(normals);speed=torch.stack(speeds);state=objects.data.root_state_w.clone();rotations=matrix_from_quat(state[:,3:7])
        span=(position.amax(0)-position.amin(0)).amax(-1);angle=torch.acos((normal*normal[-1]).sum(-1).clamp(-1,1)).amax(0)
        stable=(span<=.002)&(angle<=math.radians(2))&(speed.amax(0)<=.01)&torch.isfinite(state).all(-1)&(torch.linalg.vector_norm(state[:,:2]-origins,dim=-1)<.8)
        host={'state':state.cpu().tolist(),'rotations':rotations.cpu().tolist(),'position_span_m':span.cpu().tolist(),'gravity_span_deg':angle.rad2deg().cpu().tolist(),'stable':stable.cpu().tolist()}
        rows=[]
        for i,case in enumerate(cases):
            points=np.load(Path(job['assets'][case['asset']]['usd_path']).with_name('collision_support.npy'))
            bottom=float(np.min(points@np.asarray(host['rotations'][i])[2])+host['state'][i][2])
            rows.append({**case,**{k:host[k][i] for k in host},'bottom_z_m':bottom,'stable':bool(host['stable'][i] and -.005<=bottom<=.01)})
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps({'protocol':'physical_resting_classes_v1','seconds':args.seconds,'dt':dt,'gpu_patch_capacity':2**22,'gpu_found_lost_pairs_capacity':2**23,'gpu_total_aggregate_pairs_capacity':2**23,'spawned_at_disjoint_origins':True,'rows':rows,'assets':job['assets']},indent=2)+'\n')
        print('SETTLED',len(rows),'stable',sum(r['stable'] for r in rows),flush=True)
        # Standalone batch: output is closed; avoid Kit shutdown hanging on physics teardown.
        import os,sys
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    finally:launcher.app.close()

if __name__=='__main__':main()
