"""Validate unlocked native hinge motion in batches; never run robot grasping."""
import argparse
import json
import math
from pathlib import Path


def main():
    from gr00t.rl.auto_open.cli import _parser
    from legged_gym.utils.isaaclab_app import launch_app
    parser=_parser()
    parser.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse/batch_hinge_probes'))
    parser.add_argument('--batch_size',type=int,default=32)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--exit_after_save',action='store_true',help='Standalone worker: release the process after saving instead of reusing an invalid physics context')
    args=parser.parse_args()
    args.rgb_camera_config=None;args.record_video=False;args.xr_publish_rgb_camera=False
    app=launch_app(args)
    try:
        import numpy as np
        import torch
        from pxr import Gf,UsdGeom,UsdPhysics
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation,ArticulationCfg
        manifest=json.loads((args.root/'summary.json').read_text())
        records=[json.loads(Path(r['result_path']).read_text()) for r in manifest['results'] if r['status']=='generated_unlatched_hinge_probe']
        records=records[args.offset:]
        if args.limit:records=records[:args.limit]
        output=args.root/'physics';output.mkdir(exist_ok=True)
        sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.005,device=args.device))
        results=[]
        for begin in range(0,len(records),args.batch_size):
            batch=records[begin:begin+args.batch_size]
            if begin:
                sim.stop();sim.clear_all_callbacks()
                sim.stage.RemovePrim('/World/Probes')
            UsdGeom.Xform.Define(sim.stage,'/World/Probes')
            for i,record in enumerate(batch):
                path='/World/Probes/Door_%04d'%i
                prim=sim.stage.DefinePrim(path,'Xform')
                prim.GetReferences().AddReference(str(Path(record['generated_usd']).resolve()),record['native_root'])
                root=UsdGeom.Xformable(prim)
                # Isolate doors for the intrinsic physics test. This placement
                # offset does not change source CAD or its articulated frame.
                position=Gf.Vec3d((i%8)*100.,(i//8)*100.,0.)
                root.ClearXformOpOrder();root.AddTranslateOp().Set(position)
                fixed=UsdPhysics.FixedJoint(sim.stage.GetPrimAtPath(path+'/root/world_fixed_joint'))
                fixed.GetLocalPos0Attr().Set(Gf.Vec3f(*position))
                drive=UsdPhysics.DriveAPI.Apply(sim.stage.GetPrimAtPath(path+'/root/hinge_joint'),'angular')
                drive.CreateStiffnessAttr(5000.);drive.CreateDampingAttr(200.)
                drive.CreateMaxForceAttr(10000.);drive.CreateTargetPositionAttr(0.)
            doors=Articulation(ArticulationCfg(prim_path='/World/Probes/Door_.*',spawn=None,actuators={}))
            print('HINGE_BATCH_RESET_BEGIN',begin,len(batch),flush=True)
            sim.reset();indices=torch.arange(len(batch),device=args.device,dtype=torch.int32)
            print('HINGE_BATCH_RESET_COMPLETE',begin,len(batch),flush=True)
            targets=torch.zeros((len(batch),1),device=args.device);trace=[]
            for frame in range(400):
                if frame==100:targets.fill_(math.radians(6.))
                doors.root_physx_view.set_dof_position_targets(targets,indices)
                sim.step(render=False);doors.update(.005)
                trace.append(doors.data.joint_pos[:,0].detach().cpu().numpy().copy())
                if frame%100==0:print('HINGE_BATCH_FRAME',begin,frame,flush=True)
                if not np.isfinite(trace[-1]).all():
                    print('HINGE_BATCH_NONFINITE',begin,frame,flush=True)
                    break
            angles=np.stack(trace)
            numeric_batch_valid=bool(np.isfinite(angles).all())
            for i,record in enumerate(batch):
                rest=float(np.max(np.abs(angles[:100,i])));end=float(np.median(angles[-50:,i]))
                checks=dict(finite=bool(np.isfinite(angles[:,i]).all()),
                    rest_within_half_degree=rest<math.radians(.5),hinge_tracks_six_degree_target=abs(end-math.radians(6.))<math.radians(1.))
                status=('passed' if all(checks.values()) else 'failed_needs_collision_review') if numeric_batch_valid else 'indeterminate_batch_numeric_errors'
                result=dict(asset_id=record['asset_id'],hinge_motion_probe_status=status,
                    batch_integrity_validated=numeric_batch_valid,probe_device=args.device,
                    checks=checks,rest_max_angle_rad=rest,final_median_angle_rad=end,trace_angle_rad=angles[:,i].tolist(),
                    dt_s=.005,target_angle_rad=math.radians(6.),target_start_frame=100,
                    source_assembly_path=str(args.root/record['asset_id'].split(':')[0]/(record['asset_id'].split(':')[1]+'.json')),
                    original_maximum_angle_verified=False,original_opening_direction_verified=False,
                    handle_latch_tested=False,robot_workflow_changed=False,asset_rejected=False)
                destination=output/(record['asset_id'].replace(':','_')+'.json')
                destination.write_text(json.dumps(result,indent=2)+'\n')
                results.append(dict(asset_id=record['asset_id'],status=result['hinge_motion_probe_status'],result_path=str(destination)))
            del doors
            summary=dict(total_candidates=len(records),completed=len(results),passed=sum(r['status']=='passed' for r in results),
                failed_needs_review=sum(r['status']!='passed' for r in results),gate='unlocked_original_leaf_six_degree_motion',
                complete_adaptation_verified=False,robot_workflow_changed=False,results=results)
            (output/('worker_%05d_summary.json'%args.offset if args.exit_after_save else 'summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
            print('HINGE_BATCH',begin,len(batch),'completed',len(results),'passed',summary['passed'],flush=True)
            if args.exit_after_save:
                # All files are closed above. Discard the standalone process
                # rather than reusing PhysX after NaNs or hanging on shutdown.
                import os
                os._exit(0)
        sim.stop()
    finally:app.close(wait_for_replicator=False)


if __name__=='__main__':main()
