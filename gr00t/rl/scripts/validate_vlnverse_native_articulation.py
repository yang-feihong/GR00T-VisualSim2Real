"""Physics probe of complete source CAD, independent of robot task success."""
import json
import math
from pathlib import Path


def main():
    from gr00t.rl.apps.manipulation_cli import _parser
    from legged_gym.utils.isaaclab_app import launch_app
    parser=_parser()
    parser.add_argument('--native_binding',default='datasets/auto_open/vlnverse/native_articulation/prototype_binding.json')
    parser.add_argument('--native_probe_mode',choices=('hinge_handle','latch'),default='hinge_handle')
    args=parser.parse_args()
    app=launch_app(args)
    try:
        import numpy as np
        import torch
        from pxr import Usd,UsdGeom,UsdPhysics
        from scipy.spatial.transform import Rotation
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation,ArticulationCfg
        from gr00t.rl.vlnverse_doors.native_articulation import build_native_articulation
        from gr00t.rl.scene.door_physics import NativeLatch
        from gr00t.rl.vlnverse_doors.physics import HingeLatchLimits
        binding=json.loads(Path(args.native_binding).read_text())
        scene=binding['asset_id'].split(':')[0]
        manifest=Path('datasets/auto_open/vlnverse/source_geometry_v1')/scene/'manifest.json'
        record=next(r for r in json.loads(manifest.read_text())['assets'] if r['asset_id']==binding['asset_id'])
        sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.005,device=args.device))
        result=build_native_articulation(sim.stage,record,binding)
        if args.native_probe_mode=='hinge_handle':
            drive=UsdPhysics.DriveAPI.Apply(sim.stage.GetPrimAtPath(result['hinge_joint']),'angular')
            drive.CreateStiffnessAttr(5000.);drive.CreateDampingAttr(200.)
            drive.CreateMaxForceAttr(10000.);drive.CreateTargetPositionAttr(0.)
        door=Articulation(ArticulationCfg(prim_path=result['native_root'],spawn=None,actuators={}))
        sim.reset()
        dt=sim.get_physics_dt()
        trace=[]
        names=door.joint_names
        hinge_index=names.index('hinge_joint');handle_index=names.index('handle_joint')
        handle_body=door.body_names.index('door_handle')
        source=Usd.Stage.Open(record['geometry_usd']);cache=UsdGeom.XformCache()
        row=next(r for r in record['meshes'] if '/mesh_0031/' in r['source_prim'])
        prim=source.GetPrimAtPath(row['destination_prim'])
        xf=np.asarray(cache.GetLocalToWorldTransform(prim))
        cloud=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())@xf[:3,:3]+xf[3,:3]
        pivot=np.asarray(binding['handle_pivot_world_m'])
        radial=np.asarray(record['hinge_markers'][0]['world_position_m'])[:2]-pivot[:2]
        tip=cloud[np.argmax((cloud[:,:2]-pivot[:2])@radial)]
        local_tip=tip-pivot
        targets=torch.zeros((1,len(names)),device=args.device)
        targets[0,handle_index]=math.radians(-15.)
        indices=torch.tensor([0],device=args.device,dtype=torch.int32)
        latch=NativeLatch()
        latch_limits=HingeLatchLimits(door,hinge_index) if args.native_probe_mode=='latch' else None
        effort=torch.zeros_like(targets)
        for frame in range(650):
            if args.native_probe_mode=='hinge_handle':
                if frame==150:targets[0,hinge_index]=math.radians(6.)
                if frame==400:targets[0,handle_index]=math.radians(20.)
            else:
                if frame==200:targets[0,handle_index]=math.radians(35.)
                state=latch.step(door.data.joint_pos[:,hinge_index],door.data.joint_vel[:,hinge_index],door.data.joint_pos[:,handle_index])
                latch_limits.apply(state['locked'])
                # The same opening torque is applied before and after pressing.
                # Only the handle-driven bolt relationship releases the door.
                effort[:,hinge_index]=2.+state['hinge_effort_nm']
                door.root_physx_view.set_dof_actuation_forces(effort,indices)
            # Direct GPU simulation requires PhysX tensor targets. Editing a
            # USD drive after reset is a CPU API call and is invalid here.
            door.root_physx_view.set_dof_position_targets(targets,indices)
            sim.step(render=False);door.update(dt)
            angles=door.data.joint_pos[0].detach().cpu().numpy()
            pos=door.data.body_pos_w[0,handle_body].detach().cpu().numpy()
            quat=door.data.body_quat_w[0,handle_body].detach().cpu().numpy()
            point=Rotation.from_quat(quat[[1,2,3,0]]).apply(local_tip)+pos
            trace.append(dict(frame=frame,hinge_rad=float(angles[hinge_index]),handle_rad=float(angles[handle_index]),
                              handle_tip_world_m=point.tolist()))
            if args.native_probe_mode=='latch':
                trace[-1].update(latch_locked=bool(state['locked'][0]),bolt_retraction_m=float(state['bolt_retraction_m'][0]))
            if frame in (149,399,649):print('NATIVE_PHASE',json.dumps(trace[-1]),flush=True)
        # The three phases test rest, actual positive hinge rotation, then press
        # of the existing source lever. No joint-state teleport is used.
        rest=trace[149];opened=trace[399];pressed=trace[-1]
        checks=dict(rest_hinge_within_half_degree=abs(rest['hinge_rad'])<math.radians(.5))
        if args.native_probe_mode=='hinge_handle':
            checks.update(hinge_reaches_four_to_eight_degrees=math.radians(4.)<opened['hinge_rad']<math.radians(8.),
                handle_press_exceeds_ten_degrees=pressed['handle_rad']>math.radians(10.),
                handle_tip_descends_one_cm=pressed['handle_tip_world_m'][2]<opened['handle_tip_world_m'][2]-.01)
        else:
            checks.update(hinge_remains_locked_before_press=max(abs(r['hinge_rad']) for r in trace[:200])<math.radians(.5),
                latch_locked_before_press=all(r['latch_locked'] for r in trace[:200]),
                latch_released_after_press=not pressed['latch_locked'],
                retraction_at_least_twenty_mm=pressed['bolt_retraction_m']>=.02,
                hinge_opens_more_than_two_degrees=pressed['hinge_rad']>math.radians(2.),
                handle_tip_descends_three_cm=pressed['handle_tip_world_m'][2]<rest['handle_tip_world_m'][2]-.03)
        passed=all(checks.values())
        status='passed' if passed else 'failed'
        result.update(physics_probe_status=status,checks=checks,rest=rest,opened=opened,pressed=pressed,
                      probe_joint_limit_deg=binding['probe_joint_limit_deg'],
                      maximum_supported_opening_angle_verified=False,
                      probe_mode=args.native_probe_mode,
                      latch_coupling_status='physics_probe_'+status if args.native_probe_mode=='latch' else 'not_yet_connected',
                      robot_workflow_status='not_yet_validated')
        output=Path(args.native_binding).parent
        prefix='latch_' if args.native_probe_mode=='latch' else ''
        (output/(prefix+'physics_probe.json')).write_text(json.dumps(result,indent=2)+'\n')
        (output/(prefix+'physics_trace.json')).write_text(json.dumps(trace,indent=2)+'\n')
        print('NATIVE_'+args.native_probe_mode.upper()+'_PHYSICS_'+status.upper(),json.dumps(dict(checks=checks,rest=rest,opened=opened,pressed=pressed)),flush=True)
        sim.stop()
        assert passed,checks
    finally:
        app.close(wait_for_replicator=False)


if __name__=='__main__':main()
