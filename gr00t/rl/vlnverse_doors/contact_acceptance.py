"""Zero-contact-to-80-degree acceptance, observing from the first physics step."""
import json
import math
import os
import hashlib
import shutil
from pathlib import Path


def main():
    from gr00t.rl.apps.manipulation_cli import _parser
    from legged_gym.utils.isaaclab_app import launch_app
    parser=_parser();parser.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse/batch_handle_bindings'))
    parser.add_argument('--offset',type=int,default=0);parser.add_argument('--limit',type=int,default=8)
    parser.add_argument('--contact-diagnostics',action='store_true')
    parser.add_argument('--dynamics-diagnostics',action='store_true',help='Record actual root/body poses, joint velocities and applied force requests')
    parser.add_argument('--external-forces-every-iteration',action='store_true',help='Diagnostic PhysX integration comparison only')
    parser.add_argument('--diagnostic-no-frame-contacts',action='store_true',help='Control only; never counts as a physics acceptance pass')
    parser.add_argument('--physics-output',type=Path)
    parser.add_argument('--tight-convex-cooking',action='store_true',help='Compare a surface-conforming convex approximation without removing any collider')
    parser.add_argument('--probe-frames',type=int,default=3000)
    parser.add_argument('--opening-angle-deg',type=float,default=90.)
    parser.add_argument('--include-source-scene',action='store_true',help='Load the mandatory corrected original scene with its original collision properties')
    parser.add_argument('--environment-origin-m',type=float,nargs=3,default=(0.,0.,0.),help='Probe fixture environment translation; runtime sampling is unchanged')
    parser.add_argument('--solver-position-iterations',type=int,default=0)
    parser.add_argument('--solver-velocity-iterations',type=int,default=0)
    parser.add_argument('--asset-ids',nargs='+',help='Diagnostic subset; selection only, no per-asset behavior')
    parser.add_argument('--hard-latch-limit',action='store_true',help='Represent the engaged virtual bolt by a hinge constraint, in addition to its spring')
    parser.add_argument('--opening-torque-nm',type=float,default=2.)
    parser.add_argument('--sdf-collisions',action='store_true',help='Diagnostic alternative for source-conforming dynamic triangle collisions')
    parser.add_argument('--sdf-resolution',type=int,default=256)
    parser.add_argument('--contact-offset-m',type=float,help='Diagnostic contact detection distance; source surfaces and rest offset stay unchanged')
    parser.add_argument('--diagnostic-blocker-angle-deg',type=float,help='Add a known static triangle-box blocker; control experiment only')
    parser.add_argument('--handle-release-angle-deg',type=float,help='Additional asset probe: let the handle return after the door has opened this far')
    parser.add_argument('--stable-hold-termination',action='store_true',help='After at least 5s, stop when all joints remain below 0.005rad/s for 1s')
    parser.add_argument('--diagnostic-origin-translation-m',type=float,nargs=3,help='Coordinate stress control only; excluded from formal acceptance accounting')
    parser.add_argument('--diagnostic-mute-collider',nargs='*',default=[])
    parser.add_argument('--diagnostic-control-mode',choices=['baseline','no_latch','zero_forces'],default='baseline')
    args=parser.parse_args();args.contact_diagnostics=True;args.dynamics_diagnostics=True;args.rgb_camera_config=None;args.record_video=False;args.xr_publish_rgb_camera=False
    if args.stable_hold_termination:parser.error('stable-hold termination is retired; stop only on first contact,80degrees, or frame budget')
    # Kit saves /persistent settings even when supplied on the command line.
    # Use a private per-worker copy so the cache override cannot change another
    # task's preferences. The copy retains the active user's other settings.
    config_dir=Path(args.physics_output or args.output_dir)/'worker_user_configs'
    config_dir.mkdir(parents=True,exist_ok=True)
    private_config=(config_dir/('probe_%05d_%02d_%d.json'%(args.offset,args.limit,os.getpid()))).resolve()
    shared_configs=list(Path('/isaac-sim/kit/data/Kit/Isaac-Sim').glob('*/user.config.json'))
    if shared_configs:
        shared_config=max(shared_configs,key=lambda p:p.stat().st_mtime_ns)
        shutil.copyfile(shared_config,private_config)
    else:private_config.write_text('{}\n')
    private_config.chmod(0o600)
    # Each probe is disposable. Persisting its cooked meshes in the shared
    # derived-data store can exhaust the disk during a full-bank sweep.
    # This Kit override applies only to this process; cooking and collision
    # settings remain unchanged and no shared/persistent setting is written.
    args.kit_args=((getattr(args,'kit_args','') or '')
        +' --/app/userConfigPath='+str(private_config)
        +' --/UJITSO/datastore/allowLocalDataStore=false --/persistent/physics/useLocalMeshCache=false').strip()
    app=launch_app(args)
    try:
        import numpy as np
        import torch
        from pxr import Gf,UsdGeom,UsdPhysics
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation,ArticulationCfg
        from gr00t.rl.vlnverse_doors.native_latch import NativeLatch,NativeLatchCfg
        source=json.loads((args.root/'summary.json').read_text())
        entries=[r for r in source['results'] if r['status'] in ('source_preserving_mechanism_proposal_generated','articulation_candidate_generated')]
        if args.asset_ids:entries=[r for r in entries if r['asset_id'] in set(args.asset_ids)]
        entries=entries[args.offset:args.offset+args.limit]
        records=[json.loads(Path(r['result_path']).read_text()) for r in entries]
        output=args.physics_output or args.root/'physics';output.mkdir(parents=True,exist_ok=True)
        evidence_tag='%05d_%02d'%(args.offset,len(records))
        initialization_evidence=output/('initialization_contacts_'+evidence_tag+'.json')
        reset_evidence=output/('reset_observation_'+evidence_tag+'.json')
        step_evidence=output/('all_step_observations_'+evidence_tag+'.json')
        sim_cfg=sim_utils.SimulationCfg(dt=.005,device=args.device)
        if args.external_forces_every_iteration:sim_cfg.physx.enable_external_forces_every_iteration=True
        if args.solver_position_iterations:sim_cfg.physx.min_position_iteration_count=args.solver_position_iterations
        if args.solver_velocity_iterations:sim_cfg.physx.min_velocity_iteration_count=args.solver_velocity_iterations
        sim=sim_utils.SimulationContext(sim_cfg)
        scene_contexts=[];probe_origins=[]
        environment_origin=np.asarray(args.diagnostic_origin_translation_m if args.diagnostic_origin_translation_m is not None else args.environment_origin_m)
        for i,record in enumerate(records):
            path='/World/Mechanisms/Door_%04d'%i;prim=sim.stage.DefinePrim(path,'Xform')
            prim.GetReferences().AddReference(str(Path(record['generated_usd']).resolve()),record['assembly']['native_root'])
            root=UsdGeom.Xformable(prim);root.ClearXformOpOrder()
            # Collision groups isolate independent probes below. Keep every
            # experiment near its own local origin: large world translations
            # can alter thin-clearance SDF contacts despite identical CAD.
            checkpoint=json.loads(Path(record['source_checkpoint']).read_text());hinge_world=np.asarray(next(h['world_position_m'] for h in checkpoint['hinge_markers'] if h['path']==record['source_structure']['hinge_marker']))
            position=Gf.Vec3d(*(environment_origin+hinge_world));root.AddTranslateOp().Set(position);probe_origins.append(np.asarray(position))
            fixed=UsdPhysics.FixedJoint(sim.stage.GetPrimAtPath(path+'/root/world_fixed_joint'))
            fixed.GetLocalPos0Attr().Set(Gf.Vec3f(*position))
            UsdPhysics.RevoluteJoint(sim.stage.GetPrimAtPath(path+'/root/hinge_joint')).GetUpperLimitAttr().Set(args.opening_angle_deg)
            if args.include_source_scene:
                from gr00t.rl.vlnverse_doors.probe_scene import install_source_scene
                scene_contexts.append(install_source_scene(sim.stage,path,record,hinge_world,environment_origin))
            if args.tight_convex_cooking:
                from pxr import Usd,PhysxSchema
                for child in Usd.PrimRange(prim):
                    if child.IsA(UsdGeom.Mesh) and child.HasAPI(UsdPhysics.MeshCollisionAPI) and UsdPhysics.MeshCollisionAPI(child).GetApproximationAttr().Get()=='convexDecomposition':
                        cooking=PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(child)
                        cooking.CreateShrinkWrapAttr(True);cooking.CreateErrorPercentageAttr(.1);cooking.CreateVoxelResolutionAttr(1000000)
            if args.sdf_collisions:
                from pxr import Usd,PhysxSchema
                for child in Usd.PrimRange(prim):
                    if child.IsA(UsdGeom.Mesh) and child.HasAPI(UsdPhysics.MeshCollisionAPI) and UsdPhysics.MeshCollisionAPI(child).GetApproximationAttr().Get() in ('convexDecomposition','sdf'):
                        UsdPhysics.MeshCollisionAPI(child).GetApproximationAttr().Set('sdf')
                        sdf=PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(child)
                        sdf.CreateSdfResolutionAttr(args.sdf_resolution);sdf.CreateSdfTriangleCountReductionFactorAttr(1.)
            if args.diagnostic_blocker_angle_deg is not None:
                from scipy.spatial.transform import Rotation
                checkpoint=json.loads(Path(record['source_checkpoint']).read_text());hinge_world=np.asarray(next(h['world_position_m'] for h in checkpoint['hinge_markers'] if h['path']==record['source_structure']['hinge_marker']))
                radial=(np.asarray(record['binding']['handle_pivot_world_m'])-hinge_world)*.6
                center=Rotation.from_rotvec([0.,0.,math.radians(args.diagnostic_blocker_angle_deg)*record['binding']['opening_world_z_sign']]).apply(radial)
                center[2]=(np.asarray(record['binding']['handle_pivot_world_m'])-hinge_world)[2]
                corners=np.asarray([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*np.asarray([.15,.15,.25])+center
                mesh=UsdGeom.Mesh.Define(sim.stage,path+'/source_frame/diagnostic_blocker')
                mesh.CreatePointsAttr(corners.tolist());mesh.CreateFaceVertexCountsAttr([4]*6)
                mesh.CreateFaceVertexIndicesAttr([0,1,3,2,4,6,7,5,0,4,5,1,2,3,7,6,0,2,6,4,1,5,7,3])
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True);UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')
            if args.diagnostic_no_frame_contacts:
                from pxr import Usd
                for child in Usd.PrimRange(sim.stage.GetPrimAtPath(path+'/source_frame')):
                    if child.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Set(False)
        if args.contact_offset_m is not None:
            if args.contact_offset_m<=0:raise ValueError('contact_offset_m_must_be_positive')
            from pxr import Usd,PhysxSchema
            for child in Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Mechanisms')):
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    PhysxSchema.PhysxCollisionAPI.Apply(child).CreateContactOffsetAttr(args.contact_offset_m)
        diagnostic_muted=[]
        if args.diagnostic_mute_collider:
            from pxr import Usd
            for child in Usd.PrimRange(sim.stage.GetPrimAtPath('/World/Mechanisms')):
                if child.HasAPI(UsdPhysics.CollisionAPI) and any(token in str(child.GetPath()) for token in args.diagnostic_mute_collider):
                    UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
                    diagnostic_muted.append(str(child.GetPath()))
        (output/('muted_colliders_'+evidence_tag+'.json')).write_text(json.dumps(dict(paths=diagnostic_muted,diagnostic_only=True),indent=2)+'\n')
        # These are independent experiments. A diverging door must never hit
        # another experiment, including experiments sharing the local origin.
        groups=[UsdPhysics.CollisionGroup.Define(sim.stage,'/World/ProbeIsolation/group_%04d'%i) for i in range(len(records))]
        for i,group in enumerate(groups):
            group.GetCollidersCollectionAPI().GetIncludesRel().SetTargets(['/World/Mechanisms/Door_%04d'%i])
            group.GetFilteredGroupsRel().SetTargets([other.GetPath() for j,other in enumerate(groups) if j!=i])
        doors=Articulation(ArticulationCfg(prim_path='/World/Mechanisms/Door_.*',spawn=None,actuators={}))
        contact_pairs={}
        reset_step_observations=[]
        observation_phase={"value":"before_reset"}
        if args.contact_diagnostics:
            import omni.physx
            import carb
            carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
            from pxr import PhysxSchema,PhysicsSchemaTools
            for i in range(len(records)):
                for body in ('door_panel','door_handle'):
                    PhysxSchema.PhysxContactReportAPI.Apply(sim.stage.GetPrimAtPath('/World/Mechanisms/Door_%04d/'%i+body)).CreateThresholdAttr(0.)
            def on_contact(headers,data):
                for header in headers:
                    pair=(str(PhysicsSchemaTools.intToSdfPath(header.collider0)),str(PhysicsSchemaTools.intToSdfPath(header.collider1)))
                    entry=contact_pairs.setdefault(pair,dict(count=0,max_impulse=0.,example_positions=[],first_phase=observation_phase['value'],nonzero_events=[]))
                    entry['count']+=header.num_contact_data
                    for point in data[header.contact_data_offset:header.contact_data_offset+header.num_contact_data]:
                        entry['max_impulse']=max(entry['max_impulse'],float(np.linalg.norm(point.impulse)))
                        if np.linalg.norm(point.impulse)>0 and len(entry['nonzero_events'])<8:entry['nonzero_events'].append(dict(phase=observation_phase['value'],impulse=list(point.impulse),position=list(point.position),normal=list(point.normal),separation=float(point.separation)))
                        if len(entry['example_positions'])<3:entry['example_positions'].append(list(point.position))
            # Keep the subscription alive for the entire diagnostic run.
            _contact_subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
        import omni.physx
        def observe_physics_step(dt):
            if len(reset_step_observations)>=90:return
            item=dict(index=len(reset_step_observations),phase=observation_phase['value'],dt=float(dt))
            try:
                if doors.is_initialized:
                    item['joint_pos_rad']=doors.root_physx_view.get_dof_positions().detach().cpu().numpy().tolist()
                    item['joint_vel_rad_s']=doors.root_physx_view.get_dof_velocities().detach().cpu().numpy().tolist()
                else:item['articulation_initialized']=False
            except Exception as error:item['observation_error']=str(error)
            reset_step_observations.append(item)
        # The retained handle owns the callback lifetime; it is not dead state.
        _reset_subscription=omni.physx.get_physx_interface().subscribe_physics_step_events(observe_physics_step)
        from isaacsim.core.simulation_manager import SimulationManager
        import omni.physics.tensors
        first_step_records=[]
        early_views={}
        early_sensors=['/World/Mechanisms/Door_%04d/%s'%(i,b) for i in range(len(records)) for b in ('door_panel','door_handle')]
        early_filters=[str(p.GetPath()) for p in sim.stage.Traverse() if ('/source_frame/' in str(p.GetPath()) or '/scene_context/' in str(p.GetPath())) and p.HasAPI(UsdPhysics.CollisionAPI)]
        def early_setup():
            if early_views:return
            try:
                view=omni.physics.tensors.create_simulation_view('torch')
                view.set_subspace_roots('/')
                early_views['simulation']=view
                early_views['contact']=view.create_rigid_contact_view(early_sensors,filter_patterns=[early_filters for _ in early_sensors],max_contact_data_count=16384)
                early_views['panel']=view.create_rigid_body_view('/World/Mechanisms/Door_*/door_panel')
                early_views['articulation']=view.create_articulation_view('/World/Mechanisms/Door_*/root/world_fixed_joint')
            except Exception as error:
                early_views.clear()
                first_step_records.append(dict(phase='before_warmup',setup_error=str(error)))
        def early_read():
            if 'contact' not in early_views:return
            try:
                force,points,normals,separations,counts,starts=[x.detach().cpu().numpy() for x in early_views['contact'].get_contact_data(.005)]
                sample=dict(phase=observation_phase['value'],initialization_step=len([r for r in first_step_records if 'pairs' in r]),pairs=[])
                try:sample['joint_pos_rad']=early_views['articulation'].get_dof_positions().detach().cpu().numpy().tolist()
                except Exception as error:sample['joint_pose_error']=str(error)
                try:sample['panel_transforms_xyzw']=early_views['panel'].get_transforms().detach().cpu().numpy().tolist()
                except Exception as error:sample['panel_pose_error']=str(error)
                for sensor,filt in np.argwhere(counts>0):
                    start=int(starts[sensor,filt]);count=int(counts[sensor,filt]);ids=np.arange(start,start+count);ids=ids[np.abs(force[ids].reshape(-1))>0][:128]
                    if len(ids):sample['pairs'].append(dict(sensor_path=early_sensors[sensor],filter_path=early_filters[filt],normal_forces_n=force[ids].reshape(-1).tolist(),points_world_m=points[ids].tolist(),normals_world=normals[ids].tolist(),separations_m=separations[ids].reshape(-1).tolist()))
                first_step_records.append(sample)
            except Exception as error:
                import traceback
                first_step_records.append(dict(phase=observation_phase['value'],read_error=str(error),traceback=traceback.format_exc()))
        class ObservePhysicsUpdates:
            def __init__(self,original):self.original=original
            def __getattr__(self,name):return getattr(self.original,name)
            def update_simulation(self,*args,**kwargs):
                early_setup()
                return self.original.update_simulation(*args,**kwargs)
        class ObservePhysicsFetch:
            def __init__(self,original):self.original=original
            def __getattr__(self,name):return getattr(self.original,name)
            def fetch_results(self,*args,**kwargs):
                result=self.original.fetch_results(*args,**kwargs)
                early_read()
                return result
        original_update_interface=SimulationManager._physx_interface
        original_fetch_interface=SimulationManager._physx_sim_interface
        SimulationManager._physx_interface=ObservePhysicsUpdates(original_update_interface)
        SimulationManager._physx_sim_interface=ObservePhysicsFetch(original_fetch_interface)
        observation_phase['value']='inside_sim_reset'
        print('MECHANISM_RESET_BEGIN',args.offset,len(records),flush=True);sim.reset()
        print('MECHANISM_RESET_COMPLETE',args.offset,len(records),flush=True)
        observation_phase['value']='after_reset_before_manual_forces'
        early_read()
        SimulationManager._physx_interface=original_update_interface
        SimulationManager._physx_sim_interface=original_fetch_interface
        initialization_evidence.write_text(json.dumps(dict(asset_ids=[r['asset_id'] for r in records],records=first_step_records,diagnostic_only=True,physics_calls_delegated_unchanged=True),indent=2)+'\n')
        reset_record=dict(mode=args.diagnostic_control_mode,source_scene=args.include_source_scene,frame_contacts=not args.diagnostic_no_frame_contacts,diagnostic_only=True,initial_q=doors.root_physx_view.get_dof_positions().detach().cpu().numpy().tolist(),initial_v=doors.root_physx_view.get_dof_velocities().detach().cpu().numpy().tolist(),reset_steps=list(reset_step_observations),reset_contacts=[dict(pair=list(k),**v) for k,v in contact_pairs.items()])
        reset_evidence.write_text(json.dumps(reset_record,indent=2)+'\n')
        if not doors.is_fixed_base:
            raise RuntimeError('native_door_requires_fixed_base_articulation_at_world_joint')
        panel_body=doors.body_names.index('door_panel')
        world_poses=[]
        dynamics=[];net_contacts=None;net_contact_error=None;detailed_contact_error=None
        if args.dynamics_diagnostics:
            try:
                paths=['/World/Mechanisms/Door_%04d/%s'%(i,body) for i in range(len(records)) for body in ('door_panel','door_handle')]
                net_contacts=doors._physics_sim_view.create_rigid_contact_view(paths,max_contact_data_count=16384)
            except Exception as error:net_contact_error=str(error)
        if args.contact_diagnostics:
            diagnostic=dict(asset_ids=[r['asset_id'] for r in records],body_names=doors.body_names,joint_names=doors.joint_names)
            for name in ('get_masses','get_inertias','get_coms','get_dof_stiffnesses','get_dof_dampings'):
                diagnostic[name]=getattr(doors.root_physx_view,name)().detach().cpu().numpy().tolist()
            (output/('inertias_%05d.json'%args.offset)).write_text(json.dumps(diagnostic,indent=2)+'\n')
            frame_paths=[str(p.GetPath()) for p in sim.stage.Traverse() if '/source_frame/' in str(p.GetPath()) and p.HasAPI(UsdPhysics.CollisionAPI)]
            # Observe both moving bodies of every probe. Observing only the
            # first panel misses handle contacts and every later asset.
            contact_sensor_paths=['/World/Mechanisms/Door_%04d/%s'%(i,body) for i in range(len(records)) for body in ('door_panel','door_handle')]
            contact_filter_paths=frame_paths+[str(p.GetPath()) for p in sim.stage.Traverse() if '/scene_context/' in str(p.GetPath()) and p.HasAPI(UsdPhysics.CollisionAPI)]
            contact_view=doors._physics_sim_view.create_rigid_contact_view(contact_sensor_paths,filter_patterns=[contact_filter_paths for _ in contact_sensor_paths],max_contact_data_count=16384)
            frame_force_max=np.zeros(len(frame_paths))
        hinge=doors.joint_names.index('hinge_joint');handle=doors.joint_names.index('handle_joint')
        indices=torch.arange(len(records),device=args.device,dtype=torch.int32)
        targets=torch.zeros((len(records),len(doors.joint_names)),device=args.device);targets[:,handle]=math.radians(-15.)
        latch_config=records[0].get('latch_candidate',{}).get('config',{})
        if any(r.get('latch_candidate',{}).get('config',{})!=latch_config for r in records):raise ValueError('physics_batch_requires_homogeneous_latch_configuration')
        effort=torch.zeros_like(targets);latch=NativeLatch(NativeLatchCfg(**latch_config));angles=[];locks=[];retractions=[]
        release_frames=torch.full((len(records),),-1,device=args.device,dtype=torch.long)
        stable_completion=False
        first_reach_frames=np.full(len(records),-1,dtype=np.int64)
        first_contact_frames=np.full(len(records),-1,dtype=np.int64)
        initial_contacts=np.asarray([any(any(p['sensor_path'].startswith('/World/Mechanisms/Door_%04d/'%i) for p in row.get('pairs',[])) for row in first_step_records) for i in range(len(records))])
        opening_signs=np.asarray([r['binding']['opening_world_z_sign'] for r in records])
        if args.hard_latch_limit:
            latch_limits=doors.root_physx_view.get_dof_limits().clone();open_upper=latch_limits[:,hinge,1].clone();previous_locks=None
        initial_probe_state=None
        if args.dynamics_diagnostics:
            initial_probe_state=dict(joint_pos_rad=doors.data.joint_pos.detach().cpu().numpy().tolist(),
                joint_vel_rad_s=doors.data.joint_vel.detach().cpu().numpy().tolist(),
                body_pos_w=doors.data.body_pos_w.detach().cpu().numpy().tolist(),
                body_quat_w=doors.data.body_quat_w.detach().cpu().numpy().tolist())
        for frame in range(args.probe_frames):
            observation_phase['value']='manual_frame_%d'%frame
            pre_q=doors.data.joint_pos.detach().cpu().numpy().tolist()
            pre_v=doors.data.joint_vel.detach().cpu().numpy().tolist()
            if frame==200:targets[:,handle]=math.radians(35.)
            state=latch.step(doors.data.joint_pos[:,hinge],doors.data.joint_vel[:,hinge],doors.data.joint_pos[:,handle])
            if args.handle_release_angle_deg is not None and frame>200:
                release=(release_frames<0)&~state['locked']&(doors.data.joint_pos[:,hinge]>=math.radians(args.handle_release_angle_deg))
                release_frames[release]=frame;targets[release,handle]=math.radians(-15.)
            if args.hard_latch_limit and (previous_locks is None or not torch.equal(previous_locks,state['locked'])):
                latch_limits[:,hinge,1]=torch.where(state['locked'],latch_limits[:,hinge,0],open_upper)
                doors.root_physx_view.set_dof_limits(latch_limits,indices)
                previous_locks=state['locked'].clone()
            effort[:,hinge]=torch.nan_to_num(args.opening_torque_nm+state['hinge_effort_nm'],nan=0.,posinf=0.,neginf=0.)
            if args.diagnostic_control_mode=='no_latch':effort[:,hinge]=args.opening_torque_nm
            if args.diagnostic_control_mode=='zero_forces':effort[:,:]=0.
            effort[torch.as_tensor((first_reach_frames>=0)|(first_contact_frames>=0)|initial_contacts,device=args.device),:]=0.
            doors.root_physx_view.set_dof_actuation_forces(effort,indices)
            doors.root_physx_view.set_dof_position_targets(targets,indices)
            sim.step(render=False);doors.update(.005)
            world_poses.append(torch.cat((doors.data.root_pos_w,doors.data.root_quat_w,
                doors.data.body_pos_w[:,panel_body],doors.data.body_quat_w[:,panel_body]),
                dim=1).detach().cpu().numpy().copy())
            if args.dynamics_diagnostics:
                sample=dict(frame=frame,pre_step_joint_pos_rad=pre_q,pre_step_joint_vel_rad_s=pre_v,joint_pos_rad=doors.data.joint_pos.detach().cpu().numpy().tolist(),
                    joint_vel_rad_s=doors.data.joint_vel.detach().cpu().numpy().tolist(),
                    root_pos_w=doors.data.root_pos_w.detach().cpu().numpy().tolist(),
                    root_quat_w=doors.data.root_quat_w.detach().cpu().numpy().tolist(),
                    body_pos_w=doors.data.body_pos_w.detach().cpu().numpy().tolist(),
                    body_quat_w=doors.data.body_quat_w.detach().cpu().numpy().tolist(),
                    requested_effort_nm=effort.detach().cpu().numpy().tolist(),
                    latch_effort_nm=state['hinge_effort_nm'].detach().cpu().numpy().tolist())
                if net_contacts is not None:
                    try:sample['net_contact_forces_n']=net_contacts.get_net_contact_forces(.005).detach().cpu().numpy().tolist()
                    except Exception as error:net_contact_error=str(error);net_contacts=None
                if args.contact_diagnostics:
                    try:
                        normal_forces,points,normals,separations,counts,starts=[value.detach().cpu().numpy() for value in contact_view.get_contact_data(.005)]
                        pairs=[]
                        for sensor,filter_index in np.argwhere(counts>0):
                            count=int(counts[sensor,filter_index]);start=int(starts[sensor,filter_index])
                            contact_indices=np.arange(start,start+count)
                            contact_indices=contact_indices[np.argsort(np.abs(normal_forces[contact_indices].reshape(-1)))[::-1][:128]]
                            pairs.append(dict(sensor_path=contact_sensor_paths[sensor],filter_path=contact_filter_paths[filter_index],contact_count=count,
                                saved_contact_count=len(contact_indices),saved_contact_order='descending_absolute_normal_force',normal_forces_n=normal_forces[contact_indices].reshape(-1).tolist(),
                                points_world_m=points[contact_indices].tolist(),normals_world=normals[contact_indices].tolist(),
                                separations_m=separations[contact_indices].reshape(-1).tolist()))
                        sample['filtered_contact_data']=pairs
                    except Exception as error:detailed_contact_error=str(error);sample['filtered_contact_data_error']=str(error)
                dynamics.append(sample)
            if args.contact_diagnostics:
                forces=contact_view.get_contact_force_matrix(.005).detach().cpu().numpy()
                frame_force_max=np.maximum(frame_force_max,np.linalg.norm(forces[:,:len(frame_paths)],axis=2).max(axis=0))
            angles.append(doors.data.joint_pos.detach().cpu().numpy().copy())
            locks.append(state['locked'].detach().cpu().numpy().copy());retractions.append(state['bolt_retraction_m'].detach().cpu().numpy().copy())
            panel_quat=world_poses[-1][:,10:14].astype(float)
            quat_norm=np.linalg.norm(panel_quat,axis=1)
            panel_quat=panel_quat/np.where(quat_norm>1e-12,quat_norm,1.)[:,None]
            w,x,y,z=panel_quat.T
            actual_deg=np.rad2deg(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))*opening_signs
            reached=(first_reach_frames<0)&np.isfinite(actual_deg)&(actual_deg>=80.-1e-9)
            first_reach_frames[reached]=frame
            for i in np.flatnonzero(reached):
                print('MECHANISM_REFERENCE_REACHED',records[i]['asset_id'],frame,float(actual_deg[i]),flush=True)
            if dynamics:
                pairs=dynamics[-1].get('filtered_contact_data',[])
                for i in range(len(records)):
                    if first_contact_frames[i]<0 and any(p['sensor_path'].startswith('/World/Mechanisms/Door_%04d/'%i) and max(map(abs,p['normal_forces_n']),default=0)>0 for p in pairs):first_contact_frames[i]=frame
            if ((first_reach_frames>=0)|(first_contact_frames>=0)|initial_contacts).all():break
            if frame%100==0:print('MECHANISM_FRAME',args.offset,frame,flush=True)
            if not np.isfinite(angles[-1]).all():break
            if (np.any(np.abs(angles[-1][:,hinge])>math.pi)
                    or np.any(np.abs(angles[-1][:,handle])>math.pi/2)):
                # Stop a corrupt shared scene promptly; the supervisor retries
                # unfinished probes in smaller isolated groups.
                break
            if args.stable_hold_termination and len(angles)>=1000:
                recent=np.stack(angles[-401:])
                if np.max(np.abs(np.diff(recent,axis=0))/.005)<=.005 and all(np.array_equal(locks[-1],x) for x in locks[-401:]):
                    stable_completion=True;break
        step_evidence.write_text(json.dumps(dict(steps=reset_step_observations,contacts=[dict(pair=list(k),**v) for k,v in contact_pairs.items()],diagnostic_only=True),indent=2)+'\n')
        angles=np.stack(angles);locks=np.stack(locks);retractions=np.stack(retractions)
        world_poses=np.stack(world_poses)
        pose_file=output/('world_poses_%05d_%02d.npz'%(args.offset,len(records)))
        np.savez_compressed(pose_file,asset_ids=np.asarray([r['asset_id'] for r in records]),
            dt_s=.005,root_pos_w=world_poses[:,:,:3],root_quat_w=world_poses[:,:,3:7],
            panel_pos_w=world_poses[:,:,7:10],panel_quat_w=world_poses[:,:,10:14],
            joint_pos_rad=angles,joint_names=np.asarray(doors.joint_names),
            probe_origins_m=np.asarray(probe_origins))
        from gr00t.rl.vlnverse_doors.probe_validity import (mechanism_trace_is_numerically_valid,
            reference_motion_checks,REFERENCE_PROTOCOL_VERSION,batch_numerical_prefix)
        numerical_prefix=batch_numerical_prefix(angles,hinge,handle,world_poses)
        bad_frames=np.flatnonzero(~numerical_prefix)
        first_batch_bad_frame=int(bad_frames[0]) if len(bad_frames) else None
        evaluated_frames=[1 if initial_contacts[i] else min([int(f)+1 for f in (first_reach_frames[i],first_contact_frames[i]) if f>=0] or [len(angles)]) for i in range(len(records))]
        valid_bounds=[mechanism_trace_is_numerically_valid(angles[:evaluated_frames[i],i,hinge],angles[:evaluated_frames[i],i,handle]) for i in range(len(records))]
        numeric_valid=bool(np.isfinite(angles).all()) and all(valid_bounds);results=[]
        for i,record in enumerate(records):
            end=evaluated_frames[i]
            h=angles[:end,i,hinge];a=angles[:end,i,handle]
            event_mode=args.handle_release_angle_deg is not None
            press_window=a[min(200,len(a)-1):]
            checks=dict(finite=bool(np.isfinite(angles[:end,i]).all()),
                joint_excursions_numerically_valid=valid_bounds[i],
                batch_numerically_valid_through_completion=bool(numerical_prefix[end-1]),
                complete_probe=bool(initial_contacts[i] or first_contact_frames[i]>=0 or first_reach_frames[i]>=0 or len(angles)==args.probe_frames),
                no_contact_before_reference_angle=bool(not initial_contacts[i] and (first_contact_frames[i]<0 or (first_reach_frames[i]>=0 and first_contact_frames[i]>first_reach_frames[i]))),
                contact_observation_valid=not any(r.get('read_error') or r.get('setup_error') for r in first_step_records) and detailed_contact_error is None,
                locked_hinge_within_half_degree=bool(np.max(np.abs(h[:200]))<math.radians(.5)),
                latch_stays_locked_before_press=bool(locks[:200,i].all()),
                handle_reaches_thirty_degrees=bool((press_window.max() if event_mode else a[-1])>math.radians(30.)),
                latch_released_after_press=not bool(locks[end-1,i]),
                retraction_at_least_twenty_mm=bool((retractions[:end,i].max() if event_mode else retractions[end-1,i])>=.02),
                hinge_opens_more_than_two_degrees=bool(h[-1]>math.radians(2.)))
            world_checks,world_metrics=reference_motion_checks(h,a,world_poses[:end,i,:3],world_poses[:end,i,3:7],
                world_poses[:end,i,7:10],world_poses[:end,i,10:14],record['binding']['opening_world_z_sign'],
                .005,upper_deg=args.opening_angle_deg)
            checks.update(world_checks)
            expected=np.asarray(probe_origins[i])
            checks['fixed_anchor_at_expected_position']=bool(np.max(np.linalg.norm(world_poses[:end,i,:3]-expected,axis=1))<=.001)
            status=('passed' if all(checks.values()) else 'failed_needs_assembly_review') if valid_bounds[i] and checks['finite'] and checks['batch_numerically_valid_through_completion'] else 'indeterminate_batch_numeric_errors'
            diagnostic=bool(source.get('diagnostic_only',False) or not args.include_source_scene or args.diagnostic_no_frame_contacts or args.diagnostic_blocker_angle_deg is not None or args.diagnostic_mute_collider or args.diagnostic_control_mode!='baseline' or args.diagnostic_origin_translation_m is not None or args.sdf_collisions or args.tight_convex_cooking or args.contact_offset_m is not None or args.external_forces_every_iteration)
            if diagnostic:status='diagnostic_control_not_acceptance'
            if args.diagnostic_blocker_angle_deg is not None:status='diagnostic_control_not_acceptance'
            result=dict(asset_id=record['asset_id'],mechanism_probe_status=status,checks=checks,
                batch_integrity_validated=numeric_valid,all_batch_states_finite=numeric_valid,cross_asset_collisions_filtered=True,isolated_asset_count=len(records),probe_device=args.device,
                hinge_trace_rad=h.tolist(),handle_trace_rad=a.tolist(),latch_locked_trace=locks[:end,i].tolist(),
                bolt_retraction_trace_m=retractions[:end,i].tolist(),opening_torque_before_and_after_press_nm=args.opening_torque_nm,
                dt_s=.005,handle_press_frame=200,handle_target_deg=35.,
                assembly_result=entries[i]['result_path'],geometry_unchanged=True,
                robot_workflow_changed=False,original_opening_direction_verified=False,
                original_maximum_angle_verified=False,complete_adaptation_verified=False,asset_rejected=False)
            result['diagnostic_frame_contacts_disabled']=args.diagnostic_no_frame_contacts
            result['first_batch_numerical_error_frame']=first_batch_bad_frame
            result['probe_coordinate_convention']='collision_group_isolated_local_origin'
            if args.diagnostic_origin_translation_m is not None:
                result['probe_coordinate_convention']='collision_group_isolated_translated_origin_control'
                result['diagnostic_origin_translation_m']=args.diagnostic_origin_translation_m
                result['diagnostic_origin_spacing_m']=0.
            result['reference_protocol_version']=REFERENCE_PROTOCOL_VERSION
            result['world_motion_metrics']=world_metrics
            result['world_pose_trace']=dict(path=str(pose_file),asset_index=i,dt_s=.005,frame_count=end)
            result['fixed_base_verified']=bool(doors.is_fixed_base)
            result['generated_usd_sha256']=hashlib.sha256(Path(record['generated_usd']).read_bytes()).hexdigest()
            result['probe_isolation_version']=4
            result['probe_coordinate_version']=1
            result['environment_origin_m']=environment_origin.tolist()
            result['probe_coordinate_convention']='source_world_plus_environment_origin'
            result['diagnostic_only']=diagnostic
            result['acceptance_contact_policy']='Any physical contact through the first80-degree crossing frame fails, including initialization; simultaneous contact/reach fails conservatively.'
            result['initialization_contact_detected']=bool(initial_contacts[i])
            result['initialization_contact_evidence']=dict(path=str(initialization_evidence),asset_index=i)
            result['reset_observation_path']=str(reset_evidence)
            result['step_observation_path']=str(step_evidence)
            result['dynamics_evidence_path']=str(output/('dynamics_%05d.json'%args.offset))
            result['contacts_evidence_path']=str(output/('contacts_%05d.json'%args.offset))
            result['first_manual_contact_frame']=int(first_contact_frames[i]) if first_contact_frames[i]>=0 else None
            result['cooking_local_disk_cache_enabled']=False
            result['physx_sdk_local_mesh_cache_enabled']=False
            result['private_worker_user_config']=str(private_config)
            result['tight_convex_cooking']=args.tight_convex_cooking
            result['hard_latch_limit']=args.hard_latch_limit
            result['latch_config']=latch_config
            result['sdf_collisions']=args.sdf_collisions
            result['sdf_resolution_override']=args.sdf_resolution if args.sdf_collisions else None
            result['contact_offset_override_m']=args.contact_offset_m
            result['external_forces_every_iteration_override']=args.external_forces_every_iteration
            result['cuda_visible_devices']=os.environ.get('CUDA_VISIBLE_DEVICES')
            result['collision_backend']='sdf' if args.sdf_collisions else record.get('binding',{}).get('dynamic_collision_backend','convexDecomposition')
            result['diagnostic_blocker_angle_deg']=args.diagnostic_blocker_angle_deg
            result['handle_release_angle_deg']=args.handle_release_angle_deg
            result['handle_release_frame']=int(release_frames[i].item())
            result['press_and_retraction_checks_use_event_peaks']=event_mode
            result['stable_hold_termination']=args.stable_hold_termination
            result['completed_by_stable_hold']=stable_completion
            result['actual_probe_frames']=end
            result['batch_simulated_frames']=len(angles)
            result['completed_by_reference_angle']=bool(first_reach_frames[i]>=0)
            result['first_reference_reach_frame']=int(first_reach_frames[i]) if first_reach_frames[i]>=0 else None
            result.update(probe_frames=args.probe_frames,probe_joint_limit_deg=args.opening_angle_deg,
                          solver_position_iterations=args.solver_position_iterations,solver_velocity_iterations=args.solver_velocity_iterations,
                          observed_peak_opening_deg=float(np.rad2deg(h).max()) if checks['finite'] else None,
                          scene_obstacles_included=bool(args.include_source_scene),
                          observed_angle_is_original_maximum=False)
            if args.include_source_scene:result['scene_context']=scene_contexts[i]
            path=output/(record['asset_id'].replace(':','_')+'.json');path.write_text(json.dumps(result,indent=2)+'\n')
            results.append(dict(asset_id=record['asset_id'],status=status,result_path=str(path)))
        summary=dict(offset=args.offset,completed=len(results),passed=sum(r['status']=='passed' for r in results),results=results)
        if args.dynamics_diagnostics:
            (output/('dynamics_%05d.json'%args.offset)).write_text(json.dumps(dict(asset_ids=[r['asset_id'] for r in records],
                joint_names=doors.joint_names,body_names=doors.body_names,is_fixed_base=doors.is_fixed_base,
                external_forces_every_iteration=bool(sim_cfg.physx.enable_external_forces_every_iteration),
                net_contact_error=net_contact_error,detailed_contact_error=detailed_contact_error,
                contact_sensor_paths=contact_sensor_paths if args.contact_diagnostics else None,
                contact_filter_paths=contact_filter_paths if args.contact_diagnostics else None,initial_probe_state=initial_probe_state,dynamics_sampling_schedule='every frame for first10 frames, then every10 frames',samples=dynamics),indent=2)+'\n')
        if args.contact_diagnostics:
            (output/('contacts_%05d.json'%args.offset)).write_text(json.dumps([dict(colliders=list(pair),**value) for pair,value in contact_pairs.items()],indent=2)+'\n')
            (output/('frame_forces_%05d.json'%args.offset)).write_text(json.dumps(dict(paths=frame_paths,max_forces_n=frame_force_max.tolist()),indent=2)+'\n')
        (output/('worker_%05d_summary.json'%args.offset)).write_text(json.dumps(summary,indent=2)+'\n')
        print('MECHANISM_WORKER_SAVED',args.offset,len(results),summary['passed'],flush=True)
        # A standalone worker exits after saving, even if PhysX became invalid.
        os._exit(0)
    finally:app.close(wait_for_replicator=False)


if __name__=='__main__':main()
