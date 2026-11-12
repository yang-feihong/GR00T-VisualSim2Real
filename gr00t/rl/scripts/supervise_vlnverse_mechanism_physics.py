"""Run all source-preserving handle/latch proposals in isolated physics workers."""
import argparse
import json
import subprocess
import time
import hashlib
import os
import signal
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from gr00t.rl.vlnverse_doors.probe_validity import mechanism_trace_is_numerically_valid,REFERENCE_PROTOCOL_VERSION


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    from gr00t.rl.vlnverse_doors.final_selection import FINAL_CATALOG_PATH
    parser.add_argument('--root',type=Path,default=FINAL_CATALOG_PATH.parent)
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--batch_size',type=int,default=8)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--probe-frames',type=int,default=3000)
    parser.add_argument('--opening-angle-deg',type=float,default=90.)
    parser.add_argument('--include-source-scene',action='store_true')
    parser.add_argument('--environment-origin-m',type=float,nargs=3,default=(0.,0.,0.))
    parser.add_argument('--physics-output',type=Path)
    parser.add_argument('--hard-latch-limit',action='store_true')
    parser.add_argument('--opening-torque-nm',type=float,default=2.)
    parser.add_argument('--worker-timeout-s',type=float,default=300.,help='Maximum time without worker log progress; active long probes may continue')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--stable-hold-termination',action='store_true')
    parser.add_argument('--diagnostic-origin-translation-m',type=float,nargs=3)
    parser.add_argument('--start-index',type=int,default=0)
    parser.add_argument('--end-index',type=int)
    parser.add_argument('--summary-name',default='summary.json')
    args=parser.parse_args()
    if args.stable_hold_termination:parser.error('stable-hold termination is retired; use first contact or first 80-degree reach')
    data=json.loads((args.root/'summary.json').read_text())
    records=[r for r in data['results'] if r['status'] in ('source_preserving_mechanism_proposal_generated','articulation_candidate_generated')]
    if args.limit:records=records[:args.limit]
    start_index=args.start_index;end_index=len(records) if args.end_index is None else min(args.end_index,len(records))
    if not 0<=start_index<=end_index:raise ValueError('invalid_probe_index_range')
    output=args.physics_output or args.root/'physics';output.mkdir(parents=True,exist_ok=True);logs=output/'worker_logs';logs.mkdir(exist_ok=True)
    def run(offset,count):
        command=['/workspace/isaaclab/_isaac_sim/python.sh','-m','gr00t.rl.scripts.batch_validate_vlnverse_mechanisms',
            '--headless','--device',args.device,'--output_dir',str(output),'--root',str(args.root),'--offset',str(offset),'--limit',str(count),
            '--probe-frames',str(args.probe_frames),'--opening-angle-deg',str(args.opening_angle_deg),'--opening-torque-nm',str(args.opening_torque_nm)]
        command+=['--physics-output',str(output)]
        if args.include_source_scene:command+=['--include-source-scene']
        command+=['--environment-origin-m',*map(str,args.environment_origin_m)]
        if args.hard_latch_limit:command+=['--hard-latch-limit']
        if args.diagnostic_origin_translation_m is not None:command+=['--diagnostic-origin-translation-m',*map(str,args.diagnostic_origin_translation_m)]
        started=time.time_ns();log=logs/('batch_%05d_%02d.log'%(offset,count))
        with log.open('w') as stream:
            process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            (logs/('batch_%05d_%02d.pid.json'%(offset,count))).write_text(json.dumps(dict(pid=process.pid,command=command,log=str(log)),indent=2)+'\n')
            absolute_deadline=time.monotonic()+max(1800.,6*args.worker_timeout_s)
            while True:
                try:
                    code=process.wait(timeout=10.);break
                except subprocess.TimeoutExpired:
                    idle=time.time()-log.stat().st_mtime
                    if idle<=args.worker_timeout_s and time.monotonic()<absolute_deadline:continue
                    try:os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    try:code=process.wait(timeout=10.)
                    except subprocess.TimeoutExpired:
                        try:os.killpg(process.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                        code=process.wait()
                    # python.sh can exit on SIGTERM while Isaac's child keeps
                    # running in the same group. Reap the complete timed-out
                    # worker group even when the wrapper exited promptly.
                    try:os.killpg(process.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    stream.write('\nWORKER_TIMEOUT_IDLE_SECONDS='+str(idle)+'\n');break
        rows=[]
        for i in range(offset,offset+count):
            asset_id=records[i]['asset_id'];path=output/(asset_id.replace(':','_')+'.json')
            if code!=0 or not path.exists() or path.stat().st_mtime_ns<started:
                rows.append(dict(asset_id=asset_id,status='worker_error_needs_review',exit_code=code,log=str(log)))
            else:
                result=json.loads(path.read_text());status=result['mechanism_probe_status']
                if not result.get('checks',{}).get('complete_probe') and status!='indeterminate_batch_numeric_errors':
                    status='indeterminate_batch_interrupted'
                rows.append(dict(asset_id=asset_id,status=status,result_path=str(path),log=str(log)))
        if count>1 and all(r['status'] in ('indeterminate_batch_numeric_errors','indeterminate_batch_interrupted','worker_error_needs_review') for r in rows):
            middle=count//2
            return run(offset,middle)+run(offset+middle,count-middle)
        if count>1:
            refined=[]
            for i,row in enumerate(rows,offset):
                if row['status'] in ('indeterminate_batch_numeric_errors','indeterminate_batch_interrupted','worker_error_needs_review'):refined.extend(run(i,1))
                else:refined.append(row)
            rows=refined
        return rows
    results=[];pending=[]
    for index,entry in enumerate(records):
        if not start_index<=index<end_index:continue
        path=output/(entry['asset_id'].replace(':','_')+'.json')
        reusable=False
        if args.resume and path.exists():
            result=json.loads(path.read_text());assembly=json.loads(Path(entry['result_path']).read_text())
            reusable=(result.get('probe_isolation_version')==4 and result.get('reference_protocol_version')==REFERENCE_PROTOCOL_VERSION
                and result.get('probe_coordinate_version')==1
                and result.get('environment_origin_m')==list(args.diagnostic_origin_translation_m if args.diagnostic_origin_translation_m is not None else args.environment_origin_m)
                and result.get('fixed_base_verified') and not result.get('diagnostic_frame_contacts_disabled')
                and Path(result.get('world_pose_trace',{}).get('path','__missing_world_poses__')).is_file()
                and mechanism_trace_is_numerically_valid(result.get('hinge_trace_rad',[]),result.get('handle_trace_rad',[]))
                and result.get('diagnostic_blocker_angle_deg') is None
                and result.get('handle_release_angle_deg') is None
                and result.get('contact_offset_override_m') is None
                and result.get('diagnostic_origin_translation_m')==args.diagnostic_origin_translation_m
                and (result.get('diagnostic_origin_spacing_m') is None if args.diagnostic_origin_translation_m is None else result.get('diagnostic_origin_spacing_m')==0.)
                and not result.get('sdf_collisions',False)
                and not result.get('external_forces_every_iteration_override',False)
                and result.get('solver_position_iterations',0)==0 and result.get('solver_velocity_iterations',0)==0
                and result.get('probe_frames')==args.probe_frames and result.get('probe_joint_limit_deg')==args.opening_angle_deg
                and result.get('scene_obstacles_included',False)==bool(args.include_source_scene)
                and result.get('hard_latch_limit',False)==args.hard_latch_limit
                and result.get('opening_torque_before_and_after_press_nm')==args.opening_torque_nm
                and result.get('probe_device')==args.device
                and result.get('checks',{}).get('complete_probe') and result.get('checks',{}).get('finite')
                and result.get('checks',{}).get('batch_numerically_valid_through_completion') is not False
                and result.get('mechanism_probe_status') in ('passed','failed_needs_assembly_review')
                and (args.stable_hold_termination or not result.get('completed_by_stable_hold',False))
                and result.get('generated_usd_sha256')==hashlib.sha256(Path(assembly['generated_usd']).read_bytes()).hexdigest())
            if reusable and args.include_source_scene:
                from gr00t.rl.simulator.isaacsim.scene_assets import resolved_vlnverse_scene_path
                structure=assembly['source_structure']
                source=Path(resolved_vlnverse_scene_path(structure.get('collision_scene_usd',structure['source_usd'])))
                context=result.get('scene_context',{})
                reusable=(context.get('representation')=='direct_corrected_original_scene_reference'
                    and context.get('path')==str(source)
                    and context.get('sha256')==hashlib.sha256(source.read_bytes()).hexdigest()
                    and all(Path(d['path']).is_file() and d['sha256']==hashlib.sha256(Path(d['path']).read_bytes()).hexdigest() for d in context.get('source_scene_dependencies',[])))
        if reusable:results.append(dict(asset_id=entry['asset_id'],status=result['mechanism_probe_status'],result_path=str(path),resumed=True))
        else:pending.append(index)
    tasks=[]
    for index in pending:
        if tasks and index==tasks[-1][0]+tasks[-1][1] and tasks[-1][1]<args.batch_size:tasks[-1]=(tasks[-1][0],tasks[-1][1]+1)
        else:tasks.append((index,1))
    def publish():
        counts={status:sum(r['status']==status for r in results) for status in sorted({r['status'] for r in results})}
        summary=dict(total_candidates=end_index-start_index,full_manifest_candidates=len(records),requested_index_range=[start_index,end_index],completed=len(results),counts=counts,results=sorted(results,key=lambda r:r['asset_id']),
            gate='source_handle_press_virtual_latch_release_and_native_hinge_motion',robot_workflow_changed=False,complete_objective=False,
            diagnostic_origin_translation_m=args.diagnostic_origin_translation_m,diagnostic_only=bool(data.get('diagnostic_only',False)) or args.diagnostic_origin_translation_m is not None,
            reference_protocol_version=REFERENCE_PROTOCOL_VERSION,fixed_base_required=True,environment_origin_m=list(args.environment_origin_m),scene_representation='direct_corrected_original_scene_reference' if args.include_source_scene else 'intrinsic_only',
            all_requested_probes_complete=len(results)==end_index-start_index,
            probe_frames=args.probe_frames,probe_joint_limit_deg=args.opening_angle_deg,scene_obstacles_included=bool(args.include_source_scene),opening_torque_nm=args.opening_torque_nm,device=args.device,stable_hold_termination=args.stable_hold_termination)
        destination=output/args.summary_name;temporary=destination.with_suffix('.tmp');temporary.write_text(json.dumps(summary,indent=2)+'\n');temporary.replace(destination)
        print('MECHANISM_PROGRESS',json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)
    publish()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run,i,count) for i,count in tasks]
        for job in as_completed(jobs):
            results.extend(job.result());publish()


if __name__=='__main__':main()
