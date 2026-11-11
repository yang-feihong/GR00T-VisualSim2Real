"""Shard identical asset physics probes across explicitly allocated GPUs."""
import argparse,json,os,subprocess,time
from pathlib import Path
from collections import Counter
from gr00t.rl.vlnverse_doors.probe_validity import REFERENCE_PROTOCOL_VERSION


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--include-source-scene',action='store_true');p.add_argument('--environment-origin-m',type=float,nargs=3,default=(0.,0.,0.))
    p.add_argument('--physics-output',type=Path,required=True);p.add_argument('--gpus',nargs='+',type=int,required=True)
    p.add_argument('--workers-per-gpu',type=int,default=3);p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--diagnostic-origin-translation-m',type=float,nargs=3)
    a=p.parse_args();assert len(a.gpus)==len(set(a.gpus));a.physics_output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((a.root/'summary.json').read_text());records=[r for r in manifest['results'] if r['status']=='articulation_candidate_generated'];total=len(records);jobs=[]
    for index,gpu in enumerate(a.gpus):
        start=total*index//len(a.gpus);end=total*(index+1)//len(a.gpus);name=f'summary_gpu_{gpu}.json';log=a.physics_output/f'supervisor_gpu_{gpu}.log';summary=a.physics_output/name
        command=['/workspace/isaaclab/_isaac_sim/python.sh','-m','gr00t.rl.scripts.supervise_vlnverse_mechanism_physics','--root',str(a.root),'--physics-output',str(a.physics_output),'--workers',str(a.workers_per_gpu),'--batch_size',str(a.batch_size),'--device','cuda:0','--probe-frames','3000','--opening-angle-deg','90','--worker-timeout-s','300','--resume','--start-index',str(start),'--end-index',str(end),'--summary-name',name]
        if a.include_source_scene:command+=['--include-source-scene']
        command+=['--environment-origin-m',*map(str,a.environment_origin_m)]
        if a.diagnostic_origin_translation_m is not None:command+=['--diagnostic-origin-translation-m',*map(str,a.diagnostic_origin_translation_m)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu));stream=log.open('w');started=time.time_ns();process=subprocess.Popen(command,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append(dict(gpu=gpu,start=start,end=end,path=summary,log=log,stream=stream,process=process,started_ns=started,command=command))
    (a.physics_output/'multigpu_processes.json').write_text(json.dumps([dict(gpu=j['gpu'],pid=j['process'].pid,range=[j['start'],j['end']],command=j['command'],log=str(j['log'])) for j in jobs],indent=2)+'\n')
    previous=-1
    while True:
        results={}
        for j in jobs:
            if not j['path'].exists() or j['path'].stat().st_mtime_ns<j['started_ns']:continue
            try:shard=json.loads(j['path'].read_text())
            except json.JSONDecodeError:continue
            assert shard['requested_index_range']==[j['start'],j['end']]
            allowed={r['asset_id'] for r in records[j['start']:j['end']]}
            for row in shard['results']:
                assert row['asset_id'] in allowed and row['asset_id'] not in results
                results[row['asset_id']]=row
        finished=all(j['process'].poll() is not None for j in jobs)
        if len(results)!=previous or finished:
            data=dict(total_candidates=total,completed=len(results),counts=dict(Counter(r['status'] for r in results.values())),all_requested_probes_complete=len(results)==total,complete_objective=False,reference_protocol_version=REFERENCE_PROTOCOL_VERSION,fixed_base_required=True,scene_obstacles_included=a.include_source_scene,scene_representation='direct_corrected_original_scene_reference' if a.include_source_scene else 'intrinsic_only',environment_origin_m=list(a.environment_origin_m),device='cuda:0',allocated_physical_gpus=a.gpus,probe_frames=3000,probe_joint_limit_deg=90.,opening_torque_nm=2.,stable_hold_termination=False,robot_workflow_changed=False,results=sorted(results.values(),key=lambda r:r['asset_id']),shards=[dict(gpu=j['gpu'],range=[j['start'],j['end']],exit_code=j['process'].poll()) for j in jobs])
            data.update(diagnostic_origin_translation_m=a.diagnostic_origin_translation_m,diagnostic_only=bool(manifest.get('diagnostic_only',False)) or a.diagnostic_origin_translation_m is not None)
            dest=a.physics_output/'summary.json';temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(dest)
            print('MULTI_GPU_PROGRESS',json.dumps({k:v for k,v in data.items() if k not in ('results','shards')}),flush=True);previous=len(results)
        if finished:
            for j in jobs:j['stream'].close()
            if any(j['process'].returncode for j in jobs) or len(results)!=total:raise RuntimeError('one_or_more_physics_shards_incomplete')
            break
        time.sleep(5.)


if __name__=='__main__':main()
