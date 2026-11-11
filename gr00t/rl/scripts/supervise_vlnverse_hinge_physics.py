"""Isolated physics workers prevent one unstable source door poisoning later batches."""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse/batch_hinge_probes'))
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--batch_size',type=int,default=8)
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    source=json.loads((args.root/'summary.json').read_text())
    records=[r for r in source['results'] if r['status']=='generated_unlatched_hinge_probe']
    if args.limit:records=records[:args.limit]
    output=args.root/'physics';output.mkdir(exist_ok=True);logs=output/'worker_logs';logs.mkdir(exist_ok=True)
    def run(offset,count):
        started_ns=time.time_ns()
        command=['/workspace/isaaclab/_isaac_sim/python.sh','-m','gr00t.rl.scripts.batch_validate_vlnverse_hinges',
            '--headless','--device','cpu','--output_dir',str(output),'--root',str(args.root),
            '--offset',str(offset),'--limit',str(count),'--batch_size',str(count),'--exit_after_save']
        log=logs/('batch_%05d_%02d.log'%(offset,count))
        with log.open('w') as stream:
            process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
            (logs/('batch_%05d_%02d.pid.json'%(offset,count))).write_text(json.dumps(dict(pid=process.pid,command=command,log=str(log)),indent=2)+'\n')
            code=process.wait()
        rows=[]
        for i in range(offset,offset+count):
            asset_id=records[i]['asset_id'];path=output/(asset_id.replace(':','_')+'.json')
            if code!=0 or not path.exists() or path.stat().st_mtime_ns<started_ns:
                rows.append(dict(asset_id=asset_id,status='worker_error_needs_review',exit_code=code,log=str(log)))
            else:
                result=json.loads(path.read_text());rows.append(dict(asset_id=asset_id,status=result['hinge_motion_probe_status'],result_path=str(path),log=str(log)))
        # A real nonfinite state triggers independent retries, not a timeout.
        # Successful finite peers are not claimed before this isolation check.
        if count>1 and any(r['status']=='indeterminate_batch_numeric_errors' for r in rows):
            rows=[]
            for i in range(offset,offset+count):rows.extend(run(i,1))
        return rows
    results=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run,i,min(args.batch_size,len(records)-i)) for i in range(0,len(records),args.batch_size)]
        for job in as_completed(jobs):
            results.extend(job.result())
            counts={status:sum(r['status']==status for r in results) for status in sorted({r['status'] for r in results})}
            summary=dict(total_candidates=len(records),completed=len(results),counts=counts,results=results,
                gate='isolated_unlocked_native_hinge_six_degree_motion',handle_latch_tested=False,
                robot_workflow_changed=False,complete_adaptation_verified=False)
            (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
            print('PHYSICS_PROGRESS',json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)


if __name__=='__main__':main()
