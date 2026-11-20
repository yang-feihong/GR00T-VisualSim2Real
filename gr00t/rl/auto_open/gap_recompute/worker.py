"""One persistent GPU process; steals bounded spatial tasks across all references."""
from gr00t.rl.auto_open.gap_yaw_config import gap_ee_yaw_deg
import argparse
import importlib
import io
import json
from pathlib import Path
import socket
import sys
import threading
import time
import traceback
import urllib.request


class Superseded(Exception):pass


def request(url,path,data,headers=None):
    raw=data if isinstance(data,bytes)else json.dumps(data).encode()
    req=urllib.request.Request(url.rstrip('/')+path,raw,headers=headers or {},method='POST')
    with urllib.request.urlopen(req,timeout=90)as response:return json.load(response)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',required=True);p.add_argument('--builder-dir',type=Path,required=True)
    p.add_argument('--name');p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    import numpy as np
    import torch
    from gr00t.rl.auto_open import gap_stance_exists as lazy
    from gr00t.rl.auto_open.ee_frame_collision import CanonicalFrame
    from gr00t.rl.auto_open.gap_stance_reachability import fixed_height_depth_width_suffix
    sys.path.insert(0,str(args.builder_dir));builder=importlib.import_module('build_width_depth');base=builder.base
    config=json.load(urllib.request.urlopen(args.url.rstrip('/')+'/status',timeout=30))['config']
    if config.get('width_policy') == 'typical_offline_actual_runtime' and len(config['widths']) != 1:
        raise ValueError('Offline typical-width policy requires exactly one width')
    name=args.name or f'{socket.gethostname()}:{args.device}'
    if base.fingerprint()[0]!=config['fingerprint']:raise ValueError('Offline/runtime source mismatch before GPU work')
    torch.set_num_threads(2)
    if not args.device.startswith('cuda'):raise ValueError('Worker requires CUDA')
    torch.cuda.set_device(torch.device(args.device))
    refs=json.loads((base.HERE/'references.json').read_text());models={}
    points=np.stack(np.meshgrid(config['x'],config['y'],config['yaw'],indexing='ij'),-1).reshape(-1,3)
    angles=base.angle_axis(config.get('field_start_angles_deg', config['start_angles_deg']));start_index=np.searchsorted(angles,config['start_angles_deg'])
    limits=None;cancel=threading.Event();original_evaluate=base.evaluate
    def cancellable(*args,**kwargs):
        if cancel.is_set():raise Superseded()
        return original_evaluate(*args,**kwargs)
    base.evaluate=cancellable
    while True:
        if base.fingerprint()[0]!=config['fingerprint']:raise ValueError('Source changed between tasks')
        task=request(args.url,'/claim',dict(worker=name,fingerprint=config['fingerprint']))
        if task['state']=='complete':return
        if task['state']=='failed':raise RuntimeError('Queue contains failed tasks; inspect requests/status')
        if task['state']=='wait':time.sleep(2);continue
        cancel.clear();stop=threading.Event()
        def heartbeat():
            while not stop.wait(10):
                try:
                    if not request(args.url,'/heartbeat',dict(id=task['id'],token=task['token']))['active']:
                        cancel.set();return
                except Exception:
                    # Losing the lease must stop publication, not fabricate work.
                    cancel.set();return
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        try:
            begin,count=task['begin'],task['count'];batch=points[begin:begin+count]
            active=np.flatnonzero(task['evaluate']);reference=builder.reference_for_side(refs[task['reference']],('left_hinge','right_hinge')[task['side']])
            if len(active):
                key=tuple(reference['joint_names'])
                if key not in models:
                    model=base.RobotCollisionModel(reference['joint_names'],args.device)
                    clouds,parts=base.robot_geometry(model,args.device);models[key]=(model,clouds,parts)
                model,clouds,parts=models[key]
                if limits is None:limits=base.joint_limits()
                result=lazy.evaluate(base,reference,batch[active],angles,model,clouds,parts,limits,
                    config['heights'],config['widths'],config['depths'],CanonicalFrame(**config['frame']))
                record={}
                for k,v in result.items():
                    if k=='gripper_yaw_deg':record[k]=v.cpu().numpy();continue
                    full=np.full((count,*v.shape[1:]),-1 if 'selected_'in k or 'witness'in k else 0,dtype=v.cpu().numpy().dtype)
                    full[active]=v.cpu().numpy();record[k]=full
            else:
                shape=(count,len(config['widths']),len(config['heights']),len(config['depths']),len(angles))
                field=torch.zeros(shape,dtype=torch.bool)
                record={k:v.numpy()for k,v in fixed_height_depth_width_suffix(field).items()}
                record.update(angle_has_yaw=field.numpy(),angle_evaluated=field.numpy().copy(),
                    witness_yaw_index=np.full(shape,-1),body_clear_by_width=np.zeros(shape[:2],bool),gripper_yaw_deg=np.asarray(gap_ee_yaw_deg(reference['tangent_sign'])))
            evaluated=np.zeros(count,bool);evaluated[active]=True
            record.update(fingerprint=config['fingerprint'],side=task['side'],reference=task['reference'],
                point_offset=begin,points=batch,point_evaluated=evaluated,
                heights_m=np.array(config['heights']),widths_m=np.array(config['widths']),depths_m=np.array(config['depths']),
                angles_deg=angles,start_angles_deg=np.array(config['start_angles_deg']),start_angle_indices=start_index)
            from .conditions import condition_valid
            record['valid']=condition_valid(record,config)
            lazy.validate_certificates(record)
            if cancel.is_set():raise Superseded()
            if base.fingerprint()[0]!=config['fingerprint']:raise RuntimeError('Source changed before result publication')
            stream=io.BytesIO();np.savez_compressed(stream,**record)
            accepted=request(args.url,'/complete',stream.getvalue(),{'X-Task':str(task['id']),'X-Lease':task['token'],'X-Fingerprint':config['fingerprint']})
            print(json.dumps(dict(worker=name,task=task['id'],count=count,evaluated=len(active),**accepted)),flush=True)
        except Superseded:
            print(json.dumps(dict(worker=name,task=task['id'],state='superseded')),flush=True)
            try:request(args.url,'/fail',dict(id=task['id'],token=task['token'],error='lease cancelled'))
            except Exception:pass
        except Exception:
            request(args.url,'/fail',dict(id=task['id'],token=task['token'],error=traceback.format_exc()))
            raise
        finally:
            stop.set();thread.join(timeout=2)


if __name__=='__main__':main()
