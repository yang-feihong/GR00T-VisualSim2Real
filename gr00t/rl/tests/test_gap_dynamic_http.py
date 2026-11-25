"""32 concurrent clients exercise the actual HTTP result/lease boundary."""
import concurrent.futures
import io
import json
import socket
import subprocess
import sys
import time
import urllib.request
import numpy as np
import pytest


@pytest.mark.parametrize('compatible',[False,True])
def test_32_clients_claim_upload_and_complete_without_duplicate_observations(tmp_path,compatible):
    config=dict(fingerprint='http-smoke',points=40,references=2,required=2,starts=1,
        start_angles_deg=[5.],x=[.45,.50],y=[.3,.35],yaw=list(range(-180,-130,5)),
        condition_type='free_jamb_clearance_m',condition_clearance_m=[.08],
        condition_start_angles_deg=[[5.]],measurement_height_m=1.,field_start_angles_deg=[5.],widths=[.9],heights=[1.],depths=[.04],
        chunk=1,tail_chunk=1,workers=32,lease_s=120,tail_after_s=30,max_attempts=3)
    if compatible:config['compatible_result_fingerprints']=['previous']
    (tmp_path/'config.json').write_text(json.dumps(config))
    with socket.socket()as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    def post(path,data,headers=None):
        raw=data if isinstance(data,bytes)else json.dumps(data).encode()
        with urllib.request.urlopen(urllib.request.Request(url+path,raw,headers or {}),timeout=60)as r:return json.load(r)
    with (tmp_path/'server.log').open('w')as log:
        server=subprocess.Popen([sys.executable,'-m','gr00t.rl.auto_open.gap_recompute.server',
            '--config',str(tmp_path/'config.json'),'--output',str(tmp_path),'--port',str(port)],stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(100):
                try:urllib.request.urlopen(url+'/status',timeout=1).close();break
                except OSError:time.sleep(.1)
            else:raise AssertionError('Server not ready')
            if compatible:assert post('/claim',dict(worker='retired',fingerprint='previous'))==dict(state='complete')
            points=np.stack(np.meshgrid(config['x'],config['y'],config['yaw'],indexing='ij'),-1).reshape(-1,3)
            def worker(index):
                accepted=[]
                while True:
                    task=post('/claim',dict(worker=f'worker{index}',fingerprint='http-smoke'))
                    if task['state']=='complete':return accepted
                    if task['state']=='wait':time.sleep(.01);continue
                    assert task['state']=='task'
                    n=task['count'];shape=(n,1,1,1,2)
                    source='previous' if compatible and index%2 else 'http-smoke'
                    d=dict(fingerprint=source,reference=task['reference'],side=task['side'],
                        point_offset=task['begin'],points=points[task['begin']:task['begin']+n],
                        start_angles_deg=[5.],start_angle_indices=[0],point_evaluated=np.ones(n,bool),
                        widths_m=np.array([.9]),angles_deg=np.array([5.,30.]),
                        angle_has_yaw=np.ones(shape,bool),angle_evaluated=np.ones(shape,bool),
                        witness_yaw_index=np.zeros(shape,dtype=np.int64),body_clear_by_width=np.ones((n,1),bool),
                        valid_by_start_angle=np.ones((n,2),bool),valid=np.ones((n,1),bool))
                    stream=io.BytesIO();np.savez_compressed(stream,**d)
                    response=post('/complete',stream.getvalue(),{'X-Task':str(task['id']),'X-Lease':task['token'],'X-Fingerprint':source})
                    assert response['accepted'];accepted.append(task['id'])
            with concurrent.futures.ThreadPoolExecutor(max_workers=32)as pool:
                accepted=[t for tasks in pool.map(worker,range(32))for t in tasks]
            assert len(accepted)==len(set(accepted))==160
            status=json.load(urllib.request.urlopen(url+'/status'))['status']
            assert status['points_decided']==40 and status['qualified']==[40]
            assert status['tasks']==dict(done=160)
        finally:server.terminate();server.wait(timeout=10)
