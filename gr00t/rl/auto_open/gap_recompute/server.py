"""Central durable queue. Workers on every host use the same HTTP endpoint."""
import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sqlite3
import time
from .queue import Queue
from .conditions import condition_valid, accepted_result_fingerprints


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8879)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    config=json.loads(args.config.read_text())
    queue=Queue(args.output/'queue.sqlite',config)
    archive=args.output/'accepted';archive.mkdir(exist_ok=True)
    requests=args.output/'requests';requests.mkdir(exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,result,code=200):
            data=json.dumps(result).encode();self.send_response(code)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data)
        def do_GET(self):
            self.reply(dict(config=config,status=queue.status()))
        def do_POST(self):
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<128*1024*1024:raise ValueError('Invalid request size')
                raw=self.rfile.read(size)
                if self.path=='/complete':
                    import numpy as np
                    from gr00t.rl.auto_open.gap_stance_exists import validate_certificates
                    task=int(self.headers['X-Task']);token=self.headers['X-Lease']
                    if self.headers['X-Fingerprint'] not in accepted_result_fingerprints(config):raise ValueError('Source mismatch')
                    row=queue.db.execute("SELECT side,ref,begin,count FROM tasks WHERE id=? AND token=? AND state='running'",(task,token)).fetchone()
                    if row is None:self.reply(dict(accepted=False));return
                    with np.load(io.BytesIO(raw),allow_pickle=False)as z:d={k:z[k].copy()for k in z.files}
                    side,ref,begin,count=row
                    if (str(d['fingerprint'])!=self.headers['X-Fingerprint']or int(d['reference'])!=ref
                            or int(d['side'])!=side or int(d['point_offset'])!=begin
                            or len(d['points'])!=count):raise ValueError('Result ownership/source mismatch')
                    expected=np.stack(np.meshgrid(*[config[k]for k in ('x','y','yaw')],indexing='ij'),-1).reshape(-1,3)[begin:begin+count]
                    if not np.array_equal(d['points'],expected):raise ValueError('Result grid mismatch')
                    if not np.array_equal(d['start_angles_deg'],config['start_angles_deg']):raise ValueError('Angle conditions mismatch')
                    validate_certificates(d)
                    valid=condition_valid(d,config)
                    if not np.array_equal(valid,d['valid']):raise ValueError('Invalid start views')
                    path=archive/f'task_{task:06d}_{token}.npz'
                    temporary=path.with_suffix('.tmp');temporary.write_bytes(raw);temporary.replace(path)
                    accepted=queue.complete(task,token,valid.tolist(),d['point_evaluated'].tolist(),str(path))
                    if not accepted:path.unlink(missing_ok=True)
                    else:
                        status=queue.status();temp=args.output/'status.tmp.json'
                        temp.write_text(json.dumps(dict(updated_at=time.time(),**status),indent=2));temp.replace(args.output/'status.json')
                    self.reply(dict(accepted=accepted));return
                data=json.loads(raw)
                if self.path=='/claim':self.reply(queue.claim(data['worker'],data['fingerprint']))
                elif self.path=='/heartbeat':self.reply(dict(active=queue.heartbeat(data['id'],data['token'])))
                elif self.path=='/fail':
                    with queue.transaction():
                        queue.db.execute("UPDATE tasks SET deadline=0 WHERE id=? AND token=? AND state='running'",(data['id'],data['token']))
                    (requests/f"task_{int(data['id'])}_{time.time_ns()}.json").write_text(json.dumps(data))
                    self.reply(dict(recorded=True))
                else:self.reply(dict(error='Unknown endpoint'),404)
            except (ValueError,KeyError,sqlite3.IntegrityError)as exc:self.reply(dict(error=str(exc)),400)
            except Exception as exc:
                import traceback;traceback.print_exc();self.reply(dict(error=str(exc)),500)
    print(json.dumps(dict(listen=[args.host,args.port],status=queue.status())),flush=True)
    class QueueHTTPServer(HTTPServer):
        request_queue_size=128
    QueueHTTPServer((args.host,args.port),Handler).serve_forever()


if __name__=='__main__':main()
