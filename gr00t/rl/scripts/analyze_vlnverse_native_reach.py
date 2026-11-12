"""Re-solve recorded native pregrasp poses at alternate base distances offline."""
import argparse
import json
from pathlib import Path


def main():
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
    from legged_gym.utils.ee_steady_inverse_gpu import batched_steady_ee_inverse_no_gravity
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--doorway_id',default='kujiale_0005:door_001')
    parser.add_argument('--offset_start',type=float,default=0.)
    parser.add_argument('--offset_stop',type=float,default=.35)
    parser.add_argument('--offset_count',type=int,default=8)
    parser.add_argument('--iterations',type=int,default=40)
    args=parser.parse_args()
    candidates=json.loads(args.probe.read_text())['seeds'][0]['candidates']
    table=pq.read_table(args.audit);audit=table.slice(table.num_rows-1,1).to_pylist()[0]
    config=next(r for r in json.loads(Path('gr00t/rl/config/vlnverse/doorways.json').read_text())['doorways'] if r['id']==args.doorway_id)
    x,y,z,w=audit['root_quaternion_xyzw']
    heading=np.array([1-2*(y*y+z*z),2*(w*z+x*y)])
    direction=float(np.sign(heading@np.asarray(config['normal_xy'])))
    if not direction:raise ValueError('recorded_base_heading_is_not_toward_a_door_side')
    toward=direction*np.array([*config['normal_xy'],0.])
    device=args.device
    positions=torch.tensor([p for c in candidates for p in c['desired_positions_world']],device=device)
    orientations=torch.tensor([p for c in candidates for p in c['desired_orientations_world_wxyz']],device=device)
    counts=[len(c['desired_positions_world']) for c in candidates]
    offsets=torch.linspace(args.offset_start,args.offset_stop,args.offset_count,device=device)
    base=torch.tensor(audit['root_position_world'],device=device)
    roots=base+offsets[:,None]*torch.tensor(toward,device=device,dtype=base.dtype)
    count=len(positions)
    position=positions.repeat(len(offsets),1);orientation=orientations.repeat(len(offsets),1)
    root=roots.repeat_interleave(count,0)
    quat=torch.tensor(audit['root_quaternion_xyzw'],device=device).expand(len(root),-1).contiguous()
    arm=torch.tensor(audit['arm_joint_position'],device=device).expand(len(root),-1).contiguous()
    lowlevel=Path(__file__).resolve().parents[1]/'third_party/visual_wholebody_lowlevel'
    limits=torch.tensor(np.array(read_arm_joint_limits(lowlevel/'resources/robots/b2z1/urdf/b2z1.urdf'),copy=True),device=device,dtype=arm.dtype)
    result=batched_steady_ee_inverse_no_gravity(position,orientation,base_position_world=root,
        base_orientation_world_xyzw=quat,initial_arm_joint_positions=arm,joint_limits=limits,
        iterations_per_waypoint=args.iterations)
    p=result.position_error.norm(dim=-1).reshape(len(offsets),count)
    q=result.orientation_error.norm(dim=-1).reshape(len(offsets),count)
    rows=[]
    for i,offset in enumerate(offsets.cpu().tolist()):
        start=0;values=[]
        for c,n in zip(candidates,counts):
            pp=p[i,start:start+n];qq=q[i,start:start+n];valid=(pp<=.004)&(qq<=1e-4)&torch.isfinite(pp)&torch.isfinite(qq)
            values.append(dict(pitch_deg=c['pitch_deg'],sample_count=n,failed_samples=int((~valid).sum()),
                max_position_error_m=float(pp.max()),max_orientation_error=float(qq.max())))
            start+=n
        rows.append(dict(base_move_toward_door_m=offset,candidates=values,all_path_feasible=any(v['failed_samples']==0 for v in values)))
    output=dict(source_probe=str(args.probe),source_audit=str(args.audit),base_pose=audit['root_position_world']+audit['root_quaternion_xyzw'],
        original_arm_joint_position=audit['arm_joint_position'],toward_door_world=toward.tolist(),
        geometry_and_targets_unchanged=True,room_and_robot_collision_checked=False,
        position_tolerance_m=.004,orientation_tolerance=1e-4,iterations_per_waypoint=args.iterations,offsets=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps([dict(offset=r['base_move_toward_door_m'],feasible=r['all_path_feasible'],failed=[v['failed_samples'] for v in r['candidates']]) for r in rows],indent=2))


if __name__=='__main__':main()
