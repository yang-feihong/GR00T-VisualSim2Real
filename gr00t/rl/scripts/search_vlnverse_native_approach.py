"""Search collision-checked arm-fold and base-advance hypotheses offline."""
import argparse,json,math
from pathlib import Path


def main():
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from pxr import Usd,UsdGeom
    from gr00t.rl.data_collection.auto_open_standard import B2_JOINT_NAMES,ARM_JOINT_NAMES
    from gr00t.rl.envs.door.reset_sampling import RobotResetGeometry
    from gr00t.rl.vlnverse_doors.native_approach import route_clear
    from gr00t.rl.vlnverse_doors.room_geometry import RoomGeometry,room_triangles
    from gr00t.rl.vlnverse_doors.catalog import mesh_triangles
    from gr00t.rl.vlnverse_doors.runtime import resolve_records
    from gr00t.rl.auto_open.arm_model import read_arm_joint_limits
    from legged_gym.utils.ee_steady_inverse_gpu import batched_steady_ee_inverse_no_gravity
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,required=True);parser.add_argument('--probe',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--doorway_id',default='kujiale_0005:door_001')
    args=parser.parse_args();device=args.device
    table=pq.read_table(args.audit);row=table.slice(table.num_rows-1,1).to_pylist()[0]
    record=next(r for r in json.loads(Path('gr00t/rl/config/vlnverse/doorways.json').read_text())['doorways'] if r['id']==args.doorway_id)
    record=resolve_records([record])[0]
    checkpoint_path=Path('datasets/auto_open/vlnverse/source_geometry_v1')/record['scene_id']/'manifest.json'
    checkpoint=next(r for r in json.loads(checkpoint_path.read_text())['assets'] if r['source_prim']==record['source_prim'])
    source=Usd.Stage.Open(checkpoint['geometry_usd']);cache=UsdGeom.XformCache()
    door_triangles=np.concatenate([mesh_triangles(source.GetPrimAtPath(m['destination_prim']),cache) for m in checkpoint['meshes']])
    scene=RoomGeometry(np.concatenate([room_triangles(record),door_triangles]),device)
    joint_names=list(B2_JOINT_NAMES)+list(ARM_JOINT_NAMES)+['jointGripper']
    geometry=RobotResetGeometry(joint_names,device)
    grip=row['gripper_feedback'];grip=grip[0] if isinstance(grip,list) else grip
    initial=torch.tensor(row['b2_joint_position']+row['arm_joint_position']+[grip],device=device)
    root=torch.tensor(row['root_position_world'],device=device);quat=torch.tensor(row['root_quaternion_xyzw'],device=device)
    qx,qy,qz,qw=quat.cpu().tolist();heading=np.array([1-2*(qy*qy+qz*qz),2*(qw*qz+qx*qy)])
    toward=float(np.sign(heading@record['normal_xy']))*np.array([*record['normal_xy'],0.])
    toward=torch.tensor(toward,device=device,dtype=root.dtype)
    grid=torch.tensor([[q2,q3,q4] for q2 in (.6,.9,1.2,1.5,1.8,2.1,2.4,2.7)
        for q3 in (-1.4,-1.8,-2.2,-2.6) for q4 in (-1.4,-.9,-.4,.1,.6,1.1)],device=device)
    prepared=initial.repeat(len(grid),1);prepared[:,13:16]=grid
    fractions=torch.linspace(0,1,97,device=device)
    # A fold must be clear at the actual arrived pose before the base advances.
    fold_ok=[]
    for begin in range(0,len(grid),16):
        end=prepared[begin:begin+16]
        joints=initial[None,None]+fractions[None,:,None]*(end[:,None]-initial[None,None])
        flat=joints.flatten(0,1)
        valid=route_clear(geometry,scene,flat,root.expand(len(flat),-1),quat.expand(len(flat),-1))
        fold_ok.extend(valid.reshape(len(end),-1).all(-1).cpu().tolist())
    ids=torch.tensor(fold_ok,device=device).nonzero().flatten();summaries=[]
    targets=json.loads(args.probe.read_text())['seeds'][0]['candidates']
    limits=read_arm_joint_limits(Path('gr00t/rl/third_party/visual_wholebody_lowlevel/resources/robots/b2z1/urdf/b2z1.urdf'))
    limits=torch.tensor(np.array(limits,copy=True),device=device,dtype=root.dtype)
    for offset in (.24,.25,.26,.27,.28,.29,.30):
        route_ids=[]
        for begin in range(0,len(ids),16):
            selected=ids[begin:begin+16];count=len(selected)
            joints=prepared[selected,None].expand(-1,len(fractions),-1).flatten(0,1)
            roots=(root[None,None]+fractions[None,:,None]*offset*toward).expand(count,-1,-1).flatten(0,1)
            valid=route_clear(geometry,scene,joints,roots,quat.expand(len(roots),-1))
            route_ids.extend(selected[valid.reshape(count,-1).all(-1)].cpu().tolist())
        feasible=[]
        for candidate_index,candidate in enumerate(targets):
            if not route_ids:break
            p=torch.tensor(candidate['desired_positions_world'],device=device);q=torch.tensor(candidate['desired_orientations_world_wxyz'],device=device)
            count=len(p);selected=torch.tensor(route_ids,device=device)
            result=batched_steady_ee_inverse_no_gravity(p.repeat(len(selected),1),q.repeat(len(selected),1),
                base_position_world=(root+offset*toward).expand(len(selected)*count,-1),
                base_orientation_world_xyzw=quat.expand(len(selected)*count,-1),
                initial_arm_joint_positions=prepared[selected,12:18].repeat_interleave(count,0),joint_limits=limits)
            valid=(result.position_error.norm(dim=-1)<=.004)&(result.orientation_error.norm(dim=-1)<=1e-4)
            for index in selected[valid.reshape(len(selected),count).all(-1)].cpu().tolist():
                feasible.append(dict(posture_index=index,arm_joint_position=prepared[index,12:18].cpu().tolist(),pitch_index=candidate_index,pitch_deg=candidate['pitch_deg']))
        summaries.append(dict(base_advance_m=offset,route_clear_postures=len(route_ids),ik_and_approach_clear=feasible))
        print('ADVANCE',offset,'fold_clear',len(ids),'route_clear',len(route_ids),'complete_pose_families',len(feasible),flush=True)
    output=dict(doorway_id=args.doorway_id,source_audit=str(args.audit),fold_postures_tested=len(grid),fold_clear_postures=len(ids),
        route_samples=97,position_tolerance_m=.004,orientation_tolerance=1e-4,
        source_geometry_changed=False,approach_self_and_environment_collision_checked=True,
        manipulation_sweep_collision_checked=False,offsets=summaries)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':main()
