"""Render source CAD and measured robot collider bounds at a wrist contact."""
import json
from pathlib import Path


def main():
    import numpy as np
    import torch
    import pyarrow.parquet as pq
    from pxr import Usd,UsdGeom
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from gr00t.rl.data_collection.auto_open_standard import B2_JOINT_NAMES,ARM_JOINT_NAMES
    from gr00t.rl.envs.door.reset_sampling import RobotResetGeometry
    from gr00t.rl.vlnverse_doors.native_approach import robot_corners
    from gr00t.rl.vlnverse_doors.catalog import mesh_triangles
    base=Path('datasets/auto_open/canonical/auto_open_v1_seeds1700-1700_canonical_no_camera_20261109T124909/shards/episode-seed1700/quarantine')
    contacts=pq.read_table(base/'raw_contacts/chunk-000/episode_000000.parquet').to_pylist()
    contact=max((c for c in contacts if '/Robot/link06' in c['body_a_path'] and '/door_right/' in c['body_b_path']),key=lambda c:c['max_contact_force'])
    rows=pq.read_table(base/'raw_audit/chunk-000/episode_000000.parquet').to_pylist()
    row=next(r for r in rows if r['frame_index']==contact['frame_index'])
    names=list(B2_JOINT_NAMES)+list(ARM_JOINT_NAMES)+['jointGripper']
    geometry=RobotResetGeometry(names,'cpu')
    grip=row['gripper_feedback'];grip=grip[0] if isinstance(grip,list) else grip
    joints=torch.tensor([row['b2_joint_position']+row['arm_joint_position']+[grip]])
    corners=robot_corners(geometry,joints,torch.tensor([row['root_position_world']]),torch.tensor([row['root_quaternion_xyzw']]))[0].numpy()
    binding=json.loads(Path('gr00t/rl/config/vlnverse/native_bindings.json').read_text())['bindings'][0]
    manifest=Path('datasets/auto_open/vlnverse/source_geometry_v1/kujiale_0005/manifest.json')
    record=next(r for r in json.loads(manifest.read_text())['assets'] if r['asset_id']==binding['asset_id'])
    door=Usd.Stage.Open(record['geometry_usd']);cache=UsdGeom.XformCache()
    hinge=np.asarray(record['hinge_markers'][0]['world_position_m']);pivot=np.asarray(binding['handle_pivot_world_m'])
    turn=Rotation.from_rotvec([0.,0.,row['door_hinge_position']]).as_matrix()
    press=Rotation.from_rotvec(np.asarray(binding['handle_axis_world'])*row['handle_position']).as_matrix()
    handle=set(binding['handle_mesh_source_prims']);meshes=[]
    for mesh in record['meshes']:
        triangles=mesh_triangles(door.GetPrimAtPath(mesh['destination_prim']),cache)
        if mesh['source_prim'] in handle:
            triangles=(triangles-pivot)@press.T+pivot;color='#ef8a13';label='Original lever'
        elif mesh['role']=='stationary_frame':color='#888888';label='Original frame'
        else:color='#bb4d82';label='Original panel / backplate'
        if mesh['role']!='stationary_frame':triangles=(triangles-hinge)@turn.T+hinge
        meshes.append((triangles,color,label))
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    contact_point=np.asarray(contact['contact_point_world'])
    for ax,dims,title in zip(axes,[(0,1),(1,2)],['Top view: original world X/Y','Side view: original world Y/Z']):
        seen=set()
        for triangles,color,label in meshes:
            projected=triangles[:,:,dims]
            low=contact_point[list(dims)]-.17;high=contact_point[list(dims)]+.17
            mask=(projected.max(1)>=low).all(1)&(projected.min(1)<=high).all(1)
            ax.add_collection(PolyCollection(projected[mask],facecolors=color,edgecolors=color,linewidths=.15,alpha=.18,label=label if label not in seen else None));seen.add(label)
        for index,body in enumerate(geometry.body_indices.tolist()):
            name=geometry.names[body]
            if not (name=='link06' or name.startswith('gripper')):continue
            points=corners[index][:,dims]
            polygon=points[ConvexHull(points).vertices]
            color='#176baf' if name=='link06' else '#22a49a'
            ax.fill(*polygon.T,color=color,alpha=.25)
            ax.plot(*np.vstack([polygon,polygon[0]]).T,color=color,lw=1.5,label=name+' collider OBB' if name not in seen else None);seen.add(name)
        ax.plot(*contact_point[list(dims)],'rx',ms=10,mew=2,label='Measured contact point')
        ee=np.asarray(row['ee_pose_world_xyzw'][:3]);target=np.asarray(row['ee_goal_cart_world'])
        ax.plot(*ee[list(dims)],'ko',ms=4,label='Measured EE position')
        ax.plot(*target[list(dims)],'k+',ms=9,label='Commanded EE position')
        ax.set_xlim(*(contact_point[dims[0]]+np.array([-.15,.15])))
        ax.set_ylim(*(contact_point[dims[1]]+np.array([-.15,.15])))
        ax.set_aspect('equal');ax.grid(alpha=.25);ax.set_title(title)
        ax.set_xlabel('World '+('X','Y','Z')[dims[0]]+' (m)');ax.set_ylabel('World '+('X','Y','Z')[dims[1]]+' (m)')
    axes[1].legend(loc='upper left',fontsize=7)
    fig.suptitle(f"kujiale_0005 original CAD, seed1700 frame{row['frame_index']}: wrist contact {contact['max_contact_force']:.1f} N")
    fig.text(.03,.02,'Door: actual source mesh triangles at measured hinge/handle angles. Robot: production per-collider OBBs from measured root and joints.\nOBBs are conservative bounds; contact marker and force come from the recorded physics contact table.',fontsize=9)
    fig.subplots_adjust(bottom=.16,wspace=.25)
    output=Path('datasets/auto_open/vlnverse/native_articulation');output.mkdir(exist_ok=True)
    fig.savefig(output/'native_wrist_backplate_contact.png',dpi=170)
    fig.savefig(output/'native_wrist_backplate_contact.pdf')
    (output/'native_wrist_contact_evidence.json').write_text(json.dumps(dict(contact=contact,audit_frame=row['frame_index'],source_dataset=str(base.parent)),indent=2)+'\n')
    print(output/'native_wrist_backplate_contact.png')


if __name__=='__main__':main()
