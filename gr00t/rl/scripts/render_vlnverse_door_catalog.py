"""Export measured doorway tables and geometry pages outside the checkout."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from gr00t.rl.vlnverse_doors.catalog import CollisionGrid


def main():
    p=argparse.ArgumentParser();p.add_argument('--catalog',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    data=json.loads(args.catalog.read_text())
    from gr00t.rl.vlnverse_doors.runtime import resolve_records
    records=resolve_records(data['doorways'])
    with (out/'doorways.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['id','scene','source_prim','width_m','height_m','hinge_x','hinge_y','yaw_deg','hinge_local_side','opening_io','world_z_opening_sign','maximum_deg','goal_deg','negative_z_limit_deg','positive_z_limit_deg','positive_side_spawns','negative_side_spawns'])
        for r in records:w.writerow([r['id'],r['scene_id'],r['source_prim'],r['door_width_m'],r['door_height_m'],*r['hinge_position'][:2],math.degrees(r['yaw_rad']),r['hinge_side'],r['door_open_io'],r['opening_world_z_sign'],r['max_open_angle_deg'],r['goal_open_angle_deg'],r['sweep_limits_deg']['-1'],r['sweep_limits_deg']['1'],len(r['spawn_poses_scene_xy_yaw']['1']),len(r['spawn_poses_scene_xy_yaw']['-1'])])
    with PdfPages(out/'doorway_geometry.pdf') as pdf:
        for r in records:
            grid=CollisionGrid.load(r['collision_grid']);center=np.array(r['center'])[:2];hinge=np.array(r['hinge_position'])[:2]
            fig,axes=plt.subplots(1,2,figsize=(14,8));fig.subplots_adjust(top=.82,bottom=.14,wspace=.18)
            for i,ax in enumerate(axes):
                upper=grid.lower+np.array(grid.occupied.shape[::-1])*grid.resolution
                ax.imshow(grid.occupied,origin='lower',extent=[grid.lower[0],upper[0],grid.lower[1],upper[1]],cmap='Greys',vmin=0,vmax=2,interpolation='nearest')
                for room in r['rooms']:
                    v=np.array(room['polygon']);ax.plot(*np.vstack([v,v[0]]).T,color='#2274ab',lw=.5,alpha=.5)
                original=np.array(r['panel_corners_xy'])
                for angle,color in [(0.,'#222222'),(r['goal_open_angle_deg'],'#00863d'),(r['max_open_angle_deg'],'#db3333')]:
                    a=math.radians(angle*r['opening_world_z_sign']);rot=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
                    v=(original-hinge)@rot.T+hinge;ax.plot(*np.vstack([v,v[0]]).T,color=color,lw=1.3,label=f'{angle:.0f} deg')
                normal=np.array(r['normal_xy']);tangent=np.array(r['tangent_xy'])
                free=1 if r['hinge_side']=='left' else -1
                handle_center=hinge+free*(r['door_width_m']-.185)*tangent
                handle_center+=normal*np.dot(center-hinge,normal)
                from gr00t.rl.vlnverse_doors.catalog import rectangle
                handle=rectangle(handle_center,normal,tangent,.12,.12)
                angle=math.radians(r['max_open_angle_deg']*r['opening_world_z_sign'])
                rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
                handle=(handle-hinge)@rotation.T+hinge
                ax.plot(*np.vstack([handle,handle[0]]).T,'--',color='#8829b2',lw=1.,label='Random lever envelope at limit')
                ax.plot(*hinge,'o',color='#d80080',ms=5,label='Measured hinge line')
                for side,color in [('1','#176fbd'),('-1','#dc8500')]:
                    v=np.array(r['spawn_poses_scene_xy_yaw'][side]);ax.scatter(v[:,0],v[:,1],s=7,color=color,alpha=.65,label=f'Local side {side} spawn bank')
                ax.set_aspect('equal');ax.set(xlabel='Original scene X (m)',ylabel='Original scene Y (m)');ax.grid(alpha=.2)
                if i==0:ax.set(xlim=(center[0]-2.7,center[0]+2.7),ylim=(center[1]-2.7,center[1]+2.7));ax.set_title('Doorway detail')
                else:ax.set_title('Original room layout');ax.legend(fontsize=7,loc='best')
            fig.suptitle(r['id'],fontsize=18)
            fig.text(.5,.89,f"W={r['door_width_m']:.3f} m | H={r['door_height_m']:.3f} m | yaw={math.degrees(r['yaw_rad']):.2f} deg | hinge={r['hinge_side']} | opens={r['door_open_io']} | max={r['max_open_angle_deg']:.0f} deg",ha='center',fontsize=11)
            fig.text(.05,.035,'Gray: static collision projection for robot routing (Z=0.08..1.60 m); blue lines: room metadata.\nMaximum opening: leaf sweep AND 3D randomized lever envelope sweep; 1-degree sampling.\nDirection comes from hinge-marker / source geometry; no authored physical joint limits exist.\nSpawn banks pass connected-side / corridor checks; full robot collider checks are repeated at runtime.',fontsize=9)
            pdf.savefig(fig,dpi=140);fig.savefig(out/(r['id'].replace(':','_')+'.png'),dpi=120);plt.close(fig)
    print(out/'doorway_geometry.pdf')

if __name__=='__main__':main()
