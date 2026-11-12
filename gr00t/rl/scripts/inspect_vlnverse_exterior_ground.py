"""Inspect native exterior support and the exact runtime global ground plane."""
import json
from pathlib import Path


def main():
    from gr00t.rl.apps.manipulation_cli import _parser
    from legged_gym.utils.isaaclab_app import launch_app
    args=_parser().parse_args()
    args.enable_cameras=True
    app=launch_app(args)
    try:
        import numpy as np
        from PIL import Image
        from pxr import Usd,UsdGeom,UsdPhysics
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import Camera,CameraCfg
        from isaaclab.terrains import TerrainImporter,TerrainImporterCfg
        from gr00t.rl.simulator.isaacsim.scene_lighting import scope_scene_lights
        import omni.physx

        output=Path('datasets/auto_open/vlnverse/exterior_ground_inspection');output.mkdir(exist_ok=True)
        source='/datasets/vlnverse_scenes/kujiale_0005/start_result_navigation.usd'
        sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args.device,enable_scene_query_support=True))
        scene='/World/envs/env_0/VlnverseScene'
        cfg=sim_utils.UsdFileCfg(usd_path=source);cfg.func(scene,cfg)
        for p in Usd.PrimRange(sim.stage.GetPrimAtPath(scene)):
            if p.IsA(UsdPhysics.Scene):p.SetActive(False)
            elif p.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        scope_scene_lights(sim.stage,[(scene,source)])
        # Same default terrain, material, size, and scene light links as the
        # actual VlnverseDoorEnvironment. No exterior light or floor is added.
        # Retain the importer while the inspection uses its scene resources.
        _terrain=TerrainImporter(TerrainImporterCfg(prim_path='/World/ground',terrain_type='plane',
            collision_group=-1,num_envs=1,env_spacing=40.,
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.,dynamic_friction=1.,restitution=0.)))
        camera=Camera(CameraCfg(prim_path='/World/InspectionCamera',height=480,width=640,data_types=['rgb'],
            spawn=sim_utils.PinholeCameraCfg(focal_length=20.,horizontal_aperture=24.,clipping_range=(.05,100.))))
        sim.reset()
        result=dict(scene='kujiale_0005',source_usd=source,ground_prims=[],views=[])
        for p in Usd.PrimRange(sim.stage.GetPrimAtPath('/World/ground')):
            if p.IsA(UsdGeom.Gprim):
                result['ground_prims'].append(dict(path=str(p.GetPath()),type=p.GetTypeName(),
                    visibility=str(UsdGeom.Imageable(p).ComputeVisibility()),
                    purpose=str(UsdGeom.Imageable(p).ComputePurpose()),
                    collision_enabled=bool(p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get())))
        query=omni.physx.get_physx_scene_query_interface()
        views=[('inside_floor',(4.,9.,1.6),(4.2,9.,0.)),
               ('outside_floor',(9.,7.,1.6),(9.2,7.,0.)),
               ('outside_toward_house',(10.,7.,1.6),(6.,7.,.8))]
        import torch
        for name,eye,target in views:
            camera.set_world_poses_from_view(torch.tensor([eye],device=args.device),torch.tensor([target],device=args.device))
            for _ in range(40):sim.render();camera.update(.02,force_recompute=True)
            pixels=camera.data.output['rgb'][0,:,:,:3].detach().cpu().numpy()
            Image.fromarray(pixels).save(output/(name+'.png'))
            hit=query.raycast_closest(tuple(eye),(0.,0.,-1.),5.)
            result['views'].append(dict(name=name,eye_world_m=eye,target_world_m=target,
                rgb_mean=float(pixels.mean()),rgb_nonblack_fraction=float((pixels.max(-1)>10).mean()),
                downward_physics_hit={k:(list(v) if k in ('position','normal') else str(v) if k in ('rigidBody','collision') else v)
                                      for k,v in hit.items()},image=str(output/(name+'.png'))))
            print('GROUND_VIEW',json.dumps(result['views'][-1]),flush=True)
        # Hide the global rendered ground in this inspection process only. This
        # checks whether the exterior pixels really come from that surface.
        UsdGeom.Imageable(sim.stage.GetPrimAtPath('/World/ground')).MakeInvisible()
        eye,target=views[1][1:]
        camera.set_world_poses_from_view(torch.tensor([eye],device=args.device),torch.tensor([target],device=args.device))
        for _ in range(40):sim.render();camera.update(.02,force_recompute=True)
        pixels=camera.data.output['rgb'][0,:,:,:3].detach().cpu().numpy()
        Image.fromarray(pixels).save(output/'outside_global_ground_hidden.png')
        baseline=np.asarray(Image.open(output/'outside_floor.png'))
        result['outside_ground_visibility_comparison']=dict(mean_abs_rgb_difference=float(np.abs(pixels.astype(float)-baseline).mean()),
            hidden_ground_image=str(output/'outside_global_ground_hidden.png'),
            status='diagnostic_only_visibility_updates_may_not_reach_fabric',used_for_conclusion=False)
        (output/'runtime_ground_inspection.json').write_text(json.dumps(result,indent=2)+'\n')
        print('RUNTIME_EXTERIOR_GROUND_INSPECTION_COMPLETE',flush=True)
        sim.stop()
    finally:
        app.close(wait_for_replicator=False)


if __name__=='__main__':main()
