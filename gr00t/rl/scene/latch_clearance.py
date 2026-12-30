"""Resolve virtual-strike positions from the existing live gap geometry."""
import math
import re

import numpy as np
import torch


def mechanism_gap_section(stage, articulation_path):
    """Read the enabled composed mechanism, in its authored closed pose."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from gr00t.rl.simulator.isaacsim.collision_mesh import enabled_collision_meshes, indexed_world_mesh
    from gr00t.rl.auto_open.gap_clearance_scene import gap_section_from_stage
    from gr00t.rl.auto_open.gap_stance_sampling import distribution_data

    root = stage.GetPrimAtPath(articulation_path)
    while root and root != stage.GetPseudoRoot():
        joints = {p.GetName(): p for p in Usd.PrimRange(root)
                  if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() in ('hinge_joint', 'handle_joint')}
        if len(joints) == 2:
            break
        root = root.GetParent()
    if not root or root == stage.GetPseudoRoot():
        raise ValueError('Missing scene door hinge/handle: '+articulation_path)
    joint = UsdPhysics.RevoluteJoint(joints['hinge_joint'])
    panel = stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
    parent = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
    cache = UsdGeom.XformCache()
    parent_world = cache.GetLocalToWorldTransform(parent)
    hinge = parent_world.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
    direction = Gf.Rotation(Gf.Quatd(joint.GetLocalRot0Attr().Get())).TransformDir(
        Gf.Vec3d(*{'X': (1,0,0), 'Y': (0,1,0), 'Z': (0,0,1)}[str(joint.GetAxisAttr().Get())]))
    direction = np.asarray(parent_world.TransformDir(direction))
    if abs(direction[2])/np.linalg.norm(direction) < .999:
        raise ValueError('Closing latch requires the existing vertical door hinge')
    clouds = [indexed_world_mesh(p, cache)[0]
              for p in enabled_collision_meshes(stage, root=panel, include_cubes=True)]
    if not clouds:
        raise ValueError('Missing enabled panel collision geometry: '+str(panel.GetPath()))
    points = np.concatenate(clouds)[:, :2]
    panel_world = np.asarray(cache.GetLocalToWorldTransform(panel))
    candidates = panel_world[:3, :2]
    candidates = candidates[np.linalg.norm(candidates, axis=1) > 1.e-8]
    candidates = candidates/np.linalg.norm(candidates, axis=1)[:, None]
    tangent = max(candidates, key=lambda v: np.ptp(points@v)).copy()
    if (points.mean(0)-np.asarray(hinge)[:2])@tangent < 0:
        tangent *= -1
    width = float(np.ptp(points@tangent))
    env = re.match(r'(.*/env_\d+)(?:/|$)', articulation_path)
    origin = (cache.GetLocalToWorldTransform(stage.GetPrimAtPath(env[1])).ExtractTranslation()
              if env else Gf.Vec3d(0.))
    section = gap_section_from_stage(stage, str(root.GetPath()), hinge_xy=np.asarray(hinge)[:2],
        free_direction_xy=tangent, width_m=width,
        height_world_m=float(origin[2])+float(distribution_data()['measurement_height_m']))
    return section, math.copysign(1., direction[2])


def asset_closing_angles(asset, opening_sign, maximum_angle):
    """Initialize on the physics device, independently of task/FSM/cameras."""
    import omni.usd
    from gr00t.rl.auto_open.gap_clearance_gpu import GapClearanceGPU
    stage = omni.usd.get_context().get_stage()
    sections, signs = zip(*(mechanism_gap_section(stage, str(path))
                            for path in asset.root_physx_view.prim_paths))
    device = asset.data.joint_pos.device
    backend = GapClearanceGPU(sections, device=device)
    rows = torch.arange(len(sections), device=device)
    directions = opening_sign.to(device)*torch.tensor(signs, device=device)
    angles = backend.closing_stop_angles(rows, directions,
        max_angle_deg=min(180., math.degrees(float(maximum_angle.max()))))
    return angles
