"""Read actual enabled USD panel/frame sections once at scene initialization."""
import numpy as np
from .gap_clearance import GapSection, horizontal_section


def _free_side(segments, hinge, tangent, cutoff):
    """Clip a closed section to the free half of the doorway, preserving loops."""
    result, crossings = [], []
    for edge in segments:
        d = (edge-hinge)@tangent-cutoff
        if (d >= 0).all():
            result.append(edge)
        elif (d < 0).all():
            continue
        else:
            q = edge[0]+d[0]/(d[0]-d[1])*(edge[1]-edge[0])
            result.append(np.stack((edge[0], q)) if d[0] >= 0 else np.stack((q, edge[1])))
            crossings.append(q)
    if crossings:
        normal = np.array([-tangent[1], tangent[0]])
        points = np.unique(np.round(crossings, 10), axis=0)
        points = points[np.argsort(points@normal)]
        if len(points) % 2:
            raise ValueError('Ambiguous open free-jamb section')
        result.extend(points.reshape(-1, 2, 2))
    return np.asarray(result).reshape(-1, 2, 2)


def gap_section_from_stage(stage, door_path, *, hinge_xy, free_direction_xy,
                           width_m, height_world_m, roles=None):
    """Use native CAD roles or canonical DoorMan authored collider names.

    ``roles`` may explicitly map prim paths to panel/frame for asset diagnostics.
    Disabled collision replacements and visible guides are not measured.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.simulator.isaacsim.collision_mesh import indexed_world_mesh
    root = stage.GetPrimAtPath(door_path)
    if not root:
        raise ValueError('Missing door root for gap measurement')
    hinge = np.asarray(hinge_xy, dtype=float)
    tangent = np.asarray(free_direction_xy, dtype=float)
    tangent = tangent/np.linalg.norm(tangent)
    cache = UsdGeom.XformCache()
    parts = {'panel': [], 'frame': []}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
            continue
        # Strike pockets replace a disabled frame parent with independently
        # enabled child solids. Their CAD role belongs to the ancestor, while
        # collision enablement below still belongs to each actual collider.
        role = None
        owner = prim
        while owner and owner.GetPath().HasPrefix(root.GetPath()):
            role = (roles or {}).get(str(owner.GetPath()))
            if role is not None:
                break
            native_role = owner.GetCustomDataByKey('native_cad_role')
            if native_role is not None:
                role = {'panel_body': 'panel', 'frame': 'frame'}.get(native_role)
                break
            if root.GetCustomDataByKey('native_cad_mode') != 'complete_source_cad_v1':
                path = str(owner.GetPath())
                if owner.GetName() in ('left_frame', 'right_frame', 'top_frame'):
                    role = 'frame'
                    break
                if path == door_path+'/door_panel' or path == door_path+'/door_panel/panel':
                    role = 'panel'
                    break
            owner = owner.GetParent()
        if role not in parts:
            continue
        collider = prim
        while collider and not collider.HasAPI(UsdPhysics.CollisionAPI):
            collider = collider.GetParent()
        if not collider or UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get() is False:
            continue
        if prim.IsA(UsdGeom.Mesh):
            vertices, faces = indexed_world_mesh(prim, cache)
        else:
            size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
            vertices = np.array([[x, y, z] for x in (-size, size) for y in (-size, size) for z in (-size, size)])
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            vertices = vertices@matrix[:3, :3]+matrix[3, :3]
            faces = np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],
                              [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
        section = horizontal_section(vertices, faces, height_world_m)
        if role == 'frame':
            section = _free_side(section, hinge, tangent, width_m/2)
        if len(section):
            parts[role].append(section)
    return GapSection(tuple(parts['panel']), tuple(parts['frame']), tuple(hinge), height_world_m)


def initialize_runtime_clearance(fsm, controllers):
    """Capture closed authored geometry once, before manipulation moves the door."""
    from .gap_stance_sampling import distribution_data
    data = distribution_data()
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    height = float(data['measurement_height_m'])
    fsm._gap_clearance_sections = {}
    for row, c in enumerate(controllers):
        ground_z = float(c.env.scene.env_origins[c.env_id, 2])
        fsm._gap_clearance_sections[row] = gap_section_from_stage(stage, c._door_prim_path(),
            hinge_xy=c.hinge_world[:2], free_direction_xy=c.panel_hinge_to_free_direction[:2],
            width_m=c.panel_hinge_to_free_edge, height_world_m=ground_z+height)


def runtime_clearance(fsm, rows, signed_joint_angles):
    """Live articulation angle applied to the same immutable original sections."""
    import torch
    values = [fsm._gap_clearance_sections[row].measure(float(fsm.hinge_axis_sign[row])*angle)
              for row, angle in zip(rows.detach().cpu().tolist(),
                                    signed_joint_angles.detach().cpu().tolist())]
    return torch.tensor(values, device=rows.device, dtype=signed_joint_angles.dtype)
