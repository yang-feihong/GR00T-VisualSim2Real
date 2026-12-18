"""Read actual enabled USD panel/frame sections once at scene initialization."""
from gr00t.rl.startup_timing import startup_phase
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
    panel_points = []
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
                if path == door_path+'/door_panel/panel' or (
                        owner == prim and path == door_path+'/door_panel'):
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
        if role == 'panel':
            panel_points.append(vertices[:, :2])
        section = horizontal_section(vertices, faces, height_world_m)
        if role == 'frame':
            section = _free_side(section, hinge, tangent, width_m/2)
        if len(section):
            parts[role].append(section)
    # Use the entire panel body, including thicker regions above/below the
    # measurement plane. Handle and shaft roles never enter this envelope.
    if not panel_points:
        raise ValueError('Missing panel geometry for door dimensions')
    points = np.concatenate(panel_points)
    normal = np.array([-tangent[1], tangent[0]])
    panel_width_m = float(np.ptp(points @ tangent))
    thickness_m = float(np.ptp(points @ normal))
    return GapSection(tuple(parts['panel']), tuple(parts['frame']), tuple(hinge), height_world_m,
                      width_m=panel_width_m, thickness_m=thickness_m)


@startup_phase('precompute.gap_sections')
def initialize_runtime_clearance(fsm, controllers):
    """Capture closed authored geometry once, before manipulation moves the door."""
    from .gap_stance_sampling import distribution_data
    data = distribution_data()
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    height = float(data['measurement_height_m'])
    sections = []
    for c in controllers:
        ground_z = float(c.env.scene.env_origins[c.env_id, 2])
        sections.append(gap_section_from_stage(stage, c._door_prim_path(),
            hinge_xy=c.hinge_world[:2], free_direction_xy=c.panel_hinge_to_free_direction[:2],
            width_m=c.panel_hinge_to_free_edge, height_world_m=ground_z+height))

    from .gap_clearance_gpu import GapClearanceGPU
    fsm.gap_clearance = GapClearanceGPU(sections, device=fsm.device)


def runtime_clearance(fsm, rows, signed_joint_angles):
    """Shared batched GPU query using live joint rotations and hinge-axis signs."""
    return fsm.gap_clearance.measure(
        fsm.hinge_axis_sign[rows] * signed_joint_angles, rows,
    )


def minimum_handle_gap_open(fsm, state, rows):
    """Re-entry needs only the task's strict minimum, without completion margin."""
    clearance = runtime_clearance(
        fsm, rows, state['door_joint_position'][rows, fsm.hinge_idx])
    return clearance > fsm.turn_gap_minimum_clearance[rows]


@startup_phase('precompute.opening_targets')
def initialize_turn_gap_targets(fsm, controllers):
    """Invert command and acceptance gaps together through the shared GPU backend."""
    import math
    import torch
    clearances = []
    acceptance_clearances = []
    minimum = .08 if fsm.pull_door else 0.
    base = minimum + .02
    for controller in controllers:
        noise = controller.target_noise
        extra = noise.positive_margin("turn_gap_extra_clearance_m",
                                      noise.config.turn_gap_extra_clearance_m)
        if not math.isfinite(extra) or not 0 <= extra <= .04:
            raise ValueError("Handle opening completion margin exceeds fixed command margin")
        acceptance_clearances.append(base + extra)
        clearances.append(base + .04)
    fsm.turn_gap_minimum_clearance = torch.full(
        (len(controllers),), minimum, dtype=torch.float32, device=fsm.device)
    fsm.turn_gap_acceptance_clearance = torch.tensor(
        acceptance_clearances, dtype=torch.float32, device=fsm.device)
    fsm.turn_gap_clearance = torch.tensor(
        clearances, dtype=torch.float32, device=fsm.device)
    rows = torch.arange(len(controllers), device=fsm.device)
    directions = fsm.hinge_axis_sign
    try:
        angles = fsm.gap_clearance.angles_for_clearance(
            torch.cat((fsm.turn_gap_acceptance_clearance, fsm.turn_gap_clearance)),
            rows.repeat(2), directions.repeat(2), max_angle_deg=90.,
            allow_unreachable=True)
    except ValueError as exc:
        seeds = [c.target_noise._seed for c in controllers]
        raise ValueError(f"Handle opening gap inversion failed for seeds {seeds}: {exc}") from exc
    acceptance_angle, command_angle = angles.chunk(2)
    fsm.turn_gap_valid = torch.isfinite(acceptance_angle) & torch.isfinite(command_angle)
    # Invalid rows are rejected before planning; placeholders never execute.
    fsm.turn_gap_acceptance_angle = acceptance_angle.nan_to_num(nan=0.)
    fsm.turn_gap_angle = command_angle.nan_to_num(nan=0.)
    diagnostics = torch.stack((fsm.turn_gap_clearance, fsm.turn_gap_angle,
                               fsm.turn_gap_acceptance_clearance,
                               fsm.turn_gap_acceptance_angle, directions), dim=1).cpu().tolist()
    for row, (controller, values) in enumerate(zip(controllers, diagnostics)):
        clearance, angle, acceptance_clearance, acceptance_angle, direction = values
        if not bool(fsm.turn_gap_valid[row]):
            print(f"[auto_open][handle_gap_rejected] seed={controller.target_noise._seed} "
                  "reason=opening_gap_geometry_or_target_unavailable", flush=True)
            continue
        print(f"[auto_open][handle_gap_target] seed={controller.target_noise._seed} "
              f"pull={fsm.pull_door} height_m={fsm.gap_clearance.sections[row].height_m:.6f} "
              f"clearance_m={clearance:.6f} extra_clearance_m={acceptance_clearance-base:.6f} "
              f"angle_deg={math.degrees(angle):.6f} "
              f"acceptance_clearance_m={acceptance_clearance:.6f} "
              f"acceptance_angle_deg={math.degrees(acceptance_angle):.6f} "
              f"direction={direction:+.0f}", flush=True)
