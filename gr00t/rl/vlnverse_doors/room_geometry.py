"""Height-aware static triangle / robot rigid-envelope intersections on GPU.

The source door is omitted, but all other enabled scene collision meshes remain.
Floor contacts are evaluated by the task acceptance rather than this route query.
"""
import hashlib

import numpy as np
import torch
from gr00t.rl.robot_control.triangle_collision import TriangleCollision as RoomGeometry
from .runtime import scene_door_exclusions


class NativeFloorSupport:
    """Native floor BVHs prepared once per scene/level; queries stay on device."""
    def __init__(self, records, origins, device):
        self.origins, self.device = origins, device
        self.resolved = {}
        self.keys = [(str(r.get('collision_scene_usd', r['source_usd'])),
                      float(r['center'][2])) for r in records]
        self.owners = {}
        for owner, key in enumerate(self.keys):
            self.owners.setdefault(key, []).append(owner)
        self.owners = {key: torch.tensor(values, device=device) for key, values in self.owners.items()}
        self.geometries = {}

    def prepare(self, rows):
        from pxr import Usd, UsdGeom
        from gr00t.rl.simulator.isaacsim.collision_mesh import enabled_collision_meshes, indexed_world_mesh
        from gr00t.rl.simulator.isaacsim.scene_semantics import is_walkable_ground_path
        from gr00t.rl.scene.scene_geometry import SceneGeometry
        from gr00t.rl.simulator.isaacsim.scene_assets import resolved_vlnverse_scene_path
        for source, floor in {self.keys[i] for i in rows.detach().cpu().tolist()}:
            key = (source, floor)
            if key in self.geometries:
                continue
            if source not in self.resolved:
                self.resolved[source] = str(resolved_vlnverse_scene_path(source))
            stage = Usd.Stage.Open(self.resolved[source])
            cache = UsdGeom.XformCache()
            points, faces, offset = [], [], 0
            for prim in enabled_collision_meshes(stage):
                if not is_walkable_ground_path(str(prim.GetPath())):
                    continue
                vertices, indices = indexed_world_mesh(prim, cache)
                part = vertices[indices]
                normal = np.cross(part[:, 1]-part[:, 0], part[:, 2]-part[:, 0])
                keep = ((np.abs(normal[:, 2]) >= .97*np.linalg.norm(normal, axis=-1))
                        & (part[:, :, 2].min(-1) >= floor-.10)
                        & (part[:, :, 2].max(-1) <= floor+.10))
                indices = indices[keep]
                if len(indices):
                    points.append(vertices); faces.append(indices+offset); offset += len(vertices)
            self.geometries[key] = (SceneGeometry(np.concatenate(points), np.concatenate(faces), self.device)
                                    if points else None)

    def __call__(self, rows, foot_corners):
        result = torch.zeros(len(rows), device=foot_corners.device, dtype=torch.bool)
        for key, geometry in self.geometries.items():
            if geometry is None:
                continue
            ix = torch.where(torch.isin(rows, self.owners[key]))[0]
            if not len(ix):
                continue
            owners, floor = rows[ix], key[1]
            xy = foot_corners[ix].mean(-2)[..., :2] - self.origins[owners, None, :2]
            origins = torch.cat((xy, xy.new_full((*xy.shape[:-1], 1), floor+.10)), -1)
            targets = origins.clone(); targets[..., 2] = floor-.10
            hit, normal, distance = geometry.rays(origins, targets)
            result[ix] = ((distance < .199) & (normal[..., 2].abs() > .97)
                          & ((hit[..., 2]-floor).abs() <= .05)).all(-1)
        return result


def room_grid_request(record):
    return dict(usd_path=record.get('collision_scene_usd', record['source_usd']),
                excluded_prims=scene_door_exclusions(record), ground_z=float(record['center'][2]),
                resolution=float(record.get('resolution_m', .02)))


def load_room_grid(record):
    """Task adapter to the same runtime scene map used by picking."""
    from gr00t.rl.scene.occupancy import load_scene_occupancy
    grid, _ = load_scene_occupancy(**room_grid_request(record))
    return grid


def room_triangles(record, *, cache=True):
    """Door adapter: exclusion policy stays here; scene extraction is shared."""
    from gr00t.rl.scene.collision_grid import collision_triangles
    from gr00t.rl.simulator.isaacsim.scene_assets import resolved_vlnverse_scene_path

    source = resolved_vlnverse_scene_path(record.get('collision_scene_usd', record['source_usd']))
    values = collision_triangles(source, excluded_prims=scene_door_exclusions(record),
                                 ground_z=record['center'][2], cache=cache)
    if not len(values):
        raise ValueError('No enabled room collision meshes')
    return values


def randomized_handle_sweep_limit(record,device='cpu'):
    """Bound every current lever dimension/height randomization in the catalog.

    The normal extent includes the longest axle plus capsule radius; radial
    extent covers handle inset and lever length; Z covers .85..1.0m plus radius.
    Runtime additionally checks the exact seeded primitives before simulation.
    """
    geometry=RoomGeometry(room_triangles(record),device)
    normal=np.array([*record['normal_xy'],0.])
    tangent=np.array([*record['tangent_xy'],0.])
    hinge=np.array(record['hinge_position'])
    frame=np.array(record['center'])
    free=1 if record['hinge_side']=='left' else -1
    center=hinge+free*(record['door_width_m']-.185)*tangent
    center+=normal*np.dot(frame-hinge,normal)
    center[2]=frame[2]+.925
    offsets=np.array([[x,y,z] for x in (-.12,.12) for y in (-.12,.12) for z in (-.09,.09)])
    corners=offsets@np.stack([normal,tangent,np.array([0.,0.,1.])],1).T+center
    angles=np.arange(151)*np.pi/180*record['opening_world_z_sign']
    rotation=np.zeros((len(angles),3,3))
    rotation[:,0,0]=rotation[:,1,1]=np.cos(angles)
    rotation[:,0,1]=-np.sin(angles);rotation[:,1,0]=np.sin(angles);rotation[:,2,2]=1.
    swept=np.einsum('aij,kj->aki',rotation,corners-hinge)+hinge
    clear=geometry.clear(torch.as_tensor(swept,device=device,dtype=torch.float32),margin=.005)
    return int(clear.to(torch.int32).cumprod(0).sum())-1


class SharedRoomGeometry:
    """An exact union of immutable common surfaces and variant-only surfaces."""
    def __init__(self, components):
        self.components = tuple(components)
        self.group_count=sum(getattr(c,'group_count',0)for c in self.components)

    def clear(self, corners, margin=.02, ground_z=None):
        result = torch.ones(corners.shape[:-2], device=corners.device, dtype=torch.bool)
        for component in self.components:
            result &= component.clear(corners, margin=margin, ground_z=ground_z)
        return result

    def clear_pairs(self,corners,margin=.02,ground_z=None):
        parts=[];strict=torch.ones(corners.shape[:-2],device=corners.device,dtype=torch.bool)
        for component in self.components:
            if getattr(component,'group_count',0):
                parts.append(component.clear_pairs(corners,margin=margin,ground_z=ground_z))
            else:
                strict &= component.clear(corners,margin=margin,ground_z=ground_z)
        return (torch.cat(parts,-1) if parts else strict.new_ones((*strict.shape,0))),strict

    def clear_distance_margin(self,corners,margin,ground_z=None,up=None,*,return_pairs=False):
        parts=[];strict=torch.ones(corners.shape[:-2],device=corners.device,dtype=torch.bool)
        for component in self.components:
            if return_pairs and component.group_count:
                parts.append(component.clear_distance_margin(corners,margin,ground_z=ground_z,up=up,return_pairs=True))
            else:
                strict &= component.clear_distance_margin(corners,margin,ground_z=ground_z,up=up)
        return (torch.cat(parts,-1) if parts else strict.new_ones((*strict.shape,0)),strict) if return_pairs else strict


def _ground_filtered_faces(points, faces, ceiling):
    """Same horizontal support-face exclusion as room_triangles, in bounded chunks."""
    removed = np.zeros(len(faces), dtype=bool)
    if len(points) and points[:, 2].min() <= ceiling:
        for start in range(0, len(faces), 32768):
            part = points[faces[start:start+32768]]
            normal = np.cross(part[:, 1]-part[:, 0], part[:, 2]-part[:, 0])
            horizontal = np.abs(normal[:, 2]) >= .99*np.linalg.norm(normal, axis=-1)
            ground = ((part[:, :, 2] >= -.005) & (part[:, :, 2] <= ceiling)).all(-1)
            removed[start:start+len(part)] = horizontal & ground
    digest = hashlib.sha256(np.flatnonzero(removed).astype(np.int32).tobytes()).hexdigest()
    return faces[~removed], digest


def _indexed_geometry(keys, parts, device):
    """Upload one indexed BVH; no full triangle-coordinate expansion."""
    if not keys:
        return None
    points, faces, labels, offset = [], [], [], 0
    for key in sorted(keys):
        vertices, indices = parts[key]
        points.append(vertices)
        faces.append(indices + offset)
        labels.append(np.full(len(indices),len(labels),dtype=np.int32))
        offset += len(vertices)
    return RoomGeometry(np.concatenate(points), device, indices=np.concatenate(faces),
                        face_groups=np.concatenate(labels),group_count=len(labels))


def grouped_room_geometries(records, device):
    """Build common BVHs once per scene and exact local deltas per door variant.

    All enabled static meshes remain in their original world coordinates. A
    source door is omitted only for its own variant; other doors remain present.
    Grouping never replaces a variant's cleared wall/frame with original CAD.
    """
    from pxr import Usd, UsdGeom
    from gr00t.rl.simulator.isaacsim.scene_assets import resolved_vlnverse_scene_path
    from gr00t.rl.simulator.isaacsim.collision_mesh import (
        enabled_collision_meshes, indexed_world_mesh, mesh_surface_identity,
    )

    scenes = {}
    for row, record in enumerate(records):
        scenes.setdefault(record['scene_id'], []).append((row, record))
    groups = []
    for scene_rows in scenes.values():
        variants = {}
        for row, record in scene_rows:
            key = room_variant_key(record)
            variants.setdefault(key, [record, []])[1].append(row)
        raw, filtered, parts, memberships = {}, {}, {}, []
        for record, owners in variants.values():
            source = resolved_vlnverse_scene_path(record.get('collision_scene_usd', record['source_usd']))
            stage = Usd.Stage.Open(str(source))
            stage.SetEditTarget(stage.GetSessionLayer())
            for excluded_path in scene_door_exclusions(record):
                original = stage.GetPrimAtPath(excluded_path)
                if not original:
                    raise ValueError('Missing source door: ' + excluded_path)
                original.SetActive(False)
            transforms = UsdGeom.XformCache()
            keys = set()
            ceiling = max(.005, record['center'][2]+.002)
            for prim in enabled_collision_meshes(stage, omit_ground_paths=True):
                identity = mesh_surface_identity(prim, transforms)
                if identity not in raw:
                    raw[identity] = indexed_world_mesh(prim, transforms)
                points, faces = raw[identity]
                if not len(faces):
                    continue
                filter_key = (identity, ceiling)
                if filter_key not in filtered:
                    indices, digest = _ground_filtered_faces(points, faces, ceiling)
                    key = (identity, digest)
                    filtered[filter_key] = key if len(indices) else None
                    if len(indices) and key not in parts:
                        parts[key] = (points.astype(np.float32), indices)
                key = filtered[filter_key]
                if key is not None:
                    keys.add(key)
            if not keys:
                raise ValueError('No enabled room collision meshes')
            memberships.append((keys, owners))
            del stage, transforms
        common = set.intersection(*(keys for keys, _ in memberships))
        base = _indexed_geometry(common, parts, device)
        for keys, owners in memberships:
            delta = _indexed_geometry(keys-common, parts, device)
            components = [component for component in (base, delta) if component is not None]
            groups.append((SharedRoomGeometry(components), owners))
        # Drop source arrays before moving to the next scene; only shared GPU
        # BVHs survive. Batch lifetime belongs to the environment, not a global.
        del raw, filtered, parts
    return groups


_prepared_rooms = {}


def room_variant_key(record):
    return (record.get('collision_scene_usd', record['source_usd']),
            scene_door_exclusions(record), max(.005, record['center'][2]+.002))


def retain_prepared_rooms(records, groups, device):
    """Transfer preparation BVHs to the environment once, within this process."""
    _prepared_rooms[str(torch.device(device))] = {
        room_variant_key(records[row]): geometry
        for geometry, owners in groups for row in owners
    }


def take_prepared_rooms(records, device):
    prepared = _prepared_rooms.pop(str(torch.device(device)), None)
    if prepared is None:
        return None
    groups = {}
    for row, record in enumerate(records):
        key = room_variant_key(record)
        if key not in prepared:
            raise ValueError('Prepared room geometry does not match the selected episode')
        geometry = prepared[key]
        groups.setdefault(id(geometry), [geometry, []])[1].append(row)
    return list(groups.values())
