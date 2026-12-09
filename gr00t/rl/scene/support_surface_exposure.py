"""Verify a furniture support is open to the exterior of its own asset.

A support query starting below a tall cabinet's roof can hit an internal base.
Flat backing and source ownership alone do not establish an exterior surface.
Use the shared continuous triangle/prism query, not sparse visibility rays.
This is source-asset exposure, not a robot path or task clearance constraint.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import shapely
from shapely.geometry import shape, mapping
import torch
import warp as wp

from .prism_clearance import prism_clearance
from .support_sampling_geometry import NUMERICAL_TOLERANCE_M

EXPOSURE_VERSION = 'source_exterior_reference_access_v1'


def collider_triangles(stage, transforms, entity):
    from pxr import Usd, UsdGeom, UsdPhysics
    from .collision_grid import oriented_mesh_triangles
    parts, seen = [], set()
    for path in entity['source_primitives']:
        root = stage.GetPrimAtPath(path)
        if not root:
            raise ValueError('Missing exposure source: '+path)
        for prim in Usd.PrimRange(root):
            name = str(prim.GetPath())
            if (prim.IsA(UsdGeom.Gprim) and not prim.IsA(UsdGeom.Mesh)
                    and prim.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
                raise ValueError('Unsupported exterior collision primitive: '+name+' ('+prim.GetTypeName()+')')
            if name in seen or not prim.IsA(UsdGeom.Mesh):
                continue
            seen.add(name)
            if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                parts.append(oriented_mesh_triangles(prim, transforms))
    if not parts:
        raise ValueError('No collision geometry for exposure source: '+entity['id'])
    result = np.concatenate(parts).astype(np.float32)
    area = np.linalg.norm(np.cross(result[:,1]-result[:,0],result[:,2]-result[:,0]),axis=1)
    return result[np.isfinite(result).all((1,2)) & (area>0)]


class SourceExposure:
    def __init__(self, triangles, footprint=None, *, device='cpu'):
        self.triangles = np.asarray(triangles,dtype=np.float32)
        if not len(self.triangles):
            raise ValueError('Empty exposure collision source')
        self.device = torch.device(device)
        self.highest = float(self.triangles[:,:,2].max())
        self.extent = float(np.linalg.norm(self.triangles.max((0,1))-self.triangles.min((0,1))))
        self.mesh = wp.Mesh(points=wp.array(self.triangles.reshape(-1,3),dtype=wp.vec3,device=device),
            indices=wp.array(np.arange(self.triangles.size//3,dtype=np.int32),dtype=wp.int32,device=device))
        self.geometry = SimpleNamespace(mesh=self.mesh,device=self.device)
        angles = np.arange(16)*2*np.pi/16
        directions = [np.array([np.cos(a),np.sin(a)]) for a in angles]
        # Include the source's own axes as well as world axes. Rotated open
        # shelves must not depend on their orientation in a particular room.
        if footprint is not None:
            rectangle = footprint.minimum_rotated_rectangle
            if rectangle.geom_type == 'Polygon':
                vertices=np.asarray(rectangle.exterior.coords)[:4]
                for delta in np.roll(vertices,-1,axis=0)-vertices:
                    length=np.linalg.norm(delta)
                    if length>0:directions.append(delta/length)
        self.directions=[]
        for direction in directions:
            if not any(np.linalg.norm(direction-old)<1e-6 for old in self.directions):
                self.directions.append(direction)

    def exposed(self, centers, half_width, flatness):
        """Return continuous-prism certificates for each reference position.

        Test immediately above the existing support tolerance band. This
        introduces no new object-height or robot-clearance minimum. A clear
        vertical prism or one complete source-width horizontal prism is a
        positive certificate; failure is unconfirmed exposure, not a proof
        that every possible object is unplaceable.
        """
        centers=torch.as_tensor(centers,device=self.device,dtype=torch.float64).clone()
        half=torch.as_tensor(half_width,device=self.device,dtype=torch.float64).expand(len(centers))
        centers[:,2]+=float(flatness)+NUMERICAL_TOLERANCE_M
        result=centers[:,2] >= self.highest+NUMERICAL_TOLERANCE_M
        route=torch.where(result,torch.ones_like(result,dtype=torch.int64),torch.zeros_like(result,dtype=torch.int64))
        pending=torch.where(~result)[0]
        if len(pending):
            p=centers[pending][None];h=half[pending]
            lo=torch.stack((-h,torch.zeros_like(h),-h),-1)[None]
            hi=torch.stack((h,self.highest-p[0,:,2]+2*h,h),-1)[None]
            distance=prism_clearance(self.geometry,p,p.new_tensor([1.,0.,0.]),
                p.new_tensor([0.,0.,1.]),p.new_tensor([0.,1.,0.]),lo,hi)[0]
            clear=torch.isinf(distance)
            result[pending[clear]]=True;route[pending[clear]]=1
        for direction in self.directions:
            pending=torch.where(~result)[0]
            if not len(pending):break
            p=centers[pending][None];h=half[pending]*float(np.abs(direction).sum())
            lo=torch.stack((-h,-h,torch.zeros_like(h)),-1)[None]
            hi=torch.stack((h,torch.full_like(h,self.extent+2*float(half.max())),
                            torch.full_like(h,2*NUMERICAL_TOLERANCE_M)),-1)[None]
            dx,dy=map(float,direction)
            distance=prism_clearance(self.geometry,p,p.new_tensor([-dy,dx,0.]),
                p.new_tensor([dx,dy,0.]),p.new_tensor([0.,0.,1.]),lo,hi)[0]
            clear=torch.isinf(distance)
            result[pending[clear]]=True;route[pending[clear]]=2
        return result.cpu().numpy(),route.cpu().numpy()


def exposure_code_hashes():
    # Import the module explicitly: package attributes can also name functions.
    import importlib
    prism_module=importlib.import_module('gr00t.rl.scene.prism_clearance')
    from gr00t.rl.robot_control import precision,planning_geometry
    from . import collision_grid
    from gr00t.rl.simulator.isaacsim import collision_mesh
    paths=[Path(__file__),Path(prism_module.__file__),Path(precision.__file__),
           Path(planning_geometry.__file__),Path(collision_grid.__file__),Path(collision_mesh.__file__)]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def prepare_surface_exposure(directory, source, *, device='cpu', progress=None):
    """Narrow verified furniture masks; never replace the reference proof.

    Unchanged masks are inherited by checksum. The independent reference
    support report remains byte-for-byte intact and remains independently
    validated by the admission loader.
    """
    from pxr import Usd, UsdGeom
    from .collision_semantics_refresh import _mask_polygon
    from .support_semantics_publication import write_json
    directory,source=Path(directory),Path(source)
    def read(name):return json.loads((directory/name).read_text())
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    index=read('semantic_index.json');grid=index['grid'];scene=index['scene']
    reference=read('sampling_geometry.json')
    source_sha=digest(source)
    if source_sha!=reference['source_sha256']:
        raise ValueError('Stale reference support for exterior verification')
    entities={e['id']:e for e in read('entities_geometry.json')['entities']}
    support=read(f'support_grids/{scene}.json')
    if support['source_sha256']!=source_sha or read('entities_geometry.json')['source_sha256']!=source_sha:
        raise ValueError('Stale exterior geometry inputs')
    with np.load(directory/'support_grids'/f'{scene}.npz',allow_pickle=False) as data:
        heights=data['heights']
    stage=Usd.Stage.Open(str(source));transforms=UsdGeom.XformCache()
    width=float(support.get('support_width_m',.05));flatness=float(support.get('flatness_m',.006))
    base={row['id']:row for row in reference['regions']}
    rows=[];folder=directory/'sampling_exposure_regions';folder.mkdir(exist_ok=True)
    entries=[entry for entry in index['semantics'] if entry['relation']=='on']
    for entry in entries:
        old=base[entry['id']]
        path=directory/old['region_file']
        if digest(path)!=old['region_sha256']:
            raise ValueError('Changed reference mask before exterior verification')
        with np.load(path,allow_pickle=False) as data:
            mask_shape=tuple(data['shape']);size=int(np.prod(mask_shape))
            mask=np.unpackbits(data['mask_bits'],bitorder='little')[:size].reshape(mask_shape).astype(bool)
            fixed=np.unpackbits(data['fixed_center_bits'],bitorder='little')[:size].reshape(mask_shape).astype(bool)
        y,x=np.nonzero(mask);a,b,_,_=entry['bbox_grid_yx']
        accepted=np.zeros_like(mask);final_fixed=np.zeros_like(mask)
        route=np.zeros(len(y),np.int64);keep=np.zeros(len(y),bool);downgraded=np.zeros(len(y),bool)
        direction_count=None
        if len(y):
            entity=entities[entry['anchor_id']]
            query=SourceExposure(collider_triangles(stage,transforms,entity),shape(entity['footprint']),device=device)
            direction_count=len(query.directions)
            centers=np.column_stack((grid['x0']+(x+b)*grid['step_m'],
                grid['y0']+(y+a)*grid['step_m'],heights[y+a,x+b]))
            old_fixed=fixed[y,x]
            half=width/2+np.where(old_fixed,0.,grid['step_m']/2)
            keep,route=query.exposed(centers,half,flatness)
            pending=np.flatnonzero(~keep & ~old_fixed)
            if len(pending):
                exact,exact_route=query.exposed(centers[pending],np.full(len(pending),width/2),flatness)
                selected=pending[exact];keep[selected]=True;route[selected]=exact_route[exact];downgraded[selected]=True
            accepted[y[keep],x[keep]]=True
            final_fixed[y[keep],x[keep]]=old_fixed[keep]|downgraded[keep]
            del query
        inherited=np.array_equal(mask,accepted) and np.array_equal(fixed,final_fixed)
        row=dict(id=entry['id'],source_asset_id=entry['anchor_id'],input_region_file=old['region_file'],
            input_region_sha256=old['region_sha256'],input_centers=int(mask.sum()),
            qualified_centers=int(accepted.sum()),fixed_center_centers=int(final_fixed.sum()),
            full_jitter_centers=int((accepted & ~final_fixed).sum()),
            sky_visible_centers=int((route[keep]==1).sum()),side_visible_centers=int((route[keep]==2).sum()),
            newly_fixed_centers=int(downgraded.sum()),unconfirmed_centers=int(mask.sum()-accepted.sum()),
            reference_width_m=width,height_tolerance_m=flatness,
            probe_plane_above_support_m=flatness+NUMERICAL_TOLERANCE_M,
            direction_count=direction_count,
            inherits_reference_mask=inherited)
        if inherited:
            row.update(region_file=old['region_file'],region_sha256=old['region_sha256'])
        else:
            relative='sampling_exposure_regions/'+entry['id']+'.npz';target=directory/relative
            temporary=target.with_suffix('.tmp.npz')
            np.savez_compressed(temporary,mask_bits=np.packbits(accepted,bitorder='little'),
                fixed_center_bits=np.packbits(final_fixed,bitorder='little'),shape=np.asarray(mask_shape),offset_yx=np.asarray([a,b]))
            temporary.replace(target)
            row.update(region_file=relative,region_sha256=digest(target))
            if accepted.any():
                geometry=_mask_polygon(accepted,grid['x0']+b*grid['step_m'],grid['y0']+a*grid['step_m'],grid['step_m'])
                yy,xx=np.nonzero(accepted)
                row['entry_overrides']=dict(region_file=relative,qualified_centers=int(accepted.sum()),
                    center_cell_area_m2=float(accepted.sum()*grid['step_m']**2),sampling_has_fixed_centers=bool(final_fixed.any()),
                    height_min_m=float(heights[yy+a,xx+b].min()),height_max_m=float(heights[yy+a,xx+b].max()),
                    geometry=mapping(geometry),geometry_hash=hashlib.sha256(shapely.to_wkb(geometry)).hexdigest())
        rows.append(row)
        if progress is not None:progress(row,len(rows),len(entries))
    result=dict(version=EXPOSURE_VERSION,scene=scene,source_sha256=source_sha,
        index_sha256=digest(directory/'semantic_index.json'),reference_geometry_sha256=digest(directory/'sampling_geometry.json'),
        algorithm_dependencies=exposure_code_hashes(),regions=rows,
        scope='source-only continuous exterior reference exposure; not robot reachability or task motion')
    write_json(directory/'sampling_exposure.json',result)
    return result
