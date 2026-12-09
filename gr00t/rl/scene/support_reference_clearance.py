"""Continuous reference-footprint clearance above non-floor supports.

Backing by one's own triangles does not make an overlapping book disappear.
Use the existing support tolerance and reference width; no object-height or
new safety-clearance minimum is introduced. Actual object/robot checks remain
runtime checks. Original geometric and exposure evidence is never replaced.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import shapely
from shapely.geometry import shape, mapping, box
import torch
import warp as wp

from .support_sampling_geometry import NUMERICAL_TOLERANCE_M

VERSION = 'continuous_reference_base_clearance_v2'


def code_hashes():
    from .support_surface_exposure import exposure_code_hashes
    return {**exposure_code_hashes(), Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def reference_geometry(triangles, *, device='cpu'):
    """Build a BVH from a complete collider, preserving its containment sign."""
    tri = np.asarray(triangles, dtype=np.float32)
    mesh = wp.Mesh(points=wp.array(tri.reshape(-1,3), dtype=wp.vec3, device=device),
        indices=wp.array(np.arange(tri.size//3, dtype=np.int32), dtype=wp.int32, device=device))
    return SimpleNamespace(mesh=mesh, device=torch.device(device))


def reference_colliders_free(colliders, xyz, half_width, flatness, *, device='cpu'):
    """Union of full per-entity queries, never a clipped or merged sign mesh."""
    xyz = np.asarray(xyz)
    half = np.broadcast_to(np.asarray(half_width), (len(xyz),))
    free = np.ones(len(xyz), dtype=bool)
    for geometry in colliders:
        pending = np.flatnonzero(free)
        if not len(pending):
            break
        free[pending] = reference_base_free(geometry, xyz[pending], half[pending], flatness, device=device)
    return free


def reference_base_free(triangles, xyz, half_width, flatness, *, device='cpu'):
    """Check a complete square at the top of the existing support band."""
    from .prism_clearance import prism_clearance
    xyz = np.asarray(xyz)
    if not len(xyz):
        return np.ones(len(xyz), dtype=bool)
    if hasattr(triangles, 'mesh'):
        geometry = triangles
    else:
        if not len(triangles):
            return np.ones(len(xyz), dtype=bool)
        geometry = reference_geometry(triangles, device=device)
    points = torch.as_tensor(xyz, device=device, dtype=torch.float64).clone()[None]
    points[:,:,2] += flatness+NUMERICAL_TOLERANCE_M
    half = torch.as_tensor(half_width, device=device, dtype=torch.float64).expand(len(xyz))
    lo = torch.stack((-half,-half,torch.zeros_like(half)),-1)[None]
    hi = torch.stack((half,half,torch.full_like(half,2*NUMERICAL_TOLERANCE_M)),-1)[None]
    distance = prism_clearance(geometry,points,points.new_tensor([1.,0.,0.]),
        points.new_tensor([0.,1.,0.]),points.new_tensor([0.,0.,1.]),lo,hi)[0]
    return torch.isinf(distance).cpu().numpy()


def prepare_reference_clearance(directory, source, *, device='cpu', progress=None):
    from pxr import Usd, UsdGeom
    from .support_surface_exposure import collider_triangles
    from .support_sampling_admission import _sampling_rows
    from .support_semantics_publication import write_json
    from .collision_semantics_refresh import _mask_polygon
    directory,source = Path(directory),Path(source)
    def read(name):return json.loads((directory/name).read_text())
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    index=read('semantic_index.json');scene=index['scene'];grid=index['grid']
    reference=read('sampling_geometry.json');exposure=read('sampling_exposure.json')
    source_sha=digest(source)
    if (source_sha!=reference['source_sha256'] or source_sha!=exposure['source_sha256']
            or exposure['reference_geometry_sha256']!=digest(directory/'sampling_geometry.json')):
        raise ValueError('Stale reference/exposure input for base clearance')
    data=read('entities_geometry.json');support=read(f'support_grids/{scene}.json')
    if data['source_sha256']!=source_sha or support['source_sha256']!=source_sha:
        raise ValueError('Stale collider/support inputs for base clearance')
    entities=data['entities'];footprints=[shape(e['footprint']) for e in entities]
    tree=shapely.STRtree(footprints);stage=Usd.Stage.Open(str(source));transforms=UsdGeom.XformCache()
    triangles={};geometries={};width=float(support.get('support_width_m',.05));flatness=float(support.get('flatness_m',.006))
    base=_sampling_rows({r['id']:r for r in reference['regions']},{r['id']:r for r in exposure['regions']})
    with np.load(directory/'support_grids'/f'{scene}.npz',allow_pickle=False) as data:heights=data['heights']
    rows=[];folder=directory/'sampling_clearance_regions';folder.mkdir(exist_ok=True)
    entries=[e for e in index['semantics'] if e['relation'] in ('on','windowsill_on')]
    for entry in entries:
        old=base[entry['id']];path=directory/old['region_file']
        if digest(path)!=old['region_sha256']:raise ValueError('Changed verified mask before base clearance')
        with np.load(path,allow_pickle=False) as data:
            dimensions=tuple(data['shape']);size=int(np.prod(dimensions))
            mask=np.unpackbits(data['mask_bits'],bitorder='little')[:size].reshape(dimensions).astype(bool)
            fixed=np.unpackbits(data['fixed_center_bits'],bitorder='little')[:size].reshape(dimensions).astype(bool)
        yy,xx=np.nonzero(mask);a,b,_,_=entry['bbox_grid_yx']
        xyz=np.column_stack((grid['x0']+(xx+b)*grid['step_m'],grid['y0']+(yy+a)*grid['step_m'],heights[yy+a,xx+b]))
        accepted=np.zeros_like(mask);final_fixed=np.zeros_like(mask);tested=[];newly_fixed=0;triangle_count=0
        if len(xyz):
            half=width/2+np.where(fixed[yy,xx],0.,grid['step_m']/2)
            envelope=box(xyz[:,0].min()-half.max(),xyz[:,1].min()-half.max(),
                xyz[:,0].max()+half.max(),xyz[:,1].max()+half.max())
            lower=xyz[:,2].min()+flatness+NUMERICAL_TOLERANCE_M
            upper=xyz[:,2].max()+flatness+3*NUMERICAL_TOLERANCE_M
            colliders=[]
            for i in tree.query(envelope,predicate='intersects'):
                entity=entities[i]
                if entity['max_xyz'][2]<lower or entity['min_xyz'][2]>upper:continue
                key=entity['id']
                if key not in triangles:
                    try:triangles[key]=collider_triangles(stage,transforms,entity)
                    except ValueError as error:
                        if not str(error).startswith('No collision geometry for exposure source:'):raise
                        # Disabled/render-only meshes are not physical blockers.
                        triangles[key]=np.empty((0,3,3),np.float32)
                tri=triangles[key]
                # Entity bounding boxes are safe broad-phase pruning. Keep
                # the COMPLETE collider for mesh-query containment: clipping
                # away distant faces changes inside/outside classification.
                if not len(tri):continue
                if key not in geometries:geometries[key]=reference_geometry(tri,device=device)
                colliders.append(geometries[key]);tested.append(key);triangle_count+=len(tri)
            good=reference_colliders_free(colliders,xyz,half,flatness,device=device)
            downgrade=np.zeros(len(xyz),bool);pending=np.flatnonzero(~good & ~fixed[yy,xx])
            if len(pending):
                exact=reference_colliders_free(colliders,xyz[pending],np.full(len(pending),width/2),flatness,device=device)
                downgrade[pending[exact]]=True;good|=downgrade
            accepted[yy[good],xx[good]]=True
            final_fixed[yy[good],xx[good]]=fixed[yy[good],xx[good]]|downgrade[good]
            newly_fixed=int(downgrade.sum())
        inherited=np.array_equal(mask,accepted) and np.array_equal(fixed,final_fixed)
        row=dict(id=entry['id'],input_region_file=old['region_file'],input_region_sha256=old['region_sha256'],
            input_centers=int(mask.sum()),qualified_centers=int(accepted.sum()),
            fixed_center_centers=int(final_fixed.sum()),full_jitter_centers=int((accepted&~final_fixed).sum()),
            newly_fixed_centers=newly_fixed,blocked_centers=int(mask.sum()-accepted.sum()),
            inherits_verified_mask=inherited,tested_collider_assets=sorted(tested),tested_triangles=triangle_count,
            reference_width_m=width,height_above_support_m=flatness+NUMERICAL_TOLERANCE_M,
            query_prism_height_m=2*NUMERICAL_TOLERANCE_M)
        if inherited:row.update(region_file=old['region_file'],region_sha256=old['region_sha256'])
        else:
            relative='sampling_clearance_regions/'+entry['id']+'.npz';target=directory/relative;temporary=target.with_suffix('.tmp.npz')
            np.savez_compressed(temporary,mask_bits=np.packbits(accepted,bitorder='little'),
                fixed_center_bits=np.packbits(final_fixed,bitorder='little'),shape=np.asarray(dimensions),offset_yx=np.asarray([a,b]))
            temporary.replace(target);row.update(region_file=relative,region_sha256=digest(target))
            if accepted.any():
                geometry=_mask_polygon(accepted,grid['x0']+b*grid['step_m'],grid['y0']+a*grid['step_m'],grid['step_m'])
                y,x=np.nonzero(accepted)
                row['entry_overrides']=dict(region_file=relative,qualified_centers=int(accepted.sum()),
                    center_cell_area_m2=float(accepted.sum()*grid['step_m']**2),sampling_has_fixed_centers=bool(final_fixed.any()),
                    height_min_m=float(heights[y+a,x+b].min()),height_max_m=float(heights[y+a,x+b].max()),
                    geometry=mapping(geometry),geometry_hash=hashlib.sha256(shapely.to_wkb(geometry)).hexdigest())
        rows.append(row)
        if progress is not None:progress(row,len(rows),len(entries))
    result=dict(version=VERSION,scene=scene,source_sha256=source_sha,
        index_sha256=digest(directory/'semantic_index.json'),reference_geometry_sha256=digest(directory/'sampling_geometry.json'),
        exposure_sha256=digest(directory/'sampling_exposure.json'),entities_sha256=digest(directory/'entities_geometry.json'),
        algorithm_dependencies=code_hashes(),regions=rows,
        scope='continuous reference-square collision at the existing support tolerance band; full object height and robot feasibility remain runtime checks')
    write_json(directory/'sampling_clearance.json',result)
    return result
