"""Append a traceable 5cm clearance/angle release to current repaired assets.

Phases never invoke asset_recovery, clear_one, or a historical scene compiler.
Preparation lives in a distinct permanent release; only publish changes current
entry points, with exact-source checks and backups. See the release README.
"""
import argparse
import collections
import concurrent.futures
import copy
import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/datasets/vlnverse_scenes')
RELEASE_ID = '20261221_opening_clearance5cm_angles_v1'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.' + str(os.getpid()) + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.chown(temporary, 1002, 1002)
    temporary.replace(path)


def backend(release):
    location = REPO / 'gr00t/rl/vlnverse_doors/revision_backend'
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))
    import analyze_angles as engine
    engine.OUT = release / 'analysis'
    for name in ('cache', 'results'):
        (engine.OUT / name).mkdir(parents=True, exist_ok=True)
    return engine


def groups_for(release, scenes=None):
    data = read(release / 'original_catalog.json')
    groups = collections.defaultdict(list)
    for row in data['doorways']:
        if scenes is None or row['scene_id'] in scenes:
            groups[row['scene_id']].append(row)
    return groups


def freeze(release):
    from gr00t.rl.vlnverse_doors.exclusions import EXCLUDED_DOORS
    release.mkdir(parents=True, exist_ok=True)
    live = ROOT / 'door_assets/runtime_doorways.json'
    original = release / 'original_catalog.json'
    if original.exists():
        if sha(original) != sha(live):
            raise ValueError('Current catalog changed after revision freeze; do not overwrite its changes')
    else:
        shutil.copy2(live, original)
    policy_source=ROOT/'door_assets/ASSET_POLICY.json'
    policy_snapshot=release/'original_asset_policy.json'
    if not policy_snapshot.exists():shutil.copy2(policy_source,policy_snapshot)
    if sha(policy_source)!=sha(policy_snapshot):
        raise ValueError('Current asset policy changed after freeze; preserve and rebase its changes')
    source = read(original)
    if len(source['doorways']) != 1187:
        raise ValueError('Unexpected current inventory')
    recipe = release / 'recipe'
    recipe.mkdir(exist_ok=True)
    paths = [Path(__file__), REPO / 'gr00t/rl/vlnverse_doors/clearance_revision.py',
             REPO / 'gr00t/rl/vlnverse_doors/exclusions.py',
             REPO / 'gr00t/rl/config/vlnverse/permanent_door_exclusions.json']
    paths += sorted((REPO / 'gr00t/rl/vlnverse_doors/revision_backend').glob('*.*'))
    paths += sorted((REPO / 'gr00t/rl/vlnverse_doors').glob('*.py'))
    paths += sorted((REPO / 'gr00t/rl/scene').glob('*.py'))
    paths += [REPO/'gr00t/rl/scripts/probe_appended_door_assets_physx.py',
              REPO/'gr00t/rl/scripts/summarize_door_clearance_revision.py',
              REPO/'gr00t/rl/simulator/isaacsim/collision_mesh.py',
              REPO/'gr00t/rl/auto_open/scene_adapters.py',
              REPO/'gr00t/rl/auto_open/runtime.py',
              REPO/'gr00t/rl/auto_open/tensor_fsm.py']
    code = {str(p.relative_to(REPO)): sha(p) for p in paths if p.is_file()}
    stamp = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()[:16]
    for path in paths:
        if path.is_file():
            target = recipe / stamp / path.relative_to(REPO)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(path, target)
    manifest = dict(schema='vlnverse_append_only_asset_revision_v1', release_id=release.name,
        state_at_freeze='preparing', published_at_freeze=False, original_catalog_sha256=sha(original),
        original_asset_policy_sha256=sha(policy_snapshot),
        inventory_doors=1187, eligible_targets=1185, scenes=260,
        permanent_exclusions=list(EXCLUDED_DOORS),
        geometry_input='current_catalog_resolved_composition_only',
        rule='current_composition_opening_side_50mm_width_full_thickness_v1',
        opening_side_total_clearance_m=.05, width_margin='one_panel_thickness_each_side',
        opposite_side_and_vertical_clearance_m=.002,
        angle_rule=dict(scan_cap_deg=180., contact_tolerance_m=.00005,
                        bracket_precision_deg=.025, angular_reserve_deg=.5,
                        rounding='down_to_0.1_degree', mechanical_hinge_rating='unknown'),
        recipe_code_sha256=code, recipe_snapshot=str(recipe / stamp),
        user_authorization='2026-12-21 append to current corrected assets; preserve previous logic and later fixes; replace uniform90 with per-door calculated properties',
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    category = ROOT / 'door_assets/compiled_scenes/releases/20261130_collision_1mm_arithmetic_v2/recipe/support_semantic_categories.json'
    if not (recipe/'support_semantic_categories.json').exists():
        shutil.copy2(category,recipe/'support_semantic_categories.json')
    prior = release / 'source_manifest.json'
    if prior.exists():
        old = read(prior)
        manifest['started_utc'] = old['started_utc']
        manifest['preparation_recipe_history'] = list(dict.fromkeys(
            old.get('preparation_recipe_history',[])+[old['recipe_snapshot']]))
    environment=release/'execution_environment.json'
    if environment.exists():
        manifest['execution_environment']=str(environment)
        manifest['execution_environment_sha256']=sha(environment)
    write(prior, manifest)
    return manifest


def snapshot_layer(source, destination, remap=None):
    from pxr import Sdf, UsdUtils
    from gr00t.rl.scene.collision_asset_publication import _portable_asset
    source, destination = Path(source), Path(destination)
    if destination.exists():
        return
    layer = Sdf.Layer.FindOrOpen(str(source))
    clone = Sdf.Layer.CreateAnonymous(destination.name)
    clone.TransferContent(layer)
    remap = remap or {}
    def resolve(value):
        actual = _portable_asset(value, layer, source)
        return remap.get(actual, actual)
    UsdUtils.ModifyAssetPaths(clone, resolve)
    clone.Export(str(destination))
    os.chown(destination, 1002, 1002)


def dependencies(stage):
    return {layer.realPath: sha(layer.realPath) for layer in stage.GetUsedLayers()
            if layer.realPath and Path(layer.realPath).is_file()}


def stage_scene(job):
    release, scene, records = job
    release = Path(release)
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    import numpy as np
    from gr00t.rl.vlnverse_doors.clearance_revision import (
        RULE, envelope, protected_collider, subtract_union,
        verify_outside, verify_preserved)
    from gr00t.rl.vlnverse_doors.exclusions import exclusion_for
    from gr00t.rl.vlnverse_doors.revision_precision import write_collision_precise as write_collision
    engine = backend(release)
    dest = release / scene
    dest.mkdir(exist_ok=True)
    started = time.time()
    source = Path(records[0]['source_usd'])
    scene_source = Path(records[0]['scene_usd_path'])
    source_sha = sha(source)
    if any(row['source_root_sha256'] != source_sha for row in records):
        raise ValueError('Current source fingerprint mismatch: ' + scene)
    code_sha = sha(REPO / 'gr00t/rl/vlnverse_doors/clearance_revision.py')
    receipt = dest / 'clearance_status.json'
    if receipt.exists():
        old = read(receipt)
        if (old.get('source_sha256') == source_sha and old.get('kernel_sha256') == code_sha
                and all(sha(p) == value for p, value in old['input_dependencies'].items())
                and all(sha(p) == value for p, value in old['output_sha256'].items())):
            return dict(scene_id=scene, status='verified', reused=True)
    pristine = Usd.Stage.Open(str(scene_source))
    source_stage = Usd.Stage.Open(str(source))
    if not np.isclose(UsdGeom.GetStageMetersPerUnit(source_stage), 1.):
        raise ValueError('Revision requires current metre scenes')
    input_deps = dependencies(pristine)
    backup = dest / 'original_source.usd'
    if backup.exists():
        if sha(backup) != source_sha:
            raise ValueError('Immutable baseline backup differs from current source')
    else:
        shutil.copy2(source, backup)
    baseline_source = dest / 'baseline_source.usdc'
    snapshot_layer(source, baseline_source)
    if scene_source.resolve() != source.resolve():
        snapshot_layer(scene_source, dest / 'baseline_scene.usdc', {str(source):str(baseline_source)})
        base = dest / 'baseline_scene.usdc'
    else:
        base = baseline_source
    delta_path, limits_path, canonical = (dest / name for name in ('clearance.usda', 'limits.usda', 'canonical.usdc'))
    for path in (delta_path, limits_path):
        layer = Sdf.Layer.FindOrOpen(str(path)) if path.exists() else Sdf.Layer.CreateNew(str(path))
        layer.Clear()
        layer.Save()
    root = Sdf.Layer.FindOrOpen(str(canonical)) if canonical.exists() else Sdf.Layer.CreateNew(str(canonical))
    root.Clear()
    root.subLayerPaths = [str(limits_path), str(delta_path), str(base)]
    root.defaultPrim = pristine.GetDefaultPrim().GetName()
    stage = Usd.Stage.Open(root)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source_stage))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source_stage))
    root.Save()
    stage.SetEditTarget(Sdf.Layer.FindOrOpen(str(delta_path)))
    # Extract CURRENT composition, not a recovered candidate or old snapshot.
    source_rows = [dict(row, scene_usd_path=str(scene_source)) for row in records]
    t, g, info = engine.extract_scene(source_rows)
    envelopes = [envelope(row, t, g, info['paths']) for row in records if not exclusion_for(row)]
    edits, protected = [], []
    labels, starts, counts = np.unique(g, return_index=True, return_counts=True)
    spans = {int(k):(int(a),int(a+n)) for k,a,n in zip(labels,starts,counts)}
    if len(g) and np.any(g[1:] < g[:-1]):
        raise ValueError('Source collider groups must be contiguous')
    for label, path in enumerate(info['paths']):
        prim = stage.GetPrimAtPath(path)
        if protected_collider(prim):
            protected.append(path)
            continue
        start, end = spans[label]
        tri = t[start:end]
        # Bounding-box broad phase prevents walking unrelated triangles.
        intersects = False
        for item in envelopes:
            b = np.asarray(item['basis'])
            bounds = np.array([[x,y,z] for x in (tri[:,:,0].min(),tri[:,:,0].max())
                               for y in (tri[:,:,1].min(),tri[:,:,1].max())
                               for z in (tri[:,:,2].min(),tri[:,:,2].max())]) @ b.T
            if ((bounds.max(0) >= item['cut_low']).all()
                    and (bounds.min(0) <= item['cut_high']).all()):
                intersects = True
                break
        if not intersects:
            continue
        output, operations = subtract_union(tri, envelopes)
        if not operations:
            continue
        edit = write_collision(stage, prim, output)
        edit.update(operations=operations, input_triangles=len(tri), output_triangles=len(output),
                    input_surface_sha256=hashlib.sha256(tri.tobytes()).hexdigest())
        edits.append(edit)
    stage.GetEditTarget().GetLayer().Save()
    reopened = Usd.Stage.Open(str(canonical))
    preserved = verify_preserved(pristine, reopened, edits)
    for edit in edits:
        if edit['collision']:
            actual = engine.triangles(reopened.GetPrimAtPath(edit['collision']), UsdGeom.XformCache())
            verify_outside(actual, envelopes)
    # Independently check the whole static inventory, including unmodified shapes.
    verified_static = 0
    for prim in reopened.Traverse(Usd.TraverseInstanceProxies()):
        if (not prim.IsA(UsdGeom.Gprim) or not engine.enabled(prim) or protected_collider(prim)):
            continue
        actual = engine.clean(engine.triangles(prim, UsdGeom.XformCache()))
        verify_outside(actual, envelopes)
        verified_static += 1
    if any(sha(path) != value for path, value in input_deps.items()):
        raise ValueError('Current dependency changed during staging')
    outputs = [canonical, delta_path, base, baseline_source]
    result = dict(scene_id=scene, status='verified', rule=RULE, source=str(source),
        scene_source=str(scene_source), source_sha256=source_sha,
        scene_source_sha256=sha(scene_source), input_dependencies=input_deps,
        stage_units=dict(current_source_meters_per_unit=UsdGeom.GetStageMetersPerUnit(source_stage),
            overlay_authored_meters_per_unit=pristine.HasAuthoredMetadata('metersPerUnit'),
            coordinate_contract='world_metres_from_current_catalog_and_standard_source; no_vertex_scaling'),
        kernel_sha256=code_sha, canonical=str(canonical), canonical_sha256=sha(canonical),
        output_sha256={str(path):sha(path) for path in outputs},
        envelope_count=len(envelopes), envelopes=envelopes, edits=edits,
        protected_collider_paths=protected, static_colliders_verified=verified_static,
        preservation=preserved, previous_logic_not_reexecuted=True,
        elapsed_s=time.time()-started)
    write(receipt, result)
    return dict(scene_id=scene, status='verified', changed_colliders=len(edits),
                targets=len(envelopes), elapsed_s=result['elapsed_s'])


def angles_scene(job):
    release, scene, records = job
    release = Path(release)
    import math
    from pxr import Sdf, Usd, UsdPhysics
    from gr00t.rl.vlnverse_doors.exclusions import exclusion_for
    from gr00t.rl.vlnverse_doors.clearance_revision import verify_preserved, RESERVE_DEG, RULE
    engine = backend(release)
    import spatial_scope
    spatial_scope.OUT = engine.OUT
    directory = release / scene
    receipt = read(directory / 'clearance_status.json')
    if receipt['status'] != 'verified':
        raise ValueError('Clearance must verify before angle measurement')
    canonical = directory / 'canonical.usdc'
    rows = [dict(row, scene_usd_path=str(canonical)) for row in records if not exclusion_for(row)]
    # The wrapper root can stay byte-identical while a stronger delta changes.
    # Bind cached surfaces AND the crop index to the frozen collision inputs.
    for path,value in receipt['output_sha256'].items():
        if sha(path)!=value:
            raise ValueError('Staged collision input changed before angle measurement: '+path)
    identity=hashlib.sha256(json.dumps(receipt['output_sha256'],sort_keys=True).encode()).hexdigest()
    cache=engine.OUT/'cache'
    meta=cache/(scene+'_surfaces.json')
    if not meta.exists() or read(meta).get('append_collision_identity')!=identity:
        for suffix in ('_surfaces.npz','_surfaces.json','_sweep_scope.npz','_sweep_scope.json'):
            (cache/(scene+suffix)).unlink(missing_ok=True)
    t,g,info = engine.extract_scene(rows)
    info['append_collision_identity']=identity
    write(meta,info)
    t,g,scope = spatial_scope.crop_scene(rows,t,g,info)
    results = []
    stage = Usd.Stage.Open(str(canonical))
    limits = Sdf.Layer.FindOrOpen(str(directory / 'limits.usda'))
    stage.SetEditTarget(limits)
    for row in rows:
        path = engine.OUT / 'results' / (row['asset_id'].replace(':','_')+'.json')
        if path.exists():
            result = read(path)
            if (result['record'] != row or result['source_scene_sha256'] != info['source_sha256']
                    or result.get('angle_input_clearance_sha256') != sha(directory/'clearance.usda')
                    or result.get('angle_input_collision_identity') != identity):
                result = engine.result_for_door(row,t,g,info)
        else:
            result = engine.result_for_door(row,t,g,info)
        unresolved=[key for key,value in result['current_geometry'].items()
                    if value['status']=='unresolved_near_contact']
        if unresolved:
            queries,_=engine.prepare_queries(row,t,g,info)
            previous_min=engine.MIN_INTERVAL_DEG
            engine.MIN_INTERVAL_DEG=1e-7
            try:
                for key in unresolved:
                    result['current_geometry'][key]=engine.sweep(queries[key],with_curve=False)
            finally:
                engine.MIN_INTERVAL_DEG=previous_min
            result['limiting_category']=min(result['current_geometry'],
                key=lambda key:result['current_geometry'][key]['clear_through_deg'])
            result['refinement']=dict(minimum_interval_deg=1e-7,
                same_current_geometry_and_contact_tolerance=True,refined_categories=unresolved)
        result['angle_input_clearance_sha256'] = sha(directory/'clearance.usda')
        result['angle_input_collision_identity'] = identity
        write(path,result)
        limiting = result['current_geometry'][result['limiting_category']]
        if limiting['status'] in ('initial_contact_or_overlap','unresolved_near_contact'):
            raise ValueError('No resolved positive connected opening for '+row['asset_id'])
        bound = limiting['clear_through_deg']
        limit = math.floor(max(0., bound-RESERVE_DEG)*10)/10
        if limit <= 0.:
            raise ValueError('No positive safe limit for '+row['asset_id'])
        result['recommendation']=dict(status='authorized_asset_working_limit',
            geometric_bound_deg=bound,proposed_working_limit_deg=limit,angular_reserve_deg=RESERVE_DEG,
            mechanical_hinge_rating='unknown',scan_cap_deg=180.)
        write(path,result)
        metadata = dict(rule=RULE, max_open_angle_deg=limit, geometric_clear_through_deg=bound,
            scan_cap_deg=180., contact_tolerance_m=.00005, angular_reserve_deg=RESERVE_DEG,
            contact_interval_deg=([limiting['first_event']['lower_deg'],limiting['first_event']['upper_deg']]
                if limiting.get('first_event') else []),
            boundary_kind='first_obstruction' if limiting.get('first_event') else 'scan_lower_bound',
            mechanical_hinge_rating='unknown', evidence=str(path),
            limiting_category=result['limiting_category'])
        root = stage.GetPrimAtPath('/Root'+row['scene_mechanism_path'])
        motion = root.GetCustomDataByKey('scene_mechanism_motion')
        motion['hinge_upper_limit_deg'] = limit
        root.SetCustomDataByKey('scene_mechanism_motion',motion)
        root.SetCustomDataByKey('opening_clearance_revision',release.name)
        from gr00t.rl.robot_control.robot_collision_model import collider_boxes
        boxes=collider_boxes(stage,root,relative_to=stage.GetPrimAtPath('/Root'),omit_floors=True)
        root.SetCustomDataByKey('scene_reset_obstacles',json.dumps(
            [(name,center.tolist(),axes.tolist(),half.tolist()) for name,center,axes,half in boxes],
            separators=(',',':')))
        # JSON string retains interval arrays portably across USD dictionary types.
        root.SetCustomDataByKey('geometric_opening_limit',json.dumps(metadata,sort_keys=True))
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(str(root.GetPath())+
            root.GetCustomDataByKey('scene_hinge_joint_path')))
        if not joint:
            raise ValueError('Missing current hinge prim '+row['asset_id'])
        joint.CreateUpperLimitAttr(limit)
        row.update(max_open_angle_deg=limit, maximum_angle_basis='current_composed_scene_continuous_geometric_sweep_after_50mm_append_v1',
                   passage_geometry_possible_at_limit=limit>=float(row.get('minimum_pass_angle_deg',0.)),
                   goal_open_angle_deg=min(float(row['goal_open_angle_deg']),limit),
                   geometric_opening_limit=metadata, opening_clearance_revision=release.name)
        results.append(row)
    for row in records:
        excluded = exclusion_for(row)
        if excluded:
            root=stage.GetPrimAtPath('/Root'+row['scene_mechanism_path'])
            root.SetCustomDataByKey('target_eligibility',dict(allowed=False,permanent=True,
                reason_zh=excluded['reason_zh']))
    limits.Save()
    reopened = Usd.Stage.Open(str(canonical))
    before = Usd.Stage.Open(receipt['scene_source'])
    preserved = verify_preserved(before,reopened,receipt['edits'],motion_metadata=True)
    for row in results:
        root=reopened.GetPrimAtPath('/Root'+row['scene_mechanism_path'])
        path=str(root.GetPath())+root.GetCustomDataByKey('scene_hinge_joint_path')
        if abs(reopened.GetPrimAtPath(path).GetAttribute('physics:upperLimit').Get()-row['max_open_angle_deg'])>1e-4:
            raise ValueError('USD limit readback mismatch')
    result = dict(scene_id=scene,status='verified',doors=len(results),records=results,
                  limits_sha256=sha(directory/'limits.usda'),preservation=preserved,
                  angle_input_clearance_sha256=sha(directory/'clearance.usda'),
                  collision_input_identity=identity)
    write(directory/'angle_status.json',result)
    return dict(scene_id=scene,status='verified',doors=len(results))



def semantics_scene(job):
    release, scene, records = job
    release=Path(release)
    from gr00t.rl.vlnverse_doors.revision_semantics import refresh as refresh_scene
    from gr00t.rl.scene.collision_asset_publication import PUBLICATION_RECIPE_VERSION
    directory=release/scene
    angles=read(directory/'angle_status.json')
    if angles['status']!='verified':
        raise ValueError('Resolved angle attributes must finish before semantic identity refresh')
    clear=read(directory/'clearance_status.json')
    write(directory/'usd_status.json',dict(status='verified',release_id=release.name,
        publication_recipe_version=PUBLICATION_RECIPE_VERSION,
        revision_kind='append_current_clearance_and_angles',
        source_sha256=clear['source_sha256'],canonical_sha256=sha(directory/'canonical.usdc')))
    import faulthandler
    # Periodic cross-thread stack dumping is diagnostic instrumentation only.
    # Keep it opt-in; normal direct workers retain fatal-signal diagnostics.
    trace_seconds=float(os.environ.get('VLNVERSE_REVISION_TRACE_SECONDS','0'))
    trace=(directory/'semantic_execution_trace.log').open('a') if trace_seconds>0 else None
    if trace is not None:
        faulthandler.dump_traceback_later(trace_seconds,repeat=True,file=trace)
    try:
        result=refresh_scene(release,ROOT,scene)
    finally:
        if trace is not None:
            faulthandler.cancel_dump_traceback_later()
            trace.close()
    if not result['verified']:
        raise ValueError('New support semantic quality findings require evidence review: '+str(result['quality_findings']))
    return dict(scene_id=scene,status='verified',regions=result['semantic_regions'],
                elapsed_s=result['elapsed_s'])


def grids_scene(job):
    release,scene,records=job
    release=Path(release)
    import numpy as np
    from gr00t.rl.vlnverse_doors.candidate_catalog import build_candidate_grid
    from gr00t.rl.scene.collision_grid import CollisionGrid
    directory=release/scene
    angles=read(directory/'angle_status.json')
    rows=angles['records']
    status_path=directory/'grid_status.json'
    canonical_sha=sha(directory/'canonical.usdc')
    if status_path.exists():
        cached=read(status_path)
        if (cached.get('source_root_sha256')==canonical_sha
                and cached['input_clearance_sha256']==sha(directory/'clearance.usda')
                and cached['input_limits_sha256']==sha(directory/'limits.usda')
                and {x['asset_id'] for x in cached['grids']}=={x['asset_id'] for x in rows}
                and all(Path(x['path']).is_file() and sha(x['path'])==x['sha256'] for x in cached['grids'])):
            return dict(scene_id=scene,status='verified',doors=len(rows),reused=True)
    grids=[]
    target=release/'grids'/scene
    target.mkdir(parents=True,exist_ok=True)
    for original in rows:
        row=copy.deepcopy(original)
        path=target/(row['asset_id'].split(':',1)[1]+'.npz')
        row.update(collision_scene_usd=str(directory/'canonical.usdc'),collision_grid=str(path))
        grid=build_candidate_grid(row)
        loaded=CollisionGrid.load(path)
        if not np.array_equal(grid.occupied,loaded.occupied) or not np.array_equal(grid.lower,loaded.lower):
            raise ValueError('Grid serialization mismatch: '+row['asset_id'])
        grids.append(dict(asset_id=row['asset_id'],path=str(path),sha256=sha(path),
            shape=list(grid.occupied.shape),bounds=row.get('collision_grid_bounds_xy_m')))
    result=dict(scene_id=scene,status='verified',grids=grids,doors=len(rows),source_root_sha256=canonical_sha,
        input_clearance_sha256=sha(directory/'clearance.usda'),input_limits_sha256=sha(directory/'limits.usda'))
    write(directory/'grid_status.json',result)
    return dict(scene_id=scene,status='verified',doors=len(rows))



def prepare_scene(job):
    from gr00t.rl.vlnverse_doors.revision_kinematic_scope import complete
    release,scene,records=job
    from gr00t.rl.vlnverse_doors.revision_root_metadata import preserve
    preserve(Path(release),scene)
    complete(job)
    angles_scene(job)
    semantics_scene(job)
    grids_scene(job)
    directory=Path(release)/scene
    result=dict(scene_id=scene,status='verified',
        canonical_sha256=sha(directory/'canonical.usdc'),
        evidence_sha256={name:sha(directory/name) for name in
            ('clearance_status.json','kinematic_scope_status.json','angle_status.json',
             'semantic_status.json','grid_status.json')})
    write(directory/'prepared_status.json',result)
    return dict(scene_id=scene,status='verified')


def initialize_worker():
    import faulthandler
    faulthandler.enable()


def run_parallel(release, phase, scenes, workers):
    groups=groups_for(release,scenes)
    from gr00t.rl.vlnverse_doors.revision_kinematic_scope import complete
    function={'stage':stage_scene,'kinematic_scope':complete,'angles':angles_scene,'semantics':semantics_scene,'grids':grids_scene,'prepare':prepare_scene}[phase]
    results=[]
    scope_id=hashlib.sha256('\n'.join(sorted(groups)).encode()).hexdigest()[:12]
    progress_path=release/(phase+('_batch_'+scope_id if scenes is not None else '')+'_progress.json')
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,initializer=initialize_worker,max_tasks_per_child=1,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(function,(str(release),scene,rows)):scene for scene,rows in groups.items()}
        for future in concurrent.futures.as_completed(futures):
            try:
                item=future.result()
            except concurrent.futures.process.BrokenProcessPool as error:
                item=dict(scene_id=futures[future],status='failed',
                    error=str(error),worker_exit_codes={p.pid:p.exitcode for p in (pool._processes or {}).values()})
                write(release/(phase+'_pool_failure_'+scope_id+'.json'),item)
                print('WORKER_POOL_FAILED',json.dumps(item),flush=True)
                raise
            except Exception:
                item=dict(scene_id=futures[future],status='failed',error=traceback.format_exc())
            results.append(item)
            write(progress_path,dict(phase=phase,target_scenes=len(groups),
                finished=len(results),verified=sum(r['status']=='verified' for r in results),results=results))
            print(phase.upper(),len(results),len(groups),json.dumps(item,ensure_ascii=False),flush=True)
    if any(row['status']!='verified' for row in results):
        raise SystemExit('Revision phase failed; formal assets remain unchanged')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['freeze','stage','kinematic_scope','angles','semantics','grids','prepare','validate','publish','rollback'],required=True)
    parser.add_argument('--release',type=Path,
        default=ROOT/'door_assets/compiled_scenes/releases'/RELEASE_ID)
    parser.add_argument('--scenes',nargs='*')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    publication=args.release/'publication.json'
    if args.phase!='rollback' and publication.exists() and read(publication).get('published'):
        raise ValueError('Published releases are immutable; append a new revision directory')
    if args.phase=='freeze':
        print(json.dumps(freeze(args.release),ensure_ascii=False),flush=True)
    elif args.phase in ('validate','publish','rollback'):
        from gr00t.rl.vlnverse_doors import revision_publication
        result=getattr(revision_publication,args.phase)(args.release,ROOT)
        print(json.dumps(result,ensure_ascii=False),flush=True)
    else:
        if args.workers == 0:
            initialize_worker()
            groups = groups_for(args.release, args.scenes)
            if args.phase != 'prepare' or len(groups) != 1:
                raise ValueError('Direct worker execution requires one prepare scene')
            scene, records = next(iter(groups.items()))
            print(json.dumps(prepare_scene((str(args.release), scene, records))), flush=True)
        else:
            run_parallel(args.release,args.phase,args.scenes,args.workers)

if __name__=='__main__':
    main()
