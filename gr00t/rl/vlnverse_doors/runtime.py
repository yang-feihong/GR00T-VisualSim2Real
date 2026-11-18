"""Configure exactly one measured door per environment, preserving native yaw."""
import copy
import math
from pathlib import Path

from gr00t.rl.vlnverse_doors.catalog import SCHEMA


def scene_door_exclusions(record):
    paths = [record['source_prim']]
    if record.get('scene_mechanism_path'):
        paths.append('/Root' + record['scene_mechanism_path'])
    paths.extend(record.get('runtime_removed_prims', ()))
    return tuple(paths)


def grouped_doorway_records(candidates, seeds):
    """Choose the grouped scene first, then its target door per episode seed."""
    from legged_gym.utils.episode_rng import stream_seed
    from gr00t.rl.simulator.isaacsim.vlnverse_selection import scene_selection_metadata, select_scene_key

    by_scene = {}
    for record in sorted(candidates, key=lambda item: (item['scene_id'], item['id'])):
        by_scene.setdefault(record['scene_id'], []).append(record)
    records = []
    for seed in seeds:
        selection = scene_selection_metadata(seed)
        scene_id = select_scene_key(by_scene, seed)
        members = by_scene[scene_id]
        record = copy.deepcopy(members[stream_seed(seed, 'vlnverse_doorway') % len(members)])
        record['scene_selection'] = selection
        records.append(record)
    return records


def robot_side(record, motion):
    positive_push = record['door_open_io'] == 'in'
    positive = positive_push if motion == 'push' else not positive_push
    return 'positive_x' if positive else 'negative_x'


def catalog_candidates(data,motion,doorway_id=None,scene_id=None):
    """Select verified interior doors; explicit IDs only relax motion validation.

    Entrance/exterior and unclassified doors stay in the asset inventory, but
    are not task candidates. A global fallback plane is not an interior floor.
    Historical replay uses its recorded assets rather than this task selector.
    """
    policy = None
    if data.get('selection_contract') == 'user_final_1187_v1':
        from .pull_sampling import door_sampling_policy
        policy = door_sampling_policy(motion)
        if not set(policy).issubset({r['asset_id'] for r in data['doorways']}):
            raise ValueError('Collection pool contains doors outside the formal catalog')
    selected = [record for record in data['doorways']
            if (policy is None or record['asset_id'] in policy)
            and record.get('task_environment',{}).get('classification')=='interior'
            and (doorway_id is None or record['id']==doorway_id)
            and (scene_id is None or record['scene_id']==scene_id)
            and (doorway_id is not None or scene_id is not None
                 or motion in record.get('enabled_motions',('push','pull')))]
    if policy is not None:
        selected = copy.deepcopy(selected)
        for record in selected:
            record['runtime_removed_prims'] = list(policy[record['asset_id']])
            record['door_sampling_policy'] = 'door_task_sampling_policy_v1'
    return selected


def recorded_motion(record,provenance):
    """Recover pre-metadata trial motion from the recorded initial heading."""
    if record.get('task_motion') in ('push','pull'):
        return record['task_motion']
    w,x,y,z=provenance['initial_root_pose_w'][3:7]
    heading=(1.-2.*(y*y+z*z),2.*(w*z+x*y))
    normal=record['normal_xy']
    positive=heading[0]*normal[0]+heading[1]*normal[1]<0.
    return 'push' if positive==(record['door_open_io']=='in') else 'pull'


def resolve_records(records, *, expand_furniture_contents=True):
    """Resolve portable catalog entries and rebuild missing collision caches."""
    import os
    repository=Path(__file__).resolve().parents[3]
    source_root=Path(os.environ.get('VLNVERSE_SCENES_ROOT','/datasets/vlnverse_scenes'))
    source_hashes = {}
    for record in records:
        if not record.get('native_candidate_result'):
            raise ValueError('VLNVerse runtime requires an adapted native candidate: '+record.get('id','<unknown>'))
        candidate=Path(record['native_candidate_result'])
        record['native_candidate_result']=str(candidate if candidate.is_absolute() else repository/candidate)
        source=Path(record['source_usd'])
        if not source.is_absolute():
            source=source_root/source
        if not source.is_file():
            raise FileNotFoundError(f'VLNVerse source scene missing: {source}; set VLNVERSE_SCENES_ROOT')
        import hashlib
        expected=record.get('source_root_sha256')
        if expected:
            if source not in source_hashes:
                source_hashes[source] = hashlib.sha256(source.read_bytes()).hexdigest()
            if source_hashes[source] != expected:
                raise ValueError('Source USD changed; remeasure doorway catalog: '+str(source))
        record['source_usd']=str(source)
        if expand_furniture_contents and record.get('runtime_removed_prims'):
            from .furniture_contents import expand_furniture_removals
            initial = record.get('runtime_furniture_cleanup', {}).get(
                'initial_removed_prims', record['runtime_removed_prims'])
            expanded = expand_furniture_removals(source, initial)
            record['runtime_removed_prims'] = list(expanded)
            record['runtime_furniture_cleanup'] = dict(
                schema='supported_furniture_contents_v1', initial_removed_prims=list(initial),
                additional_removed_prims=sorted(set(expanded) - set(initial)))
        if record.get('scene_usd_path'):
            scene = Path(record['scene_usd_path'])
            record['scene_usd_path'] = str(scene if scene.is_absolute() else source_root / scene)
            if not Path(record['scene_usd_path']).is_file():
                raise FileNotFoundError(record['scene_usd_path'])
            record['collision_scene_usd'] = record['scene_usd_path']
        grid=Path(record['collision_grid'])
        if not grid.is_absolute():
            grid=repository/grid
        if not grid.is_file():
            from .candidate_catalog import build_candidate_grid
            record['collision_grid']=str(grid)
            build_candidate_grid(record)
        record['collision_grid']=str(grid)
    return records


def configure_scene(cfg,args):
    from legged_gym.envs.manip_loco.training_doorman_scene import build_training_doorman_door_cfg
    from legged_gym.utils.episode_rng import stream_seed
    seeds=list(args.episode_seeds) if args.episode_seeds else [int(args.seed)+i for i in range(int(args.num_envs))]
    recorded=getattr(args,'vlnverse_source_doorways',None)
    if recorded is not None:
        if len(recorded)!=len(seeds):
            raise ValueError('Recorded doorways must match replay environment count')
        records=copy.deepcopy(recorded)
    else:
        from .final_selection import load_final_catalog
        data=load_final_catalog(args.doorway_catalog)
        if data.get('schema') != SCHEMA: raise ValueError('Unsupported doorway catalog schema')
        motion=args.door_motion or ('pull' if args.doorman_door_open_io=='out' else 'push')
        candidates=catalog_candidates(data,motion,args.doorway_id,args.door_scene_id)
        if not candidates: raise ValueError('No verified interior doorway matches the requested filters; exterior/entrance and unclassified doors are excluded from tasks')
        records=grouped_doorway_records(candidates,seeds)
    # Recorded replay must retain exactly the historical scene overlay.
    snapshots=getattr(args,'doorman_source_asset_snapshots',None)
    records=resolve_records(records, expand_furniture_contents=recorded is None and snapshots is None)
    if snapshots is not None and len(snapshots)!=len(records):
        raise ValueError('Door snapshots must match replay environment count')
    if recorded is None and snapshots is None:
        from gr00t.rl.vlnverse_doors.dimensions import enrich_records
        enrich_records(records)
        if bool(cfg.doorman_randomize_robot_init):
            from .initialization import prepare_initialized_records
            records = prepare_initialized_records(records, candidates, seeds, cfg, motion)
    groups_by_side={}
    initial_root_states=[]
    compiled = any(r.get('scene_mechanism_path') for r in records)
    if compiled and not all(r.get('scene_mechanism_path') for r in records):
        raise ValueError('A batch cannot mix legacy generated and compiled scene doors')
    for row,(seed,r) in enumerate(zip(seeds,records)):
        yaw=r['yaw_rad']; q=(math.cos(yaw/2),0.,0.,math.sin(yaw/2))
        door=build_training_doorman_door_cfg(1,r['hinge_side'],physics_only=bool(args.disable_rgb_cameras),door_open_io=r['door_open_io'])
        asset=copy.deepcopy(door.spawn.assets_cfg[0])
        for name,value in dict(articulation_root_name='root_'+r['hinge_side'],
                               random_seed=stream_seed(seed,'door_physics'),visual_random_seed=stream_seed(seed,'door_visual'),
                               rand_door_width=r['door_width_m'],rand_door_height=r['door_height_m'],
                               add_walls=False,add_floors=False,add_lights=False,
                               frame_side_width_m=r.get('frame_side_width_m',.035),
                               frame_top_height_m=r.get('frame_top_height_m',.035),
                               panel_thickness_m=r.get('panel_thickness_m',.04),
                               fitted_hinge_local_m=tuple(r['fitted_hinge_local_m']) if 'fitted_hinge_local_m' in r else None,
                               source_frame_geometry=copy.deepcopy(r) if r.get('dimension_policy') else None,
                               hinge_upper_limit_deg=r['max_open_angle_deg'],
                               fitted_position=tuple(r['center']),fitted_orientation=q).items(): setattr(asset,name,value)
        from .native_install import configure_native_asset,load_native_binding
        binding,checkpoint=load_native_binding(r)
        configure_native_asset(asset,r,binding,checkpoint)
        if snapshots is not None and not compiled:
            asset.source_asset_snapshot=copy.deepcopy(snapshots[row])
        door.spawn.assets_cfg=[asset]
        door.init_state.pos=tuple(r['center']); door.init_state.rot=q
        side=r['hinge_side']
        if side not in groups_by_side:
            groups_by_side[side]=(door,[])
        else:
            groups_by_side[side][0].spawn.assets_cfg.append(asset)
        groups_by_side[side][1].append(row)
        initial_root_states.append(tuple(door.init_state.pos)+tuple(door.init_state.rot)+
                                   tuple(door.init_state.lin_vel)+tuple(door.init_state.ang_vel))
    # Match the existing Doorman batching contract: exclude inherited inactive
    # opposite-side doors from SDK template discovery and PhysX view creation.
    for side, (door, env_ids) in groups_by_side.items():
        env_pattern="|".join(map(str,env_ids))
        if compiled:
            parents = {str(Path(records[row]['scene_mechanism_path']).parent) for row in env_ids}
            roots = {records[row]['scene_articulation_root'] for row in env_ids}
            if len(parents) != 1 or len(roots) != 1:
                raise ValueError('Compiled articulation groups require compatible asset hierarchies')
            door.prim_path=f"/World/envs/env_({env_pattern})/VlnverseScene{parents.pop()}/.*"
            door.articulation_root_prim_path = roots.pop()
            door.spawn = None
        else:
            door.prim_path=f"/World/envs/env_({env_pattern})/door_{side}"
    cfg.doorman_door_groups=list(groups_by_side.values())
    cfg.doorman_initial_root_states=initial_root_states
    cfg.vlnverse_doorways=records
    cfg.vlnverse_episode_seeds=seeds
    if compiled:
        cfg.scene_mechanism_snapshots = snapshots
        cfg.scene_mechanism_targets = [f'/World/envs/env_{row}/VlnverseScene' + r['scene_mechanism_path']
                                       for row, r in enumerate(records)]
    cfg.vlnverse_door_motion=args.door_motion or ('pull' if args.doorman_door_open_io=='out' else 'push')
    for record in records:
        record['task_motion']=cfg.vlnverse_door_motion
    cfg.scene.env_spacing=max(float(cfg.scene.env_spacing),40.)
    cfg.scene.replicate_physics=False
    args.vlnverse_doorways=records
