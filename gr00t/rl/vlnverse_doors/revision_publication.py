"""Validate and transactionally publish an append-only current-asset revision."""
import copy
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    os.chown(temporary,1002,1002)
    temporary.replace(path)


def require_revision_preserved(current, proposed):
    """A legacy rebuild must never silently erase a later accepted revision."""
    revision=current.get('asset_revision')
    if not revision:
        return
    if proposed.get('asset_revision')!=revision:
        raise ValueError('Current asset revision would be lost; append to the current composition instead of rebuilding a predecessor')
    by_id={row['asset_id']:row for row in proposed['doorways']}
    for row in current['doorways']:
        other=by_id.get(row['asset_id'],{})
        for key in ('opening_clearance_revision','opening_clearance','geometric_opening_limit','max_open_angle_deg'):
            if key in row and row[key]!=other.get(key):
                raise ValueError('Current per-door revision would be overwritten: '+row['asset_id']+':'+key)


def _tree(root):
    return {str(p.relative_to(root)):sha(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and 'derived' not in p.relative_to(root).parts}


def _dependencies(stage):
    return {layer.realPath:sha(layer.realPath) for layer in stage.GetUsedLayers()
            if layer.realPath and Path(layer.realPath).is_file()}


def verify_physics_dependencies(checked, expected):
    if not expected or checked.get('scene_dependencies') != expected:
        raise ValueError('Stale or incomplete composed dependency identity in actual PhysX validation')


def verify_candidate_inputs(records, envelopes, snapshot_root):
    """Bind the metadata basis to the accepted candidate identity and snapshot.

    Only metadata is read here; current composed USD supplies panel geometry.
    The frozen catalog already contains the accepted candidate hashes.
    """
    dependencies, snapshots = {}, {}
    for record in records:
        source = Path(record['native_candidate_result'])
        expected = record.get('native_candidate_sha256')
        if not expected or sha(source) != expected:
            raise ValueError('Current native candidate input changed: '+record['asset_id'])
        envelope = envelopes.get(record['asset_id'])
        if envelope is not None:
            basis = read(source)['initial_clearance']['basis']
            if basis != envelope['basis']:
                raise ValueError('Clearance envelope differs from accepted candidate basis: '+record['asset_id'])
        snapshot = (Path(snapshot_root)/record['scene_id']/
                    (record['asset_id'].split(':', 1)[1]+'.json'))
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not snapshot.exists():
            shutil.copy2(source, snapshot)
        if sha(snapshot) != expected or sha(source) != expected:
            raise ValueError('Immutable native candidate input snapshot changed: '+record['asset_id'])
        dependencies[str(source)] = expected
        snapshots[str(snapshot)] = expected
    return dict(dependencies=dependencies, snapshots=snapshots)


def validate(release, source_root):
    from pxr import Usd, UsdPhysics
    from .exclusions import EXCLUDED_DOORS, annotate_catalog
    from .revision_angle_validation import verify_witnesses
    from .revision_root_metadata import verify as verify_root_metadata
    release,source_root=Path(release),Path(source_root)
    manifest=read(release/'source_manifest.json')
    catalog_path=source_root/'door_assets/runtime_doorways.json'
    if sha(catalog_path)!=manifest['original_catalog_sha256']:
        raise ValueError('Current catalog changed during preparation; rebase rather than overwrite')
    original=read(release/'original_catalog.json')
    catalog=copy.deepcopy(original)
    groups={}
    for row in catalog['doorways']:
        groups.setdefault(row['scene_id'],[]).append(row)
    if len(groups)!=260 or len(catalog['doorways'])!=1187:
        raise ValueError('Incomplete release inventory')
    measured=set()
    scene_checks=[]
    updated_rows={}
    witness_count=0;maximum_witness_error=0.;maximum_bracket=0.
    for scene,old_rows in groups.items():
        directory=release/scene
        verify_root_metadata(release,scene)
        scope=read(directory/'kinematic_scope_status.json')
        if scope.get('status')!='verified' or scope.get('scope_role_version')!='current_runtime_kinematic_ownership_v2':
            raise ValueError('Static kinematic scope incomplete: '+scene)
        clear,angles,grids,semantics=(read(directory/name) for name in
            ('clearance_status.json','angle_status.json','grid_status.json','semantic_status.json'))
        if any(item['status']!='verified' for item in (clear,angles,grids)) or semantics.get('verified') is not True:
            raise ValueError('Unverified scene stage: '+scene)
        if any(sha(path)!=value for path,value in clear['output_sha256'].items()):
            raise ValueError('Frozen scene or collision delta changed: '+scene)
        if any(sha(path)!=value for path,value in clear['input_dependencies'].items()):
            raise ValueError('Current input dependency changed: '+scene)
        if (clear['source_sha256']!=sha(clear['source'])
                or clear['source_sha256']!=sha(directory/'original_source.usd')):
            raise ValueError('Current source or backup changed: '+scene)
        if (angles['angle_input_clearance_sha256']!=sha(directory/'clearance.usda')
                or angles['limits_sha256']!=sha(directory/'limits.usda')
                or grids['input_clearance_sha256']!=sha(directory/'clearance.usda')
                or grids['input_limits_sha256']!=sha(directory/'limits.usda')):
            raise ValueError('Stale per-scene evidence: '+scene)
        canonical=directory/'canonical.usdc'
        digest=sha(canonical)
        if grids.get('source_root_sha256')!=digest or scope['canonical_after_sha256']!=digest:
            raise ValueError('Stale scope/grid composition identity: '+scene)
        if (semantics['canonical_sha256']!=digest
                or semantics['source_files']!=_tree(source_root/scene/'support_semantics')
                or semantics['output_files']!=_tree(directory/'support_semantics')):
            raise ValueError('Stale support semantic evidence: '+scene)
        stage=Usd.Stage.Open(str(canonical))
        deps=_dependencies(stage)
        if str(Path(clear['source'])) in deps:
            raise ValueError('New scene still references its mutable current entry; publishing would create a cycle: '+scene)
        grid_by_id={row['asset_id']:row for row in grids['grids']}
        envelope_by_id={row['asset_id']:row for row in clear['envelopes']}
        expected={row['asset_id'] for row in old_rows}-set(EXCLUDED_DOORS)
        if ({row['asset_id'] for row in angles['records']}!=expected
                or set(grid_by_id)!=expected or set(envelope_by_id)!=expected):
            raise ValueError('Missing eligible target or banned target included: '+scene)
        auxiliary = verify_candidate_inputs(old_rows, envelope_by_id, release/'candidate_inputs')
        for row in angles['records']:
            asset=row['asset_id']
            if asset in measured:
                raise ValueError('Duplicate measured target')
            measured.add(asset)
            evidence=read(row['geometric_opening_limit']['evidence'])
            if evidence['source_scene_sha256']!=digest:
                raise ValueError('Angle evidence predates current composed clearance: '+asset)
            witness=verify_witnesses(evidence,row)
            witness_count+=witness['witnesses']
            maximum_witness_error=max(maximum_witness_error,witness['maximum_surface_error_m'])
            maximum_bracket=max(maximum_bracket,witness['maximum_contact_bracket_width_deg'])
            limit=float(row['max_open_angle_deg'])
            bound=evidence['current_geometry'][evidence['limiting_category']]
            if (not 0.<limit<=179.5 or limit>bound['clear_through_deg']-.5+1e-7
                    or bound['status'] in ('initial_contact_or_overlap','unresolved_near_contact')):
                raise ValueError('Unsupported safe limit: '+asset)
            legacy=stage.GetPrimAtPath(row['source_prim'])
            if not legacy or legacy.IsActive():
                raise ValueError('Replaced source door must remain inactive: '+asset)
            root=stage.GetPrimAtPath('/Root'+row['scene_mechanism_path'])
            joint_path=str(root.GetPath())+root.GetCustomDataByKey('scene_hinge_joint_path')
            if (abs(root.GetCustomDataByKey('scene_mechanism_motion')['hinge_upper_limit_deg']-limit)>1e-4
                    or abs(stage.GetPrimAtPath(joint_path).GetAttribute('physics:upperLimit').Get()-limit)>1e-4):
                raise ValueError('Catalog / USD limit mismatch: '+asset)
            # Also check the live dynamic variant, without saving a variant change.
            stage.SetEditTarget(stage.GetSessionLayer())
            variant=root.GetVariantSet('mechanismPhysics')
            previous=variant.GetVariantSelection()
            variant.SetVariantSelection('dynamic')
            dynamic=stage.GetPrimAtPath(joint_path)
            if not dynamic.IsActive() or abs(dynamic.GetAttribute('physics:upperLimit').Get()-limit)>1e-4:
                raise ValueError('Dynamic variant lost per-door limit: '+asset)
            variant.SetVariantSelection(previous)
            grid=grid_by_id[asset]
            if sha(grid['path'])!=grid['sha256']:
                raise ValueError('Changed grid: '+asset)
            revised=copy.deepcopy(row)
            source=str(source_root/scene/'start_result_navigation.usd')
            revised.update(source_usd=source,scene_usd_path=source,collision_scene_usd=source,
                source_root_sha256=digest,collision_grid=grid['path'],
                opening_clearance=envelope_by_id[asset],
                scene_revision_dependencies=deps)
            if grid['bounds'] is not None:
                revised['collision_grid_bounds_xy_m']=grid['bounds']
            updated_rows[asset]=revised
        for row in old_rows:
            if row['asset_id'] in EXCLUDED_DOORS:
                revised=copy.deepcopy(row)
                source=str(source_root/scene/'start_result_navigation.usd')
                revised.update(source_usd=source,scene_usd_path=source,collision_scene_usd=source,
                               source_root_sha256=digest,scene_revision_dependencies=deps)
                updated_rows[row['asset_id']]=revised
        scene_checks.append(dict(scene_id=scene,source=clear['source'],
            before_sha256=clear['source_sha256'],canonical=str(canonical),after_sha256=digest,
            eligible_targets=len(expected),modified_colliders=len(clear['edits']),
            dependencies=deps,semantics_input_files=semantics['source_files'],
            auxiliary_input_dependencies=auxiliary['dependencies'],
            auxiliary_input_snapshots=auxiliary['snapshots'],
            semantics_output_files=semantics['output_files'],
            evidence_sha256={name:sha(directory/name) for name in
                ('clearance_status.json','angle_status.json','grid_status.json','semantic_status.json')}))
        print('VALIDATED_SCENE',scene,len(expected),flush=True)
    expected_ids={row['asset_id'] for row in original['doorways']}-set(EXCLUDED_DOORS)
    if measured!=expected_ids or len(measured)!=1185:
        raise ValueError('Full 1185-target evidence missing')
    catalog['doorways']=[updated_rows[row['asset_id']] for row in original['doorways']]
    catalog=annotate_catalog(catalog)
    catalog.update(compiled_scene_release=str(release),opening_clearance_rule=manifest['rule'],
        asset_revision=dict(release_id=manifest['release_id'],release_path=str(release),
            parent_catalog_sha256=manifest['original_catalog_sha256'],
            parent_compiled_scene_release=original['compiled_scene_release'],
            kind='append_current_clearance_and_per_door_geometric_limits'))
    policy_path=source_root/'door_assets/ASSET_POLICY.json'
    if sha(policy_path)!=manifest['original_asset_policy_sha256']:
        raise ValueError('Current asset policy changed during preparation')
    policy=read(release/'original_asset_policy.json')
    policy['active_asset_revision']=copy.deepcopy(catalog['asset_revision'])
    policy['eligible_target_sha256']=catalog['eligible_target_sha256']
    policy['opening_clearance_rule']=manifest['rule']
    policy['door_limits']='asset_owned_USD_hinge_upperLimit_and_catalog_max_open_angle_deg; geometric_limits_with_0.5deg_reserve; mechanical_rating_unknown'
    policy['ancestor_layers']='immutable_dependencies_and_audit_only; never_an_alternative_current_geometry_input'
    write(release/'prepared_asset_policy.json',policy)
    write(release/'prepared_catalog.json',catalog)
    result=dict(passed=True,published=False,eligible_targets=1185,inventory_doors=1187,
        native_candidate_inputs_verified=sum(len(s['auxiliary_input_dependencies']) for s in scene_checks),
        scenes=scene_checks,source_catalog_sha256=sha(catalog_path),
        prepared_catalog_sha256=sha(release/'prepared_catalog.json'),
        original_asset_policy_sha256=sha(policy_path),
        prepared_asset_policy_sha256=sha(release/'prepared_asset_policy.json'),
        rule=manifest['rule'],validated_at=time.time(),
        numeric_validation=dict(first_event_and_initial_witnesses=witness_count,
            maximum_surface_error_m=maximum_witness_error,maximum_contact_bracket_width_deg=maximum_bracket),
        source_manifest_sha256=sha(release/'source_manifest.json'))
    write(release/'prepublication_validation.json',result)
    return result


def _replace_file(source,destination):
    source,destination=Path(source),Path(destination)
    temporary=destination.with_suffix(destination.suffix+'.publishing')
    shutil.copy2(source,temporary)
    os.chown(temporary,1002,1002)
    os.replace(temporary,destination)


def _rollback_locked(release,source_root, *, check_current=True):
    release,source_root=Path(release),Path(source_root)
    transaction=read(release/'publication_transaction.json')
    checks={row['scene_id']:row for row in read(release/'prepublication_validation.json')['scenes']}
    catalog_path=source_root/'door_assets/runtime_doorways.json'
    policy_path=source_root/'door_assets/ASSET_POLICY.json'
    if check_current and transaction.get('policy_replaced'):
        if sha(policy_path) not in (sha(release/'prepared_asset_policy.json'),sha(release/'original_asset_policy.json')):
            raise ValueError('Current asset policy has later changes; rollback must preserve them')
    if check_current and transaction.get('catalog_replaced'):
        if sha(catalog_path) not in (sha(release/'prepared_catalog.json'),sha(release/'original_catalog.json')):
            raise ValueError('Current catalog has later changes; rollback must not overwrite them')
    if check_current:
        # Validate ALL potential conflicts before the first rollback mutation.
        for scene in transaction['scenes_started']:
            row=checks[scene]
            current=source_root/scene/'start_result_navigation.usd'
            if sha(current) not in (row['before_sha256'],row['after_sha256']):
                raise ValueError('Current scene has later changes: '+scene)
            previous=source_root/scene/('support_semantics.previous_'+release.name)
            semantic=source_root/scene/'support_semantics'
            if previous.exists() and semantic.exists() and _tree(semantic) not in (row['semantics_output_files'],row.get('semantics_input_files',{})):
                raise ValueError('Current semantics has later changes: '+scene)
    for scene in reversed(transaction['scenes_started']):
        row=checks[scene]
        current=source_root/scene/'start_result_navigation.usd'
        if check_current and sha(current) not in (row['before_sha256'],row['after_sha256']):
            raise ValueError('Current scene has later changes: '+scene)
        _replace_file(release/scene/'original_source.usd',current)
        previous=source_root/scene/('support_semantics.previous_'+release.name)
        semantic=source_root/scene/'support_semantics'
        if previous.exists():
            if semantic.exists():
                if check_current and _tree(semantic) not in (row['semantics_output_files'],row.get('semantics_input_files',{})):
                    raise ValueError('Current semantics has later changes: '+scene)
                shutil.rmtree(semantic)
            previous.rename(semantic)
    for row in checks.values():
        temporary=source_root/row['scene_id']/('support_semantics.publishing_'+release.name)
        if temporary.exists():
            shutil.rmtree(temporary)
    if transaction.get('catalog_replaced'):
        _replace_file(release/'original_catalog.json',catalog_path)
    if transaction.get('policy_replaced'):
        _replace_file(release/'original_asset_policy.json',policy_path)
    transaction.update(status='rolled_back',rolled_back_at=time.time())
    write(release/'publication_transaction.json',transaction)


def normalize_ownership(root):
    for path in [Path(root),*Path(root).rglob('*')]:
        if not path.is_symlink():
            os.chown(path,1002,1002)


def _publish_locked(release,source_root):
    release,source_root=Path(release),Path(source_root)
    validation=read(release/'prepublication_validation.json')
    manifest=read(release/'source_manifest.json')
    catalog_path=source_root/'door_assets/runtime_doorways.json'
    if (validation.get('passed') is not True or sha(catalog_path)!=validation['source_catalog_sha256']
            or sha(release/'prepared_catalog.json')!=validation['prepared_catalog_sha256']
            or sha(release/'source_manifest.json')!=validation['source_manifest_sha256']):
        raise ValueError('Publication inputs changed after verification')
    if (sha(source_root/'door_assets/ASSET_POLICY.json')!=validation['original_asset_policy_sha256']
            or sha(release/'prepared_asset_policy.json')!=validation['prepared_asset_policy_sha256']):
        raise ValueError('Asset policy changed after verification')
    unit=read(release/'unit_validation.json')
    physics=read(release/'physx_validation.json')
    if unit.get('passed') is not True or physics.get('passed') is not True:
        raise ValueError('Required unit / actual PhysX validation incomplete')
    if {row['scene_id'] for row in physics.get('checks', [])} != {
            'kujiale_0003', 'kujiale_0063', 'kujiale_0011'}:
        raise ValueError('Required PhysX sample scenes incomplete')
    from pxr import Usd
    for checked in physics.get('checks',[]):
        directory=release/checked['scene_id']
        verify_physics_dependencies(checked, _dependencies(Usd.Stage.Open(str(directory/'canonical.usdc'))))
        if (checked['canonical_sha256']!=sha(directory/'canonical.usdc')
                or checked['clearance_sha256']!=sha(directory/'clearance.usda')
                or checked['limits_sha256']!=sha(directory/'limits.usda')):
            raise ValueError('Stale actual PhysX validation')
    repository=Path(__file__).resolve().parents[3]
    if any(sha(repository/path)!=value for path,value in unit.get('code_sha256',{}).items()):
        raise ValueError('Validated implementation changed before publish')
    for scene in validation['scenes']:
        if (sha(scene['source'])!=scene['before_sha256']
                or sha(scene['canonical'])!=scene['after_sha256']
                or any(sha(p)!=value for p,value in scene['dependencies'].items())
                or any(sha(p)!=value for p,value in scene['auxiliary_input_dependencies'].items())
                or any(sha(p)!=value for p,value in scene['auxiliary_input_snapshots'].items())
                or _tree(source_root/scene['scene_id']/'support_semantics')!=scene['semantics_input_files']
                or _tree(release/scene['scene_id']/'support_semantics')!=scene['semantics_output_files']):
            raise ValueError('Scene or maintained semantics changed before publish: '+scene['scene_id'])
    normalize_ownership(release)
    transaction=dict(status='publishing',scenes_started=[],catalog_replaced=False,policy_replaced=False,
                     started_at=time.time(),source_catalog_sha256=sha(catalog_path))
    write(release/'publication_transaction.json',transaction)
    try:
        for item in validation['scenes']:
            scene=item['scene_id']
            directory=source_root/scene
            semantic=directory/'support_semantics'
            if (sha(directory/'start_result_navigation.usd')!=item['before_sha256']
                    or any(sha(p)!=value for p,value in item['auxiliary_input_dependencies'].items())
                    or _tree(semantic)!=item['semantics_input_files']):
                raise ValueError('Scene changed during publication; preserve later edits: '+scene)
            previous=directory/('support_semantics.previous_'+release.name)
            temporary=directory/('support_semantics.publishing_'+release.name)
            if previous.exists() or temporary.exists():
                raise ValueError('Unfinished scene transaction: '+scene)
            shutil.copytree(release/scene/'support_semantics',temporary)
            normalize_ownership(temporary)
            transaction['scenes_started'].append(scene)
            write(release/'publication_transaction.json',transaction)
            semantic.rename(previous)
            temporary.rename(semantic)
            _replace_file(item['canonical'],directory/'start_result_navigation.usd')
        transaction['catalog_replaced']=True
        write(release/'publication_transaction.json',transaction)
        _replace_file(release/'prepared_catalog.json',catalog_path)
        transaction['policy_replaced']=True
        write(release/'publication_transaction.json',transaction)
        _replace_file(release/'prepared_asset_policy.json',source_root/'door_assets/ASSET_POLICY.json')
        # Exercise current official catalog and dependency checks before commit.
        from .final_selection import load_final_catalog
        from .runtime import resolve_records, catalog_candidates
        active=load_final_catalog()
        resolve_records(copy.deepcopy(active['doorways']),expand_furniture_contents=False)
        if len(active['doorways'])!=1185:
            raise ValueError('Published active target count mismatch')
        counts={motion:len(catalog_candidates(active,motion)) for motion in ('push','pull')}
        for item in validation['scenes']:
            source=source_root/item['scene_id']/'start_result_navigation.usd'
            if sha(source)!=item['after_sha256']:
                raise ValueError('Published source mismatch')
        transaction.update(status='committed',committed_at=time.time())
        write(release/'publication_transaction.json',transaction)
        result=dict(published=True,passed=True,release_id=manifest['release_id'],
            inventory_doors=1187,eligible_targets=1185,scenes=260,collection_pools=counts,
            catalog_sha256=sha(catalog_path),validation_sha256=sha(release/'prepublication_validation.json'),
            physically_smoked_scope=physics.get('scope'),transaction='committed',
            previous_scene_compositions_retained=True,rollback='--phase rollback on this release; refuses later conflicting changes')
        write(release/'publication.json',result)
        return result
    except BaseException as publication_error:
        transaction['publication_failure']=repr(publication_error)
        write(release/'publication_transaction.json',transaction)
        try:
            _rollback_locked(release,source_root,check_current=True)
        except ValueError as conflict:
            transaction.update(status='rollback_blocked_by_later_changes',rollback_conflict=str(conflict))
            write(release/'publication_transaction.json',transaction)
            raise
        raise


@contextmanager
def _publication_lock(source_root):
    import fcntl
    path=Path(source_root)/'door_assets/.asset_revision_publication.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as lock:
        os.chown(path,1002,1002)
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another asset publication/rollback is active; retain prepared results and retry') from error
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN)


def publish(release,source_root):
    with _publication_lock(source_root):
        return _publish_locked(release,source_root)


def rollback(release,source_root, *, check_current=True):
    with _publication_lock(source_root):
        return _rollback_locked(release,source_root,check_current=check_current)
