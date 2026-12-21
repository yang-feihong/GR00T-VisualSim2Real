"""Reuse maintained support checks, preserving later sampling-policy holds.

Device arguments change execution placement only; the maintained kernels and
criteria are unchanged. Prior evidence is archived under its original identity,
never relabeled as a measurement of the revised scene.
"""
import functools
import json
from pathlib import Path
import shutil


def _prepared_footprint_query(query, obstacles, xy, width, *, index_cache=None):
    """Evaluate the same intersects predicate on indexed union components.

    A footprint intersects a union iff it intersects at least one component.
    STRtree only selects candidates; its exact GEOS intersects predicate is
    unchanged. Invalid input retains the maintained query's behavior.
    """
    import numpy as np
    import shapely
    xy = np.asarray(xy)
    if obstacles.is_empty:
        return np.ones(len(xy), dtype=bool)
    cache = index_cache if index_cache is not None else {}
    key = id(obstacles)
    if key not in cache:
        tree = shapely.STRtree(shapely.get_parts(obstacles)) if shapely.is_valid(obstacles) else None
        cache[key] = (obstacles, tree)
    tree = cache[key][1]
    if tree is None:
        return query(obstacles, xy, width)
    half = width / 2
    footprints = shapely.box(xy[:, 0]-half, xy[:, 1]-half,
                            xy[:, 0]+half, xy[:, 1]+half)
    pairs = tree.query(footprints, predicate='intersects')
    free = np.ones(len(xy), dtype=bool)
    free[pairs[0]] = False
    return free


def _rebuild_with_current_review_identity(rebuild, directory, *args, **kwargs):
    """Do not advertise a review deliberately invalidated by the rebuild.

    The prior review remains in prior_semantic_policy; neither its source
    binding nor its decisions are relabeled as fresh measurement evidence.
    """
    result = rebuild(directory, *args, **kwargs)
    directory = Path(directory)
    if not (directory / 'sampling_review.json').exists():
        publication_path = directory / 'publication.json'
        publication = json.loads(publication_path.read_text())
        if publication.pop('sampling_review_sha256', None) is not None:
            from gr00t.rl.scene.support_semantics_publication import write_json
            write_json(publication_path, publication)
    return result


def _family(row):
    return row.get('room_id'),row.get('anchor_id'),row.get('relation')


def refresh(release, source_root, scene):
    from gr00t.rl.scene import collision_semantics_refresh as maintained
    from gr00t.rl.scene import source_support_geometry, semantic_support_geometry
    from gr00t.rl.scene import support_surface_exposure, support_reference_clearance
    from gr00t.rl.scene import support_semantics_builder
    from gr00t.rl.scene import architectural_support_semantics
    from gr00t.rl.scene.support_sampling_admission import write_admission, admitted_entries
    from gr00t.rl.scene.support_semantics_publication import validate
    release,source_root=Path(release),Path(source_root)
    original=source_root/scene/'support_semantics'
    directory=release/scene/'support_semantics'
    prior_index=json.loads((original/'semantic_index.json').read_text())
    holds_path=original/'sampling_holds.json'
    prior_holds=json.loads(holds_path.read_text()) if holds_path.exists() else {'holds':{}}
    archive=release/scene/'prior_semantic_policy'
    archive.mkdir(exist_ok=True)
    for name in ('sampling_holds.json','sampling_review.json','sampling_admission.json',
                 'region_quality.json','semantic_index.json','publication.json'):
        source=original/name
        if source.exists() and not (archive/name).exists():
            shutil.copy2(source,archive/name)
    old_rows={row['id']:row for row in prior_index['semantics']}
    configurations=[(source_support_geometry,'read_source_support'),
                    (semantic_support_geometry,'read_semantic_support'),
                    (support_surface_exposure,'prepare_surface_exposure'),
                    (support_reference_clearance,'prepare_reference_clearance')]
    saved=[]
    try:
        footprint = architectural_support_semantics.reference_footprint_free
        saved.append((architectural_support_semantics, 'reference_footprint_free', footprint))
        architectural_support_semantics.reference_footprint_free = functools.partial(
            _prepared_footprint_query, footprint, index_cache={})
        rebuild = support_semantics_builder.rebuild_semantics
        saved.append((support_semantics_builder, 'rebuild_semantics', rebuild))
        support_semantics_builder.rebuild_semantics = functools.partial(
            _rebuild_with_current_review_identity, rebuild)
        for module,name in configurations:
            function=getattr(module,name)
            saved.append((module,name,function))
            setattr(module,name,functools.partial(function,device='cuda:0'))
        result=maintained.refresh_scene(release,source_root,scene)
    finally:
        for module,name,function in saved:
            setattr(module,name,function)
    fresh=json.loads((directory/'semantic_index.json').read_text())
    new_rows={row['id']:row for row in fresh['semantics']}
    family={}
    for row in fresh['semantics']:
        family.setdefault(_family(row),[]).append(row['id'])
    inherited={}
    mapping=[]
    for key,reason in prior_holds['holds'].items():
        if key not in old_rows:
            raise ValueError('Current maintained sampling hold lacks its semantic identity: '+key)
        targets=[key] if key in new_rows else family.get(_family(old_rows[key]),[])
        for target in targets:
            inherited[target]=reason
        mapping.append(dict(previous_id=key,new_ids=targets,reason=reason,
            migration='same_id' if key in new_rows else 'same_room_anchor_relation' if targets else 'region_no_longer_exists'))
    # Newly introduced unresolved diagnostics are held rather than promoted.
    prior_quality=json.loads((original/'region_quality.json').read_text())
    prior_flags={_family(old_rows[row['id']]):set(row['diagnostic']['flags'])
                 for row in prior_quality['regions_quality'] if row['id'] in old_rows}
    quality=json.loads((directory/'region_quality.json').read_text())
    new_findings=[]
    for item in quality['regions_quality']:
        row=new_rows[item['id']]
        flags=set(item['diagnostic']['flags'])
        added=flags-prior_flags.get(_family(row),set())
        if added and item['diagnostic'].get('requires_investigation'):
            inherited[row['id']]='new_revision_diagnostic_requires_review:'+','.join(sorted(added))
            new_findings.append(dict(id=row['id'],new_flags=sorted(added)))
    admission=write_admission(directory,additional_holds=inherited)
    digest=maintained.file_sha256(release/scene/'canonical.usdc')
    admitted_entries(directory,fresh,digest,verify_all_masks=True)
    validate(directory,digest,require_review=False)
    if maintained.tree_hashes(original)!=result['source_files']:
        raise ValueError('Maintained semantic assets changed during staged revision')
    result.update(verified=True,physical_and_sampling_verified=True,
        diagnostic_quality_fully_reviewed=not bool(quality['flagged_regions']),
        unresolved_diagnostics=quality['flagged_regions'],
        new_unreviewed_diagnostics_held=new_findings,
        inherited_sampling_holds=mapping,
        additional_holds=len(inherited),admitted_regions=admission['admitted_regions'],
        semantic_execution_device='cuda:0',predicate_execution='maintained_serial_geos',
        prior_policy_archive=str(archive),
        output_files=maintained.tree_hashes(directory))
    maintained.write_json_atomic(release/scene/'semantic_status.json',result)
    return result
