"""Offline, resumable publication of all six support relations for scene assets."""
import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np


SCHEMA = 'structured_support_semantics_architecture_v2'
RELATIONS = ('on', 'beside_floor', 'beside_door_floor', 'windowsill_on', 'beside_wall_floor', 'corner_floor')


def write_json(path, value):
    temporary = path.with_suffix('.publication.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def read_mask(directory, entry):
    with np.load(directory / entry['region_file'], allow_pickle=False) as data:
        shape = tuple(data['shape'])
        mask = np.unpackbits(data['mask_bits'], bitorder='little')[:np.prod(shape)].reshape(shape).astype(bool)
    a, b, c, d = entry['bbox_grid_yx']
    if mask.shape != (c-a, d-b) or not mask.any():
        raise ValueError(f'Invalid semantic mask: {entry["id"]}')
    return mask


def validate(directory, source_sha, *, require_review=False):
    index = json.loads((directory/'semantic_index.json').read_text())
    rules = json.loads((directory/'pilot_rules.json').read_text())
    publication = json.loads((directory/'publication.json').read_text())
    assert index['schema'] == rules['schema'] == SCHEMA
    assert set(rules['relations']) == set(publication['relations']) == set(RELATIONS)
    assert publication['source_sha256'] == source_sha
    for path in [directory/'geometry'/f'{index["scene"]}.json', directory/'support_grids'/f'{index["scene"]}.json', directory/'entities_geometry.json']:
        assert json.loads(path.read_text())['source_sha256'] == source_sha
    rooms = {r['id'] for r in json.loads((directory/'rooms.json').read_text())['rooms']}
    ids = set()
    for e in index['semantics']:
        assert e['id'] not in ids and e['room_id'] in rooms and e['relation'] in RELATIONS
        ids.add(e['id'])
        assert int(read_mask(directory, e).sum()) == e['qualified_centers']
    if require_review:
        from gr00t.rl.scene.support_region_quality import inspect_region, bind_quality_context, validate_review
        from gr00t.rl.scene.support_semantics_builder import generation_recipe
        from gr00t.rl.scene.source_support_geometry import SOURCE_SUPPORT_VERSION
        from gr00t.rl.scene.semantic_support_geometry import SEMANTIC_SUPPORT_VERSION
        assert publication.get('source_support_version') == SOURCE_SUPPORT_VERSION, 'Missing furniture source support verification'
        assert publication.get('semantic_support_version') == SEMANTIC_SUPPORT_VERSION, 'Missing semantic support group verification'
        assert publication.get('generation_recipe') == generation_recipe(directory,index['scene']), 'Stale semantic generation recipe or inputs'
        quality = json.loads((directory/'region_quality.json').read_text())
        records = {q['id']:q for q in quality['regions_quality']}
        assert set(records) == ids
        sampling_review = None
        if publication.get('sampling_review_sha256'):
            path = directory/'sampling_review.json'
            assert hashlib.sha256(path.read_bytes()).hexdigest() == publication['sampling_review_sha256']
            sampling_review = json.loads(path.read_text())
            assert sampling_review['source_sha256'] == source_sha
            assert sampling_review['scene'] == index['scene']
            for name, digest in sampling_review['bindings'].items():
                assert name in ('semantic_index.json', 'sampling_geometry.json', 'sampling_exposure.json',
                                'sampling_clearance.json', 'sampling_position_groups.json',
                                'sampling_quick_review.json', 'sampling_holds.json')
                assert hashlib.sha256((directory/name).read_bytes()).hexdigest() == digest
            assert set(sampling_review['bindings']) == {'semantic_index.json', 'sampling_geometry.json',
                'sampling_exposure.json', 'sampling_clearance.json', 'sampling_position_groups.json',
                'sampling_quick_review.json', 'sampling_holds.json'}
            reviewed = {r['id']: r for r in sampling_review['regions']}
            assert len(reviewed) == len(sampling_review['regions']) and set(reviewed) == ids
        for entry in index['semantics']:
            diagnostic = bind_quality_context(inspect_region(read_mask(directory,entry),index['grid']['step_m']),
                index['scene'],entry,index['grid'],source_sha)
            record = records[entry['id']]
            assert diagnostic == record['diagnostic']
            if sampling_review is None:
                validate_review(diagnostic,record.get('review'),evidence_root=directory)
            else:
                row = reviewed[entry['id']]
                assert row['status'] in ('retained_after_component_review', 'excluded')
                assert row['raw_centers'] == entry['qualified_centers']
                if row['status'] == 'excluded':
                    assert row['reason'] and row['verified_centers'] == 0
        assert publication['quality_status'] in ('passed','passed_review')
        from .support_sampling_admission import admitted_entries
        if any(e['relation']=='on' for e in index['semantics']):
            assert (directory/'sampling_exposure.json').is_file(), 'Missing exterior surface verification'
        admitted = admitted_entries(directory,index,source_sha,verify_all_masks=True)
        if sampling_review is not None:
            assert {e['id'] for e in admitted} == {k for k,r in reviewed.items()
                if r['status'] == 'retained_after_component_review'}
            assert all(e['qualified_centers'] == reviewed[e['id']]['verified_centers'] for e in admitted)
    return dict(collections.Counter(e['relation'] for e in index['semantics']))


def upgrade_scene(root, release, scene, release_id=None, *, projection_cache=None,
                  source_support_cache=None,semantic_support_cache=None,
                  stage_only=False, quality_reviews=None):
    from gr00t.rl.scene.support_semantics_builder import rebuild_semantics, review_quality
    started = time.monotonic()
    directory = Path(root)/scene/'support_semantics'
    release = Path(release)
    release_id = release_id or release.name
    receipt = release/('publisher_stage_receipts' if stage_only else 'receipts')/f'{scene}.json'
    source = Path(root)/scene/'start_result_navigation.usd'
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        counts = validate(Path(previous['stage']) if stage_only else directory, source_sha,
                          require_review=not stage_only)
        return {**previous, 'counts': counts}
    index = json.loads((directory/'semantic_index.json').read_text())
    for path in [directory/'entities_geometry.json',directory/'geometry'/f'{scene}.json',
                 directory/'support_grids'/f'{scene}.json']:
        assert json.loads(path.read_text())['source_sha256'] == source_sha
    stage = directory.with_name('support_semantics.architecture_stage')
    if stage.exists():shutil.rmtree(stage)
    shutil.copytree(directory, stage, copy_function=os.link, ignore=shutil.ignore_patterns('derived'))
    cache = Path(projection_cache)/f'{scene}.json' if projection_cache is not None else None
    own_cache=Path(source_support_cache)/f'{scene}.npz' if source_support_cache is not None else None
    group_cache=Path(semantic_support_cache)/f'{scene}.npz' if semantic_support_cache is not None else None
    quality = rebuild_semantics(stage, source, cache,own_cache,group_cache)
    publication=json.loads((stage/'publication.json').read_text())
    publication['semantic_release_id']=release_id
    write_json(stage/'publication.json',publication)
    if quality_reviews is not None:
        review_quality(stage,quality_reviews)
    from .support_sampling_admission import write_admission
    write_admission(stage)
    counts=validate(stage,source_sha,require_review=not stage_only)
    result=dict(scene=scene,previous_schema=index['schema'],schema=SCHEMA,
        source_sha256=source_sha,counts=counts,quality_findings=quality['flagged_regions'],
        rebuilt_all_relations=True,elapsed_s=time.monotonic()-started)
    if stage_only:
        result.update(stage=str(stage),status='staged_for_quality_review')
    else:
        backup=Path(root)/'.support_semantics_backups'/release_id/scene
        backup.parent.mkdir(exist_ok=True,parents=True)
        if backup.exists():raise ValueError(f'Unexpected existing backup: {scene}')
        directory.rename(backup)
        try:stage.rename(directory)
        except BaseException:
            backup.rename(directory);raise
    receipt.parent.mkdir(parents=True,exist_ok=True);write_json(receipt,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--release-id',help='Stable publication identity, independent of container mount path')
    parser.add_argument('--projection-cache',type=Path)
    parser.add_argument('--source-support-cache',type=Path,help='Verified source-only furniture probe cache directory')
    parser.add_argument('--semantic-support-cache',type=Path,help='Verified floor/window support-group cache directory')
    parser.add_argument('--stage-only',action='store_true',help='Prepare diagnostics without replacing formal assets')
    parser.add_argument('--quality-reviews',type=Path,help='Directory of per-scene reviewed diagnostic evidence JSON')
    parser.add_argument('--scenes',nargs='*');parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();args.release.mkdir(exist_ok=True,parents=True)
    scenes=args.scenes or sorted(p.parent.parent.name for p in args.root.glob('*/support_semantics/semantic_index.json'))
    started=time.monotonic();results=[];errors=[]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        tasks={executor.submit(upgrade_scene,args.root,args.release,scene,args.release_id,
            projection_cache=args.projection_cache,stage_only=args.stage_only,
            source_support_cache=args.source_support_cache,semantic_support_cache=args.semantic_support_cache,
            quality_reviews=json.loads((args.quality_reviews/f'{scene}.json').read_text()) if args.quality_reviews else None):scene for scene in scenes}
        for future in as_completed(tasks):
            scene=tasks[future]
            try:
                row=future.result();results.append(row);print('STAGED' if args.stage_only else 'PUBLISHED',scene,row['counts'],flush=True)
            except Exception as error:
                errors.append(dict(scene=scene,error=repr(error)));print('ERROR',scene,repr(error),flush=True)
            write_json(args.release/'progress.json',dict(completed=len(results),total=len(scenes),errors=errors,elapsed_s=time.monotonic()-started))
    write_json(args.release/'result.json',dict(scenes=len(scenes),published=0 if args.stage_only else len(results),staged=len(results) if args.stage_only else 0,rows=sorted(results,key=lambda r:r['scene']),errors=errors,elapsed_s=time.monotonic()-started))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
