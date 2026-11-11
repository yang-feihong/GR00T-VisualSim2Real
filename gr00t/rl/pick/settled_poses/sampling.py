"""Two-stage runtime draw from asset-reviewed posture groups.

Grouping is an offline asset-review decision. Runtime never derives a shape,
merges directions, or changes admission based on the number of sampling groups.
"""
import json
from functools import lru_cache
from pathlib import Path

POLICY='uniform_posture_groups_v1'
PATH=Path(__file__).resolve().parents[2]/'config/pick/settled_pose_v1/sampling.json'


@lru_cache(maxsize=8)
def _load(path,mtime,size):
    return json.loads(Path(path).read_text())


def sampling_for_asset(asset,entry,path=None):
    from gr00t.rl.pick.settled_poses.catalog import MissingSettledPoseCatalog
    asset=asset.get('_variant_source',asset)
    name=asset.get('source_instance_id',asset.get('instance_id',asset.get('name')))
    path=Path(path or PATH)
    if not path.exists():raise MissingSettledPoseCatalog('Asset sampling-group review is missing')
    stat=path.stat();data=_load(str(path),stat.st_mtime_ns,stat.st_size)
    result=data.get('assets',{}).get(name)
    if data.get('policy')!=POLICY or not result or result.get('review_status')!='reviewed':
        raise MissingSettledPoseCatalog(f'{name}: sampling groups require asset review')
    if (result['catalog_id']!=entry['catalog_id'] or result['source_fingerprint']!=entry['source_fingerprint']):
        raise MissingSettledPoseCatalog(f'{name}: resting-pose catalog changed; sampling review is stale')
    validate_partition(entry,result['groups'])
    return result


def validate_partition(entry,groups):
    expected={c['class_id'] for c in entry['classes']}
    members=[cid for group in groups for cid in group['class_ids']]
    if not groups or any(not g['class_ids'] for g in groups):raise ValueError('Empty sampling group')
    if len(members)!=len(set(members)) or set(members)!=expected:
        raise ValueError('Every measured class must belong to exactly one sampling group')
    probability=1./len(groups)
    if any(abs(g['probability']-probability)>1e-12 for g in groups):
        raise ValueError('Major posture groups must have equal total probability')


def sample_member(asset,entry,generator):
    review=sampling_for_asset(asset,entry);groups=review['groups']
    group=groups[int(generator.integers(len(groups)))]
    class_ids=group['class_ids'];cid=class_ids[int(generator.integers(len(class_ids)))]
    selected=next(c for c in entry['classes'] if c['class_id']==cid)
    return selected,{'sampling_policy':POLICY,'sampling_id':review['sampling_id'],
                     'group_id':group['group_id'],'group_label':group['label'],
                     'group_count':len(groups),'group_probability':1./len(groups),
                     'class_probability_within_group':1./len(class_ids),
                     'probability':1./len(groups)/len(class_ids)}
