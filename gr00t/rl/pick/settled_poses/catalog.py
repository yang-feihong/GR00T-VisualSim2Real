"""Physical resting-class registry and reviewed two-stage posture sampling."""
from functools import lru_cache
import json
import math
from pathlib import Path
import numpy as np

PROTOCOL='physical_resting_classes_v1'
ANGLE_DEG=15.
REGISTRY=Path(__file__).resolve().parents[2]/'config/pick/settled_pose_v1/registry.json'


class MissingSettledPoseCatalog(ValueError):
    pass


def cover_directions(rotations, probabilities, angle_deg=ANGLE_DEG):
    """Cover all raw gravity directions, without spending repeats on nearby mesh facets."""
    normals=np.asarray(rotations)[:,2,:]
    if not len(normals):raise ValueError('No initial settling directions')
    chosen=[int(np.argmax(probabilities))];best=normals@normals[chosen[0]]
    while float(best.min())<math.cos(math.radians(angle_deg)):
        index=int(np.argmin(best));chosen.append(index);best=np.maximum(best,normals@normals[index])
    return chosen


def physical_classes(rows):
    """Cluster measured quiet endpoints by directed native gravity; opposite faces differ.

    Representatives remain actual measured orientations, never averaged/unverified poses.
    Fifteen degrees is an explicit angular resolution for continuous/curved objects.
    """
    groups=[];cosine=math.cos(math.radians(ANGLE_DEG))
    order=sorted((i for i,r in enumerate(rows) if r['stable']),key=lambda i:(rows[i]['gravity_span_deg'],rows[i]['position_span_m'],i))
    for i in order:
        normal=np.asarray(rows[i]['rotations'])[2]
        scores=[float(normal@np.asarray(rows[g[0]]['rotations'])[2]) for g in groups]
        if scores and max(scores)>=cosine:groups[int(np.argmax(scores))].append(i)
        else:groups.append([i])
    result=[]
    for group in groups:
        normals=np.array([rows[i]['rotations'][2] for i in group]);mean=normals.mean(0);mean/=np.linalg.norm(mean)
        representative=group[int(np.argmax(normals@mean))];r=rows[representative]
        result.append({'class_id':len(result),'rotation':r['rotations'],'up_native':r['rotations'][2],
                       'observed_trials':len(group),'representative_trial':representative,
                       'position_span_m':r['position_span_m'],'gravity_span_deg':r['gravity_span_deg']})
    return result


@lru_cache(maxsize=8)
def _registry(path,mtime,size):
    return json.loads(Path(path).read_text())


def reviewed_entry(name, path=None):
    path=Path(path or REGISTRY)
    if not path.is_file():
        raise MissingSettledPoseCatalog('Asset review must publish measured resting classes before sampling')
    stat=path.stat();registry=_registry(str(path),stat.st_mtime_ns,stat.st_size)
    entry=registry.get('assets',{}).get(name)
    if (registry.get('protocol')!=PROTOCOL or not entry or not entry.get('classes')
            or not entry.get('measurement_complete')):
        raise MissingSettledPoseCatalog(f'{name}: physical resting-pose review is missing or incomplete')
    return entry


def classes_for_asset(asset, path=None):
    asset=asset.get('_variant_source',asset)
    name=asset.get('source_instance_id',asset.get('instance_id',asset['name']))
    entry=reviewed_entry(name,path)
    from gr00t.rl.pick.object_benchmark.protocol import source_fingerprint
    if source_fingerprint(asset)!=entry['source_fingerprint']:
        raise MissingSettledPoseCatalog(f'{name}: native geometry/mass changed; rebuild resting classes')
    return entry


def sample_class(asset,generator,scale):
    from gr00t.rl.pick.settled_poses.sampling import sample_member
    entry=classes_for_asset(asset)
    selected,sampling=sample_member(asset,entry,generator)
    # Diagonal deformation changes a face normal by inverse transpose.
    normal=np.asarray(selected['up_native'])/np.asarray(scale);normal/=np.linalg.norm(normal)
    rotation=np.asarray(selected['rotation']);x=rotation[0]-normal*(rotation[0]@normal);x/=np.linalg.norm(x)
    rotation=np.stack((x,np.cross(normal,x),normal))
    return rotation.tolist(),{'policy':PROTOCOL,'class_id':selected['class_id'],'class_count':len(entry['classes']),
                             'up_native':selected['up_native'],'angle_tolerance_deg':ANGLE_DEG,
                             'catalog_id':entry['catalog_id'],**sampling}
