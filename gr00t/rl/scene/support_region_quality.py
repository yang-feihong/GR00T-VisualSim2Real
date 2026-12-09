"""Result-quality inspection; small domains are investigated, never erased.

These are diagnostic thresholds on *center domains*, not minimum dimensions
of physical support surfaces. A flag requires provenance review, not a crop.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage

QUALITY_VERSION = 'support_region_quality_v2'


@dataclass(frozen=True)
class QualityRules:
    few_centers_max: int = 10
    small_center_area_m2: float = .01
    small_center_inradius_m: float = .015
    fragmented_largest_fraction: float = .5


def inspect_region(mask, step_m, rules=QualityRules()):
    mask = np.asarray(mask, dtype=bool)
    count = int(mask.sum())
    labels, components = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())[1:]
    largest = int(sizes.max()) if len(sizes) else 0
    radius = float(ndimage.distance_transform_edt(np.pad(mask, 1)).max()*step_m)
    area = count*step_m**2
    flags = []
    if not count:
        flags.append('empty')
    else:
        if count <= rules.few_centers_max:
            flags.append('few_centers')
        if area <= rules.small_center_area_m2:
            flags.append('small_center_area')
        if radius < rules.small_center_inradius_m:
            flags.append('thin_center_domain')
        if largest/count < rules.fragmented_largest_fraction:
            flags.append('fragmented')
    return dict(version=QUALITY_VERSION, rules=asdict(rules), points=count,
        center_area_m2=area, components=components, largest_component_points=largest,
        largest_component_fraction=largest/count if count else 0.,
        max_center_inradius_m=radius, flags=flags,
        mask_sha256=hashlib.sha256(np.asarray(mask.shape,dtype='<i8').tobytes()+
            np.packbits(mask,bitorder='little').tobytes()).hexdigest(),
        requires_investigation=bool(flags))


def bind_quality_context(quality, scene, entry, grid, source_sha256):
    context = dict(scene=scene, region_id=entry['id'], source_sha256=source_sha256,
        room_id=entry['room_id'], anchor_id=entry['anchor_id'], relation=entry['relation'],
        grid_origin=[grid['x0'],grid['y0']], grid_shape=grid.get('shape'),
        grid_step_m=grid['step_m'], bbox_grid_yx=entry['bbox_grid_yx'],
        geometry_hash=entry['geometry_hash'], rule_sha256=hashlib.sha256(json.dumps(
            entry['rule'],sort_keys=True,separators=(',',':')).encode()).hexdigest())
    digest=hashlib.sha256(json.dumps(context,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {**quality, 'review_context':context, 'context_sha256':digest}


def validate_review(quality, review, evidence_root=None):
    """An audit cannot be marked resolved by a stale or generic acceptance."""
    if not quality['requires_investigation']:
        return
    if (not review or review.get('mask_sha256') != quality['mask_sha256']
            or 'context_sha256' in quality and review.get('context_sha256') != quality['context_sha256']
            or review.get('status') not in ('verified_geometry', 'corrected')
            or not review.get('cause') or not review.get('evidence')):
        raise ValueError('Unresolved support region quality finding; trace source geometry and filter stages')
    if evidence_root is not None:
        for item in review['evidence']:
            if not isinstance(item,dict) or not item.get('path') or not item.get('sha256'):
                raise ValueError('Review evidence must name a checksum-verified scene-relative file')
            relative=Path(item['path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Review evidence must remain inside the published scene directory')
            path=Path(evidence_root)/relative
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
                raise ValueError('Missing or changed review evidence: '+str(relative))
        traces=[item for item in review['evidence'] if item.get('role')=='region_trace']
        if not traces:
            raise ValueError('A reviewed finding requires a region-specific filter trace')
        for item in traces:
            trace=json.loads((Path(evidence_root)/item['path']).read_text())
            if (trace.get('context_sha256')!=quality.get('context_sha256')
                    or trace.get('source_sha256')!=quality.get('review_context',{}).get('source_sha256')
                    or not trace.get('stages') or trace.get('cause')!=review['cause']):
                raise ValueError('Review trace does not explain the current source/region context')
