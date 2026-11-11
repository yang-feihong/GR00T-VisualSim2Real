"""Shared external/basket target admission against measured source-object results."""
from functools import lru_cache
import json
from pathlib import Path

from gr00t.rl.pick.grasp_size import has_two_graspable_dimensions

BASELINE_ROOT = Path(__file__).resolve().parents[1]/'config/pick/object_benchmark_v1'
REGISTRY_PATH = BASELINE_ROOT/'registry.json'
MIN_SETTLED_CLASSES = 4
MIN_SUCCESS_PERCENT = 85
POLICY_ID = 'two_dimensions_and_4_settled_classes_85percent_v2'


@lru_cache(maxsize=8)
def _read_registry(path, mtime_ns, size):
    return json.loads(Path(path).read_text())['assets']


def benchmark_registry(path=None):
    path = Path(path or REGISTRY_PATH)
    try:
        stat = path.stat()
    except FileNotFoundError:
        return {}
    return _read_registry(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=512)
def _read_native(path, mtime_ns, size):
    return json.loads(Path(path).read_text())


def result_eligible(result):
    """Use exact counts, including the closed 85% boundary, never rounded display rates."""
    if not result or not result.get('measurement_complete'):
        return False
    poses = result.get('selected_pose_count',0)
    trials = result.get('comfortable_attempts',0)
    successes = result.get('complete_successes',0)
    planned = result.get('planned_trials',0)
    return bool(
        poses > 0
        and planned == poses*16
        and result.get('completed_trials') == planned
        and trials > 0 and 0 <= successes <= trials <= planned
        and successes*100 >= trials*MIN_SUCCESS_PERCENT
    )


def target_admission(asset, *, registry=None):
    """Native dimensions + >=4 reviewed physical classes + measured score >=85%.

    Registry misses or changed native assets require an evaluation. Recorded
    variants use their source identity; native source geometry is checked before
    sampling. Controller changes inherit the benchmark procedure without silently
    deleting the established reference measurements.
    """
    asset = asset.get('_variant_source', asset)
    source = asset.get('source_instance_id',asset.get('instance_id',asset['name']))
    result = (benchmark_registry() if registry is None else registry).get(source)
    if asset.get('variant_id'):
        # Evaluate the native source, not its rotated AABB or scaled dimensions.
        from gr00t.rl.pick.assets import ASSET_ROOT
        native_path = ASSET_ROOT/source/'asset.json'
        if not native_path.is_file():
            return {'eligible':False,'reason':'native_source_not_readable','source':source}
        stat = native_path.stat()
        asset = _read_native(str(native_path),stat.st_mtime_ns,stat.st_size)
    if asset.get('exclude_reason'):
        return {'eligible':False,'reason':'invalid_source_resource','source':source}
    size = asset.get('intrinsic_size_m',asset.get('size_m'))
    if size is None and result:
        size = result['native_size_m']
    if not has_two_graspable_dimensions(size if size is not None else []):
        return {'eligible':False,'reason':'two_dimensions_outside_1p2_to_7p5cm','source':source}
    if not result:
        return {'eligible':False,'reason':'object_benchmark_missing','source':source}
    if not result_eligible(result):
        return {'eligible':False,'reason':'object_benchmark_incomplete_or_success_rate','source':source}
    if 'usd_path' in asset:
        from gr00t.rl.pick.object_benchmark.protocol import source_fingerprint
        try:
            signature = source_fingerprint(asset)
        except (OSError, KeyError):
            return {'eligible':False,'reason':'native_source_not_readable','source':source}
        if signature != result.get('source_fingerprint'):
            return {'eligible':False,'reason':'native_source_changed_requires_benchmark','source':source}
    from gr00t.rl.pick.settled_poses.catalog import reviewed_entry, MissingSettledPoseCatalog
    try:
        entry = reviewed_entry(source)
    except MissingSettledPoseCatalog:
        return {'eligible':False,'reason':'settled_pose_review_missing','source':source}
    if entry['source_fingerprint'] != result.get('source_fingerprint'):
        return {'eligible':False,'reason':'settled_pose_review_source_mismatch','source':source}
    if len(entry['classes']) < MIN_SETTLED_CLASSES:
        return {'eligible':False,'reason':'fewer_than_four_physical_settled_classes','source':source}
    return {'eligible':True,'reason':'dimension_pose_review_and_benchmark_passed',
            'source':source,'settled_class_count':len(entry['classes']),
            'settled_catalog_id':entry['catalog_id']}

