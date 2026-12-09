"""Bind complete pick/place inputs to one task's immutable target geometry."""

from copy import deepcopy
import hashlib
from pathlib import Path

from gr00t.rl.pick.prepare import NoValidInitialScene


def target_identity(asset):
    """Compare baked geometry, not just category/name or a matching seed."""
    identity = {key: deepcopy(asset[key]) for key in ('name', 'variant_id', 'size_m') if key in asset}
    if 'usd_path' in asset:
        usd = Path(asset['usd_path'])
        paths = {
            'usd': usd,
            'collision_support': Path(asset.get('collision_support_path', usd.with_name('collision_support.npy'))),
            'collision_faces': Path(asset.get('collision_faces_path', usd.with_name('collision_faces.npy'))),
        }
        identity['sha256'] = {key: hashlib.sha256(path.read_bytes()).hexdigest()
                              for key, path in paths.items()}
    return identity


def support_binding(episode):
    """Called by this task's sampler, before its external pose becomes basket-local."""
    return {'version': 1, 'seed': episode['seed'], 'scene_id': episode['scene_id'],
            'target': target_identity(episode['asset'])}


def validate_transfer_input(episode, *, task=None):
    """Normal imports are complete task inputs; historical replay bypasses this.

    Never infer a missing destination from a different episode, or reinterpret
    legacy snapshots as newly generated complete tasks.
    """
    expected_task = ('place_external' if task == 'place_external' else 'pick_' + task) if task else episode.get('task_type')
    held = expected_task == 'place_external'
    if expected_task not in ('pick_external', 'pick_basket', 'place_external') or episode.get('task_type') != expected_task:
        raise NoValidInitialScene('complete_transfer_input_task_mismatch')
    if episode.get('pick_operation') != ('place_only' if held else 'pick_place'):
        raise NoValidInitialScene('complete_transfer_input_requires_place_only' if held else 'complete_transfer_input_requires_pick_place')
    support = episode.get('external_support', {})
    binding = support.get('input_binding')
    if not binding or binding.get('version') != 1:
        raise NoValidInitialScene(
            'unbound_transfer_input',
            {'action': 'Generate pick_place from seed/config without a historical manifest; '
                       'use explicit replay only to restore historical inputs.'},
        )
    if binding.get('seed') != episode['seed'] or binding.get('scene_id') != episode['scene_id']:
        raise NoValidInitialScene('transfer_support_belongs_to_another_task')
    if binding.get('target') != target_identity(episode['asset']):
        raise NoValidInitialScene('transfer_support_target_geometry_mismatch')
    if held:
        pose = episode.get('held_pose', {})
        if pose.get('target') != binding['target']:
            raise NoValidInitialScene('held_pose_target_geometry_mismatch')
        if any(key not in pose for key in ('object_in_base', 'object_in_ee', 'gripper_joint', 'arm_joints')):
            raise NoValidInitialScene('incomplete_held_initial_pose')
    for key in ('object_position', 'support_z'):
        if key not in support:
            raise NoValidInitialScene('incomplete_transfer_support', {'missing': key})
