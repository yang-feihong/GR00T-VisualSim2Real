"""Output defaults for all manipulation entries (stdlib only).

datasets/{auto_open,pick}/{canonical,debug,work,releases}/<batch>/
    shards/episode-seed<N>/...   # shared episode contract
    logs/rank<N>-control/...    # worker diagnostics

Explicit output roots retain this same internal layout. No path depends on cwd.
"""
import argparse
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PHASES = ('canonical', 'debug', 'work', 'releases')


def output_stamp():
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%dT%H%M%S%f')


def data_root(task, repository=None):
    if task not in ('door', 'pick_external', 'pick_basket', 'place_external'):
        raise ValueError(f'Unknown manipulation task: {task}')
    repository = Path(repository or REPOSITORY_ROOT)
    configured = os.environ.get('GR00T_DATASETS_ROOT')
    config = repository / '.collection-storage.json'
    if not configured and config.is_file():
        configured = json.loads(config.read_text())['datasets_root']
    root = Path(configured).expanduser() if configured else repository / 'datasets'
    if configured and not root.is_absolute():
        raise ValueError('The configured datasets root must be an absolute path')
    return root / ('auto_open' if task == 'door' else 'pick')


def default_output_root(*, task='door', scene='doorman', motion='push',
                        seeds=(0,), phase='canonical', stamp=None, label=None,
                        repository=None):
    """Resolve a batch once in the supervisor, then pass it to every rank."""
    if phase not in PHASES:
        raise ValueError(f'Unknown output phase: {phase}')
    seeds = sorted(set(map(int, seeds)))
    if not seeds:
        raise ValueError('Output identity requires at least one seed')
    stamp = stamp or output_stamp()
    prefix = 'auto_open' if task == 'door' else f'auto_open_{task}'
    seed_tag = f'seeds{seeds[0]}-{seeds[-1]}'
    if seeds != list(range(seeds[0], seeds[-1] + 1)):
        # Preserve the actual selection, not just its enclosing range.
        seed_tag += '_selected' + hashlib.sha256(','.join(map(str, seeds)).encode()).hexdigest()[:12]
    identity = f'{scene}_{motion}' if task == 'door' else task
    parts = [prefix, 'v1', seed_tag, identity, phase, label, stamp]
    name = '_'.join(str(p) for p in parts if p)
    if any(c in name for c in ('/', '\\')) or name in ('.', '..'):
        raise ValueError('Output identity must contain path components, not paths')
    return data_root(task, repository) / phase / name


def resolve_arguments_output(args, *, seeds=None, replay=False):
    """Same omitted-output behavior for direct entries and rank supervisors."""
    camera_mode = getattr(args, 'collection_camera_mode', 'none')
    phase = ('work' if replay or getattr(args, 'replay_source_dataset_dir', None)
             or getattr(args, 'dagger', False) else
             'debug' if getattr(args, 'debug_trace', False) or camera_mode == 'six' else
             'work' if camera_mode == 'dual' else 'canonical')
    return default_output_root(
        task=args.task_kind, scene=args.door_scene, motion=args.door_motion,
        seeds=seeds or getattr(args, 'episode_seeds', None) or [getattr(args, 'seed', None) or 0],
        phase=phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='door')
    parser.add_argument('--repository', type=Path)
    parser.add_argument('--phase', choices=PHASES)
    parser.add_argument('--scene', default='doorman')
    parser.add_argument('--motion', default='push')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--stamp')
    parser.add_argument('--label')
    args = parser.parse_args()
    print(default_output_root(task=args.task, scene=args.scene, motion=args.motion,
          seeds=args.seeds, phase=args.phase, stamp=args.stamp, label=args.label,
          repository=args.repository) if args.phase else data_root(args.task, args.repository))


if __name__ == '__main__':
    main()
