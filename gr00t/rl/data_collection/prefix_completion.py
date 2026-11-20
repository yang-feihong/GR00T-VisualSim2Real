"""Requested-stage results from standard episodes, separate from full acceptance."""
import json
from pathlib import Path


def requested_terminal_completion(root, terminal, expected_seeds):
    expected = list(map(int, expected_seeds))
    if len(expected) != len(set(expected)):
        raise ValueError('Duplicate requested prefix seeds')
    records = {}
    for path in Path(root).glob('shards/episode-seed*/episodes/episode_*/manifest.json'):
        episode = json.loads(path.read_text())
        seed = int(episode['seed'])
        if seed in records:
            raise ValueError(f'Duplicate prefix episode for seed {seed}')
        if episode.get('status') != 'complete':
            raise ValueError(f'Incomplete prefix episode for seed {seed}')
        outcome = episode.get('outcome', {})
        if outcome.get('requested_terminal_stage') != terminal:
            raise ValueError(f'Unexpected requested terminal for seed {seed}')
        records[seed] = bool(outcome.get('terminal_success'))
    if set(records) != set(expected):
        raise ValueError(f'Prefix episode coverage differs: expected {sorted(expected)}, found {sorted(records)}')
    return dict(requested_terminal_stage=terminal, episodes=len(records),
                completed_terminal_seeds=sorted(seed for seed, success in records.items() if success),
                not_full_workflow_acceptance=True)
