"""User-selected push/pull collection pools and episode-local removals."""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path, PurePosixPath


POLICY_PATH = Path(__file__).resolve().parents[1] / 'config/vlnverse/task_sampling_policy.json'
POOL_IDENTITIES = {
    'push': (562, 'f02aa13149728a28b2ae95fe84af21533e7b0cdf03a6987e17419f103e4c4e97'),
    'pull': (474, 'f0d2743852c32dea1be3ce4d6044afb770d4ca3e5cdc8a6aa0b0bb5694604bef'),
}


@lru_cache(maxsize=2)
def door_sampling_policy(motion):
    from .final_selection import FINAL_SELECTION_SHA256
    if motion not in POOL_IDENTITIES:
        raise ValueError('Unsupported door motion: ' + str(motion))
    data = json.loads(POLICY_PATH.read_text())
    policy = data['motions'][motion]
    count, expected = POOL_IDENTITIES[motion]
    digest = hashlib.sha256('\n'.join(sorted(policy)).encode()).hexdigest()
    if (data.get('schema') != 'door_task_sampling_policy_v1'
            or data.get('formal_roster_sha256') != FINAL_SELECTION_SHA256
            or len(policy) != count or digest != expected):
        raise ValueError(f'{motion} collection pool identity mismatch: expected {count} doors')
    for paths in policy.values():
        if not isinstance(paths, list) or len(set(paths)) != len(paths):
            raise ValueError('Furniture removal requires unique whole-object paths')
        for path in paths:
            parts = PurePosixPath(path).parts
            if (len(parts) != 5 or parts[1:3] != ('Root', 'Meshes')
                    or any(re.fullmatch(r'(wall|walls|floor|ceiling|door|entrance|window|column|pillar|beam|stairs|stair)(?:_\d+)?',
                                        part.lower()) for part in parts[3:])
                    or any(part in ('.', '..') for part in path.split('/'))):
                raise ValueError('Invalid furniture instance path: ' + path)
    from .exclusions import EXCLUDED_DOORS
    return {asset: tuple(paths) for asset, paths in policy.items() if asset not in EXCLUDED_DOORS}
