"""Validate the published table and its maintained source/input dependencies."""
import hashlib
import json
from pathlib import Path


def validate_bundle(table=None):
    root=Path(__file__).resolve().parents[4]
    table=Path(table) if table else Path(__file__).resolve().parent.parent/'stance_distribution.npz'
    path=table.with_suffix('.manifest.json')
    manifest=json.loads(path.read_text())
    failures=[]
    if hashlib.sha256(table.read_bytes()).hexdigest()!=manifest['table_sha256']:
        failures.append(str(table))
    for relative,expected in manifest['hashes'].items():
        source=root/relative
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
            failures.append(relative)
    if failures:
        raise RuntimeError('Stance table dependencies changed; rebuild before sampling: '+', '.join(failures))
    return manifest


if __name__=='__main__':
    print(json.dumps(dict(fingerprint=validate_bundle()['fingerprint'],valid=True)))
