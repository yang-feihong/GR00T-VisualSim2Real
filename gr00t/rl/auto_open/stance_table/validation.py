"""Check published-table integrity; recorded source hashes are build provenance."""
import hashlib
import json
from pathlib import Path


def validate_bundle(table=None):
    table=Path(table) if table else Path(__file__).resolve().parent.parent/'stance_distribution.npz'
    manifest=json.loads(table.with_suffix('.manifest.json').read_text())
    if hashlib.sha256(table.read_bytes()).hexdigest()!=manifest['table_sha256']:
        raise RuntimeError(f'Published stance table integrity check failed: {table}')
    return manifest


if __name__=='__main__':
    print(json.dumps(dict(fingerprint=validate_bundle()['fingerprint'],valid=True)))
