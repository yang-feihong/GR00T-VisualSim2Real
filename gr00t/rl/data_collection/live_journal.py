"""Read historical incremental diagnostics; new runs publish terminal episodes.

Kept for analysis of existing v1 NPZ and v2 packed journals. There is deliberately
no writer: collection no longer checkpoints active episodes at frame boundaries.
"""
from pathlib import Path
import io
import json
import struct
import numpy as np

_RECORD_HEADER = struct.Struct('<QQ')


def _packed_chunks(root, index):
    """Read only the boundary captured by the atomic index, even during append."""
    boundary = index['published_bytes']
    if not boundary:
        return
    with (root / index['pack_file']).open('rb') as stream:
        while stream.tell() < boundary:
            prefix = stream.read(_RECORD_HEADER.size)
            if len(prefix) != _RECORD_HEADER.size:
                raise ValueError('truncated committed diagnostic record header')
            header_size, payload_size = _RECORD_HEADER.unpack(prefix)
            if header_size + payload_size > boundary - stream.tell():
                raise ValueError('diagnostic record exceeds published boundary')
            header = stream.read(header_size)
            payload = stream.read(payload_size)
            if len(header) != header_size or len(payload) != payload_size:
                raise ValueError('truncated committed diagnostic record')
            yield json.loads(header), io.BytesIO(payload)


def read_live_journal(root):
    """Read a published snapshot; support both packed and legacy NPZ journals."""
    root = Path(root)
    index = json.loads((root/'index.json').read_text())
    columns = {}
    if index['schema'] == 'collection_live_journal_v2':
        records = _packed_chunks(root, index)
        index['chunks'] = []
    elif index['schema'] == 'collection_live_journal_v1':
        records = ((entry, root/entry['file']) for entry in index['chunks'])
    else:
        raise ValueError(f"unsupported diagnostic journal schema: {index['schema']}")
    for entry, source in records:
        if index['schema'] == 'collection_live_journal_v2':
            index['chunks'].append(entry)
        with np.load(source, allow_pickle=False) as chunk:
            for name in chunk.files:
                values = chunk[name]
                columns.setdefault(name, []).extend(
                    [json.loads(v) for v in values] if entry['encodings'].get(name) == 'json'
                    else list(values))
    if index['schema'] == 'collection_live_journal_v2' and len(index['chunks']) != index['chunk_count']:
        raise ValueError('diagnostic record count differs from published index')
    return index, columns


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Inspect a running diagnostic journal (index.json parent directory)')
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    index, columns = read_live_journal(args.root)
    print(json.dumps(dict(index=index, columns={k: len(v) for k, v in columns.items()}), indent=2))
