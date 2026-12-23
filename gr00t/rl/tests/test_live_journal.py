"""Historical interrupted-run data remains readable after retiring its writer."""
import io
import json
import struct
import numpy as np
import pytest
from gr00t.rl.data_collection.live_journal import read_live_journal


@pytest.mark.parametrize('packed', [False, True])
def test_read_legacy_journals_and_ignore_unpublished_tail(tmp_path, packed):
    payload = io.BytesIO()
    np.savez(payload, state=np.array([[1., 2.], [3., 4.]]),
             contacts=np.array([json.dumps({'force': 601.})]))
    entry = {'file': 'chunk.npz', 'encodings': {'contacts': 'json'}}
    index = {'schema': 'collection_live_journal_v1', 'chunks': [entry]}
    if packed:
        header = json.dumps(entry).encode()
        record = struct.pack('<QQ', len(header), len(payload.getvalue()))+header+payload.getvalue()
        (tmp_path/'chunks.pack').write_bytes(record+b'incomplete unpublished tail')
        index = {'schema': 'collection_live_journal_v2', 'pack_file': 'chunks.pack',
                 'published_bytes': len(record), 'chunk_count': 1}
    else:
        (tmp_path/'chunk.npz').write_bytes(payload.getvalue())
    (tmp_path/'index.json').write_text(json.dumps(index))
    _, columns = read_live_journal(tmp_path)
    np.testing.assert_array_equal(columns['state'], [[1,2], [3,4]])
    assert columns['contacts'] == [{'force': 601.}]
