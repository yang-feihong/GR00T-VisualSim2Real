"""Content-addressed reproducibility inputs, shared by door and pick recordings."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile

import numpy as np


def _array_digest(array):
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode())
    digest.update(str(array.shape).encode())
    digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


class ProvenanceStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # All episode shards in a run share immutable inputs, without symlinks.
        self.directory = (self.root.parent.parent if self.root.parent.name == 'shards'
                          else self.root) / 'assets'

    def _publish(self, name, write):
        path = self.directory / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    write(stream)
                    stream.flush()
                    # Concurrent ranks can publish the same content safely.
                    try:
                        os.link(temporary, path)
                    except FileExistsError:
                        pass
                finally:
                    temporary.unlink(missing_ok=True)
        return os.path.relpath(path, self.root)

    def pack(self, value):
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        if isinstance(value, dict):
            if 'snapshot_reference' in value or set(value) == {'asset_array'}:
                return value
            if {'prims', 'stage_prim_path', 'sha256'} <= value.keys():
                from .episode import json_value
                payload = {key: self.pack(item) for key, item in value.items()}
                # References inside immutable blobs are relative to that blob,
                # so dataset-level reports can rebase the outer reference.
                def rebase(item):
                    reference = _reference(item)
                    if reference:
                        kind, ref = reference
                        key = 'asset_array' if kind == 'array' else 'snapshot_reference'
                        return {**item, key: {**ref, 'path': os.path.relpath(
                            self.root / ref['path'], self.directory)}}
                    if isinstance(item, dict):
                        return {key: rebase(child) for key, child in item.items()}
                    if isinstance(item, list):
                        return [rebase(child) for child in item]
                    return item
                encoded = json.dumps(json_value(rebase(payload)), ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()
                digest = hashlib.sha256(encoded).hexdigest()
                path = self._publish(digest + '.json', lambda stream: stream.write(encoded))
                return {key: item for key, item in payload.items() if key != 'prims'} | {
                    'snapshot_reference': {'path': path, 'json_pointer': '', 'sha256': digest,
                                           'relative_paths': 'snapshot'}}
            return {str(key): self.pack(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, np.ndarray)):
            if isinstance(value, np.ndarray) and value.ndim == 0:
                return value.item()
            # Do not build object arrays from lists of prim dictionaries.
            candidate = isinstance(value, np.ndarray) or (
                len(value) >= 64 and isinstance(value[0], (int, float, bool, list, tuple, np.ndarray)))
            if candidate:
                try:
                    array = np.asarray(value)
                except (ValueError, TypeError):
                    array = None
                if array is not None and array.dtype.kind in 'biuf' and array.size >= 256:
                    # Mixed large integers/floats must not silently lose precision.
                    objects = None if isinstance(value, np.ndarray) else np.asarray(value, dtype=object)
                    exact = objects is None or (len({type(item) for item in objects.flat}) == 1
                        and np.array_equal(array.astype(object), objects))
                    if exact:
                        array = np.ascontiguousarray(array)
                        digest = _array_digest(array)
                        path = self._publish(digest + '.npy',
                            lambda stream: np.save(stream, array, allow_pickle=False))
                        return {'asset_array': {'path': path, 'sha256': digest,
                                               'dtype': array.dtype.str, 'shape': list(array.shape)}}
            return [self.pack(item) for item in value]
        return value


def _reference(value):
    if isinstance(value, dict):
        if set(value) == {'asset_array'}:
            return 'array', value['asset_array']
        if 'snapshot_reference' in value:
            return 'snapshot', value['snapshot_reference']
    return None


def resolve_provenance(root, value):
    """Restore exact inputs on demand; normal metadata reads stay lightweight."""
    root = Path(root)
    cache = {}
    active = set()

    def restore(item, base=root):
        reference = _reference(item)
        if reference:
            kind, ref = reference
            path = base / ref['path']
            key = (str(path.resolve()), ref.get('json_pointer', ''))
            if key in active:
                raise ValueError('cyclic provenance reference')
            if key not in cache:
                active.add(key)
                if kind == 'array':
                    array = np.load(path, allow_pickle=False)
                    if (array.dtype.str != ref['dtype'] or list(array.shape) != ref['shape']
                            or _array_digest(np.ascontiguousarray(array)) != ref['sha256']):
                        raise ValueError('provenance array integrity mismatch: ' + str(path))
                    result = array.tolist()
                else:
                    encoded = path.read_bytes()
                    if ref.get('sha256') and hashlib.sha256(encoded).hexdigest() != ref['sha256']:
                        raise ValueError('provenance snapshot integrity mismatch: ' + str(path))
                    result = json.loads(encoded)
                    for token in ref.get('json_pointer', '').split('/')[1:]:
                        token = token.replace('~1', '/').replace('~0', '~')
                        result = result[int(token)] if isinstance(result, list) else result[token]
                    result = restore(result, path.parent if ref.get('relative_paths') == 'snapshot' else base)
                cache[key] = result
                active.remove(key)
            return cache[key]
        if isinstance(item, dict):
            return {key: restore(child, base) for key, child in item.items()}
        if isinstance(item, list):
            return [restore(child, base) for child in item]
        return item

    return restore(value)


def provenance_files(root, value):
    """List transitive inputs for portable replay copies and source fingerprints."""
    root = Path(root)
    files = set()

    def visit(item, base=root):
        reference = _reference(item)
        if reference:
            kind, ref = reference
            path = (base / ref['path']).resolve()
            if path not in files:
                if not path.is_file():
                    raise FileNotFoundError(path)
                files.add(path)
                if kind == 'snapshot':
                    visit(json.loads(path.read_text()),
                          path.parent if ref.get('relative_paths') == 'snapshot' else base)
        elif isinstance(item, dict):
            for child in item.values():
                visit(child, base)
        elif isinstance(item, list):
            for child in item:
                visit(child, base)
    visit(value)
    return files


def copy_provenance_files(source, destination, value):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for path in provenance_files(source, value):
        target = destination / os.path.relpath(path, source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    with path.open('rb') as source_stream:
                        shutil.copyfileobj(source_stream, stream)
                    stream.flush()
                    try:
                        os.link(temporary, target)
                    except FileExistsError:
                        pass
                finally:
                    temporary.unlink(missing_ok=True)
