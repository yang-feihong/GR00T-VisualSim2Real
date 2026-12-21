"""Native pixel identities captured with RGB and stored losslessly per episode."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import zlib

import numpy as np

ANNOTATOR = 'instance_id_segmentation_fast'
VERSION = 'native_instance_ids_v1'


class CameraCapture(dict):
    """Keep existing RGB consumers unchanged; labels share this snapshot's life."""
    def __init__(self, *args, instance_ids=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.instance_ids = {} if instance_ids is None else instance_ids

    def select(self, names):
        return CameraCapture({name: value for name, value in self.items() if name in names},
            instance_ids={name: value for name, value in self.instance_ids.items() if name in names})


def native_instance_readback_ready(camera):
    """Check the native buffer before IsaacLab tries to reshape an empty image."""
    registry = getattr(camera, '_rep_registry', {})
    readers = registry.get(ANNOTATOR, ())
    tiled = not readers
    if tiled:
        reader = getattr(camera, '_annotators', {}).get(ANNOTATOR)
        readers = () if reader is None else (reader,)
    # IsaacLab reports the tiled extent as (width, height); buffers are H,W.
    expected = (tuple(camera._tiled_image_shape()[:2])[::-1] if tiled and readers
                else (int(camera.cfg.height), int(camera.cfg.width)))
    for reader in readers:
        output = reader.get_data()
        if not isinstance(output, dict) or 'idToLabels' not in (output.get('info') or {}):
            return False
        shape = tuple(getattr(output.get('data'), 'shape', ()))
        if shape[:2] != expected or len(shape) not in (2, 3) or (len(shape) == 3 and shape[2] != 1):
            return False
    return bool(readers)


def camera_instance_snapshot(camera, index, rig):
    """Read the already-updated sensor; never render or call Camera.update here."""
    data = camera.data
    ids = data.output.get(ANNOTATOR)
    if ids is None:
        raise RuntimeError(f'Camera did not produce required {ANNOTATOR}')
    image = ids[int(index)].detach().cpu().numpy()
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]
    if image.ndim != 2 or image.dtype.kind not in 'iu' or image.dtype.itemsize != 4:
        raise ValueError('Native instance IDs must be a 32-bit integer image, not colorized RGB')
    image = np.array(image, dtype=np.uint32, copy=True)
    info = data.info
    info = info[int(index)] if isinstance(info, (list, tuple)) else info
    info = _metadata(info.get(ANNOTATOR, {}))
    if 'idToLabels' not in info:
        raise RuntimeError('Native instance ID output is missing its idToLabels mapping')
    # Fast native IDs use zero for background and may omit it from the table.
    info['idToLabels'].setdefault('0', 'BACKGROUND')
    valid = np.ones(image.shape, dtype=bool)
    mask = rig.get('valid_circle_mask')
    if mask and bool(mask.get('enabled', True)):
        alpha = rig.get('valid_circle_mask_alpha')
        if alpha is not None and alpha.shape == (*image.shape, 1):
            valid = alpha[..., 0] > 0
        else:
            y, x = np.ogrid[:image.shape[0], :image.shape[1]]
            cx, cy = mask['center']
            distance = np.hypot(x-cx, y-cy)
            valid = distance < float(mask['radius']) if float(mask.get('feather', 0)) > 0 else distance <= float(mask['radius'])
    return {'ids': image, 'valid': valid, 'info': info}


def _metadata(value):
    if isinstance(value, dict): return {str(k): _metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_metadata(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    return value


class InstanceSegmentationRecorder:
    """Bounded-memory stream: one zlib record per frame plus indexed mappings.

    IDs retain all 32 native bits. A separate packed validity mask identifies
    synthetic fisheye housing pixels without reserving/colliding with an ID.
    Each mapping revision is stored once and referenced by aligned frame index.
    """
    def __init__(self, root, streams, *, enabled=True):
        self.root = Path(root)
        self.streams = streams
        self.enabled = bool(enabled and streams)
        self.writers = {}
        self.closed = False
        self.frame_count = 0

    def append(self, capture, frame_index, sim_time_ns):
        if not self.enabled:
            return
        if self.closed:
            raise RuntimeError('Cannot append to a closed instance segmentation stream')
        if int(frame_index) != self.frame_count:
            raise ValueError('Instance frame indices must be contiguous and RGB-aligned')
        labels = getattr(capture, 'instance_ids', {})
        if set(labels) != set(self.streams):
            raise RuntimeError('Instance labels must cover the same cameras as this RGB snapshot')
        for source, stream in self.streams.items():
            eyes = labels[source]
            if len(eyes) != 1:
                raise ValueError('Dataset instance streams require one image per source camera')
            frame = eyes[0]
            ids, valid = np.asarray(frame['ids']), np.asarray(frame['valid'])
            if ids.shape != tuple(stream['source_shape'][:2]) or valid.shape != ids.shape:
                raise ValueError(f'Instance/RGB shape mismatch for {source}')
            if ids.dtype != np.uint32 or valid.dtype != bool:
                raise ValueError('Instance stream requires uint32 IDs and boolean validity')
            if stream['transform'] == 'rot90_counterclockwise':
                ids, valid = np.rot90(ids), np.rot90(valid)
            elif stream['transform'] != 'identity':
                raise ValueError(f'Unsupported label pixel transform: {stream["transform"]}')
            key = stream['key']
            if key not in self.writers:
                directory = self.root / key
                directory.mkdir(parents=True, exist_ok=True)
                self.writers[key] = dict(file=(directory/'ids.zlib').open('wb'),
                    frames=[], mappings=[], mapping_lookup={}, shape=list(ids.shape), source=source,
                    transform=stream['transform'], directory=directory)
            writer = self.writers[key]
            if int(frame_index) != len(writer['frames']):
                raise ValueError('Instance frame indices must be contiguous and RGB-aligned')
            if writer['frames'] and int(sim_time_ns) <= writer['frames'][-1]['sim_time_ns']:
                raise ValueError('Instance simulation times must increase')
            mapping = json.dumps(_metadata(frame['info']), sort_keys=True)
            revision = writer['mapping_lookup'].get(mapping)
            if revision is None:
                revision = len(writer['mappings'])
                writer['mapping_lookup'][mapping] = revision
                writer['mappings'].append(json.loads(mapping))
            payload = np.ascontiguousarray(ids, dtype='<u4').tobytes() + np.packbits(valid, bitorder='little').tobytes()
            payload = zlib.compress(payload, level=1)
            file = writer['file']
            offset = file.tell()
            file.write(payload)
            writer['frames'].append(dict(frame_index=int(frame_index), sim_time_ns=int(sim_time_ns),
                offset=offset, bytes=len(payload), mapping=revision))
        self.frame_count += 1

    def finish(self):
        if not self.closed:
            for key, writer in self.writers.items():
                writer['file'].close()
                index = dict(version=VERSION, annotator=ANNOTATOR, rgb_key=key, source_camera=writer['source'],
                    shape=writer['shape'], dtype='uint32', byte_order='little', codec='zlib_per_frame',
                    validity='packed_bits_little; false means no scene identity, e.g. synthetic fisheye border',
                    transform=writer['transform'], identity='native leaf geometry prim; use idToLabels per mapping revision',
                    mappings=writer['mappings'], frames=writer['frames'], data='ids.zlib')
                (writer['directory']/'index.json').write_text(json.dumps(index)+'\n')
            self.closed = True
        return {key: writer['directory']/'index.json' for key, writer in self.writers.items()}


def read_instance_frame(index_path, frame_index):
    index_path = Path(index_path)
    index = json.loads(index_path.read_text())
    frame = index['frames'][frame_index]
    if frame['frame_index'] != frame_index:
        raise ValueError('Instance index is not contiguous')
    with (index_path.parent/index['data']).open('rb') as file:
        file.seek(frame['offset'])
        data = zlib.decompress(file.read(frame['bytes']))
    pixels = int(np.prod(index['shape']))
    if len(data) != pixels*4+(pixels+7)//8:
        raise ValueError('Truncated instance frame')
    ids = np.frombuffer(data, dtype='<u4', count=pixels).reshape(index['shape']).copy()
    valid = np.unpackbits(np.frombuffer(data, dtype=np.uint8, offset=pixels*4),
                         count=pixels, bitorder='little').reshape(index['shape']).astype(bool)
    return ids, valid, index['mappings'][frame['mapping']]


def publish_instance_streams(root, staged, shapes, frames, destination, *, sim_time_ns=None):
    """Validate alignment before moving staged streams into an episode payload."""
    registered = {}
    if staged and set(staged) != set(shapes):
        raise ValueError('Instance and RGB camera sets differ')
    for key, source in staged.items():
        source = Path(source)
        index = json.loads(source.read_text())
        if index['version'] != VERSION or index['rgb_key'] != key or index['shape'] != list(shapes[key][:2]):
            raise ValueError('Instance metadata does not match RGB')
        if [row['frame_index'] for row in index['frames']] != list(range(frames)):
            raise ValueError('Instance frame count differs from episode')
        if sim_time_ns is not None and [row['sim_time_ns'] for row in index['frames']] != [int(t) for t in sim_time_ns]:
            raise ValueError('Instance timestamps differ from the RGB/control snapshot')
        size = (source.parent/index['data']).stat().st_size
        offset = 0
        for row in index['frames']:
            if (row['offset'] != offset or row['bytes'] <= 0
                    or not 0 <= row['mapping'] < len(index['mappings'])):
                raise ValueError('Invalid instance frame offset or mapping revision')
            offset += row['bytes']
        if size != offset:
            raise ValueError('Instance stream size differs from its frame index')
        if frames:
            read_instance_frame(source, frames-1)
        target = Path(destination)/key
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.parent.resolve() != target.resolve():
            if target.exists(): shutil.rmtree(target)
            shutil.move(str(source.parent), target)
        registered[key] = str((target/'index.json').relative_to(root))
    return registered
