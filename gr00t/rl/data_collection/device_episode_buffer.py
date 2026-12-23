"""Keep passive capture on its source device until an episode terminates."""
from collections import defaultdict
import numpy as np
import torch


class DeviceEpisodeBuffer:
    """Chunked device columns; host transfer selects only the completed row.

    Capture owns copies (simulator tensors are mutable). Columns sharing a dtype
    are packed together, so publication transfers chunks, not individual fields
    or frames. No simulator access or host synchronization occurs in append.
    """
    def __init__(self, num_envs, chunk_frames=128):
        self.num_envs = num_envs
        self.chunk_frames = chunk_frames
        self.schema = None
        self.chunks = []
        self.chunk_lengths = []
        self.schemas = []
        self.length = 0
        self.constants = []
        self.materialized = set()

    def append(self, values):
        columns = defaultdict(list)
        schema = {}
        constants = {}
        for name, value in values.items():
            if torch.is_tensor(value):
                if value.ndim == 0 or value.shape[0] != self.num_envs:
                    raise ValueError(f'{name} must have an environment dimension')
                key = (value.device, value.dtype)
                shape = tuple(value.shape[1:])
                offset = sum(item.shape[1] for item in columns[key])
                flat = value.detach().reshape(self.num_envs, -1)
                schema[name] = (key, shape, offset, flat.shape[1])
                columns[key].append(flat)
            else:
                constants[name] = value
        # Debug-only fields can first appear after the first real policy
        # step. Start a new segment instead of padding or dropping evidence.
        changed = schema != self.schema
        position = 0 if not self.chunk_lengths else self.chunk_lengths[-1]
        if changed or position == self.chunk_frames or not self.chunks:
            self.schema = schema
            position = 0
            self.schemas.append(schema)
            self.chunk_lengths.append(0)
            self.chunks.append({key: torch.empty(
                (self.chunk_frames, self.num_envs, sum(v.shape[1] for v in group)),
                dtype=key[1], device=key[0]) for key, group in columns.items()})
        for key, group in columns.items():
            self.chunks[-1][key][position].copy_(torch.cat(group, dim=1))
        self.constants.append(constants)
        self.chunk_lengths[-1] += 1
        self.length += 1

    def materialize(self, env_id, *, count=None):
        if env_id in self.materialized:
            raise ValueError(f'row {env_id} has already been materialized')
        count = self.length if count is None else count
        if not 0 <= count <= self.length:
            raise ValueError('invalid capture length')
        frames = []
        start = 0
        for chunk, schema, size in zip(self.chunks, self.schemas, self.chunk_lengths):
            size = min(size, count-start)
            if size <= 0:
                break
            host = {key: value[:size, env_id].contiguous().cpu().numpy() for key, value in chunk.items()}
            for index in range(size):
                frame = dict(self.constants[start+index])
                for name, (key, shape, offset, width) in schema.items():
                    frame[name] = host[key][index, offset:offset+width].reshape((1, *shape))
                frames.append(frame)
            start += size
        self.materialized.add(env_id)
        if len(self.materialized) == self.num_envs:
            self.chunks.clear()
        return frames
