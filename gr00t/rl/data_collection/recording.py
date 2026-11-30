"""Shared parquet, audit and video transport; no task acceptance policy."""
from __future__ import annotations
import hashlib
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np
from .schema import CONTROL_HZ


def tables_equal_including_nan(left, right):
    """Compare recorded values exactly, treating matching NaNs as missing data."""
    import pyarrow as pa

    if left.num_rows != right.num_rows or not left.schema.equals(right.schema, check_metadata=True):
        return False
    for name in left.column_names:
        if left[name].equals(right[name]):
            continue
        a, b = left[name].combine_chunks(), right[name].combine_chunks()
        if not a.is_null().equals(b.is_null()):
            return False
        if pa.types.is_fixed_size_list(a.type):
            if not pa.types.is_floating(a.type.value_type):
                return False
            a, b = a.values, b.values
        elif not pa.types.is_floating(a.type):
            return False
        if not a.is_null().equals(b.is_null()):
            return False
        if not np.array_equal(a.to_numpy(zero_copy_only=False),
                              b.to_numpy(zero_copy_only=False), equal_nan=True):
            return False
    return True


def prepare_recording_runtime(*, video=False):
    """Load native data libraries before Kit installs its native plugins."""
    import pyarrow
    import pyarrow.dataset
    import pyarrow.parquet

    versions = {"pyarrow": pyarrow.__version__}
    if video:
        try:
            import av
        except ImportError as exc:
            raise RuntimeError(
                "dataset video writing requires PyAV; install gr00t[dataset]"
            ) from exc
        av.Codec("libx264", "w")
        versions["pyav"] = av.__version__
    return versions


def _json_dump(path: Path, value):
    from .episode import atomic_json
    atomic_json(path, value)


def _jsonl_write(path: Path, rows):
    from .episode import json_value
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(json_value(row), ensure_ascii=False, allow_nan=False) + "\n")


def _fixed_list_array(values, size, value_type):
    import pyarrow as pa

    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != size:
        raise ValueError(f"fixed list values must have shape [N, {size}], got {array.shape}")
    flat = pa.array(array.reshape(-1), type=value_type)
    return pa.FixedSizeListArray.from_arrays(flat, size)


def _write_training_parquet(path, episode_index, state, action, global_start):
    import pyarrow as pa
    import pyarrow.parquet as pq

    frames = len(state)
    table = pa.table(
        {
            "observation.state": _fixed_list_array(state, 58, pa.float32()),
            "action": _fixed_list_array(action, 25, pa.float32()),
            "episode_index": pa.array(
                np.full(frames, episode_index, dtype=np.int64), type=pa.int64()
            ),
            "frame_index": pa.array(np.arange(frames, dtype=np.int64)),
            "index": pa.array(np.arange(global_start, global_start + frames, dtype=np.int64)),
            "timestamp": pa.array(
                np.arange(frames, dtype=np.float64) / CONTROL_HZ, type=pa.float64()
            ),
            "task_index": pa.array(np.zeros(frames, dtype=np.int64)),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


def _write_raw_audit(path: Path, audit: Mapping[str, Any], frames: int):
    """Task-independent numeric channels; preserve tensor shape in Arrow metadata."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns, shapes = {}, {}
    for name, values in audit.items():
        values = np.asarray(values)
        if len(values) != frames:
            raise ValueError(f"raw_audit.{name} has {len(values)} rows, expected {frames}")
        if values.ndim > 1:
            shapes[name] = list(values.shape[1:])
            width = int(np.prod(values.shape[1:]))
            flat = values.reshape(frames * width)
            value_type = (pa.bool_() if values.dtype.kind == "b" else
                          pa.int64() if values.dtype.kind in "iu" else pa.float32())
            if width:
                columns[name] = pa.FixedSizeListArray.from_arrays(pa.array(flat, type=value_type), width)
            else:
                columns[name] = pa.array([[] for _ in range(frames)], type=pa.list_(value_type))
        elif values.dtype.kind == "b":
            columns[name] = pa.array(values, type=pa.bool_())
        elif values.dtype.kind in "iu":
            columns[name] = pa.array(values, type=pa.int64())
        elif values.dtype.kind in "f":
            columns[name] = pa.array(values, type=pa.float32())
        else:
            columns[name] = pa.array(values.astype(str), type=pa.string())
    table = pa.table(columns)
    table = table.replace_schema_metadata({b"tensor_shapes": json.dumps(shapes).encode()})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


def _write_raw_contacts(path: Path, rows: Sequence[Mapping[str, Any]]):
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("episode_index", pa.int64()),
            ("frame_index", pa.int64()),
            ("sim_time_ns", pa.int64()),
            ("interval_start_sim_time_ns", pa.int64()),
            ("interval_end_sim_time_ns", pa.int64()),
            ("body_a_path", pa.string()),
            ("body_b_path", pa.string()),
            ("max_normal_impulse", pa.float32()),
            ("max_contact_force", pa.float32()),
            ("max_penetration_depth", pa.float32()),
            ("contact_point_world", pa.list_(pa.float32(), 3)),
            ("contact_normal_world", pa.list_(pa.float32(), 3)),
            ("ccd_triggered", pa.bool_()),
        ]
    )
    table = pa.Table.from_pylist(list(rows), schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


class StreamingVideoEncoder:
    """Bounded-memory H.264 writer for one 50 Hz camera stream."""

    def __init__(self, path: Path, expected_shape, *, codec_options=None):
        try:
            import av
        except ImportError as exc:
            raise RuntimeError(
                "dataset video writing requires PyAV; install gr00t[dataset]"
            ) from exc
        self._av = av
        self.path = Path(path)
        self.expected_shape = tuple(expected_shape)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.path), mode="w")
        self.stream = self.container.add_stream("libx264", rate=CONTROL_HZ)
        height, width, channels = self.expected_shape
        if channels != 3:
            raise ValueError("RGB videos require three channels")
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = dict(codec_options or {"crf": "23", "threads": "2"})
        self.frame_count = 0
        self.closed = False
        self.encode_wall_s = 0.0
        self._queue = queue.Queue(maxsize=8)
        self._worker_error = None
        self._worker = threading.Thread(
            target=self._encode_worker,
            name=f"video-encoder-{self.path.name}",
            daemon=True,
        )
        self._worker.start()

    def _encode_worker(self):
        try:
            while True:
                image = self._queue.get()
                if image is None:
                    break
                started = time.perf_counter()
                frame = self._av.VideoFrame.from_ndarray(image, format="rgb24")
                for packet in self.stream.encode(frame):
                    self.container.mux(packet)
                self.encode_wall_s += time.perf_counter() - started
            for packet in self.stream.encode():
                self.container.mux(packet)
        except BaseException as exc:
            self._worker_error = exc
        finally:
            self.container.close()

    def _put(self, value):
        while True:
            if self._worker_error is not None:
                raise RuntimeError("background video encoder failed") from self._worker_error
            try:
                self._queue.put(value, timeout=0.1)
                return
            except queue.Full:
                continue

    def append(self, image):
        if self.closed:
            raise RuntimeError("cannot append to a closed video encoder")
        image = np.asarray(image)
        if image.shape != self.expected_shape or image.dtype != np.uint8:
            raise ValueError(
                f"video frame {self.frame_count} must be uint8 "
                f"{self.expected_shape}, got {image.dtype} {image.shape}"
            )
        self._put(image)
        self.frame_count += 1

    def close(self):
        if self.closed:
            return
        self._put(None)
        self._worker.join()
        self.closed = True
        if self._worker_error is not None:
            raise RuntimeError("background video encoder failed") from self._worker_error


def _verify_video(path: Path, expected_shape, expected_frames: int):
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("dataset video writing requires PyAV; install gr00t[dataset]") from exc

    height, width, channels = expected_shape
    decoded = 0
    with av.open(str(path), mode="r") as container:
        video_streams = list(container.streams.video)
        if len(video_streams) != 1:
            raise ValueError(f"{path} has {len(video_streams)} video streams")
        stream = video_streams[0]
        if stream.average_rate is None or abs(float(stream.average_rate) - CONTROL_HZ) > 1.0e-6:
            raise ValueError(f"{path} is not {CONTROL_HZ} fps")
        for frame in container.decode(stream):
            if (frame.height, frame.width) != (height, width):
                raise ValueError(f"decoded frame has wrong size: {(frame.height, frame.width)}")
            decoded += 1
    if decoded != expected_frames:
        raise ValueError(f"decoded {decoded} frames from {path}, expected {expected_frames}")


def compose_six_camera_mosaic(labeled_images, *, seed=None, frame_index=None):
    """Shared six-view review layout for task control and admission diagnostics."""
    from PIL import Image, ImageDraw

    tiles = []
    for label, image in labeled_images:
        tile = Image.fromarray(image).resize((480, 360), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(tile)
        box = draw.textbbox((0, 0), label)
        width, height = box[2] - box[0], box[3] - box[1]
        draw.rectangle((8, 8, 20 + width, 18 + height), fill=(0, 0, 0))
        draw.text((14, 12), label, fill=(255, 255, 255))
        if frame_index is not None:
            identifier = f"seed={seed} frame={frame_index:06d}"
            box = draw.textbbox((0, 0), identifier)
            width, height = box[2] - box[0], box[3] - box[1]
            top = tile.height - height - 24
            draw.rectangle((8, top, 20 + width, tile.height - 8), fill=(0, 0, 0))
            draw.text((14, top + 4), identifier, fill=(255, 255, 255))
        tiles.append(np.asarray(tile, dtype=np.uint8))
    if len(tiles) != 6:
        raise ValueError("A six-camera mosaic requires exactly six views")
    return np.concatenate(
        (np.concatenate(tiles[:3], axis=1), np.concatenate(tiles[3:], axis=1)), axis=0
    )


def _encode_and_verify_video(path: Path, frames: Sequence[np.ndarray], expected_shape):
    encoder = StreamingVideoEncoder(path, expected_shape)
    try:
        for image in frames:
            encoder.append(image)
    finally:
        encoder.close()
    _verify_video(path, expected_shape, len(frames))


def _feature_stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.std(values, axis=0).tolist(),
    }


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
