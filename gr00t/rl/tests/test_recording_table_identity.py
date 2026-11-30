import numpy as np
import pyarrow as pa

from gr00t.rl.data_collection.recording import tables_equal_including_nan


def test_missing_contact_points_survive_parquet_round_trip(tmp_path):
    import pyarrow.parquet as pq

    values = pa.array([np.nan, 1., 2., 3., np.nan, 4.], type=pa.float32())
    source = pa.table({'points': pa.FixedSizeListArray.from_arrays(values, 3)})
    path = tmp_path / 'audit.parquet'
    pq.write_table(source, path)
    source = pq.read_table(path)
    replayed = tmp_path / 'replayed.parquet'
    pq.write_table(source, replayed)
    assert tables_equal_including_nan(source, pq.read_table(replayed))


def test_finite_contact_changes_are_rejected_even_beside_nan():
    source = pa.table({'value': pa.array([np.nan, 1.], type=pa.float64())})
    changed = pa.table({'value': pa.array([np.nan, 1. + 1e-12], type=pa.float64())})
    assert not tables_equal_including_nan(source, changed)


def test_nan_position_and_null_validity_are_preserved():
    source = pa.table({'value': pa.array([np.nan, 1.], type=pa.float32())})
    assert not tables_equal_including_nan(
        source, pa.table({'value': pa.array([1., np.nan], type=pa.float32())}))
    assert not tables_equal_including_nan(
        source, pa.table({'value': pa.array([None, 1.], type=pa.float32())}))


def test_recording_types_and_metadata_cannot_change():
    source = pa.table({'value': pa.array([np.nan], type=pa.float32())})
    assert not tables_equal_including_nan(
        source, pa.table({'value': pa.array([np.nan], type=pa.float64())}))
    assert not tables_equal_including_nan(source, source.replace_schema_metadata({'changed': 'yes'}))
