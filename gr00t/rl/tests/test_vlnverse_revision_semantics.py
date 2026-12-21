"""Rebuilt semantics must never inherit a stale human-review identity."""
import json

from gr00t.rl.vlnverse_doors.revision_semantics import (
    _rebuild_with_current_review_identity,
    _prepared_footprint_query,
)


def test_invalidated_review_binding_is_removed_without_changing_other_metadata(tmp_path):
    publication = {'sampling_review_sha256': 'previous-source',
                   'quality_status': 'passed', 'source_sha256': 'current-source'}
    path = tmp_path / 'publication.json'
    path.write_text(json.dumps(publication))
    assert _rebuild_with_current_review_identity(lambda directory: 'result', tmp_path) == 'result'
    publication.pop('sampling_review_sha256')
    assert json.loads(path.read_text()) == publication


def test_fresh_review_identity_is_preserved(tmp_path):
    path = tmp_path / 'publication.json'
    path.write_text(json.dumps({'sampling_review_sha256': 'fresh'}))
    (tmp_path / 'sampling_review.json').write_text('{}')
    _rebuild_with_current_review_identity(lambda directory: None, tmp_path)
    assert json.loads(path.read_text())['sampling_review_sha256'] == 'fresh'


def test_prepared_serial_predicate_preserves_boundary_hole_and_random_results():
    import numpy as np
    import shapely
    from gr00t.rl.scene.architectural_support_semantics import reference_footprint_free
    rng = np.random.default_rng(78)
    xy = np.vstack([rng.uniform(-2, 4, (2000, 2)),
                    [[-.05, 0], [-.0500001, 0], [1, 1], [2, 2]]])
    geometries = [shapely.Polygon(), shapely.box(0, 0, 2, 2),
                  shapely.box(0, 0, 3, 3).difference(shapely.box(.5, .5, 2.5, 2.5)),
                  shapely.union_all([shapely.box(0, 0, 1, 1), shapely.box(2, 2, 3, 3)]),
                  shapely.GeometryCollection([shapely.Point(0, 0), shapely.LineString([(1, 1), (2, 2)]),
                                               shapely.box(2, 0, 3, 1)]),
                  shapely.Polygon([(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)])]
    cache = {}
    for geometry in geometries:
        expected = reference_footprint_free(geometry, xy, .1)
        actual = _prepared_footprint_query(reference_footprint_free, geometry, xy, .1, index_cache=cache)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(
            _prepared_footprint_query(reference_footprint_free, geometry, xy[:0], .1, index_cache=cache),
            reference_footprint_free(geometry, xy[:0], .1))
