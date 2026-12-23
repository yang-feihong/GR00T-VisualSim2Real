import numpy as np
import pytest

from gr00t.rl.data_collection.replay_alignment import replay_scene_translation, verify_scene_position


def test_seed2520013_rejected_reset_cannot_reanchor_recorded_trajectory():
    source_origin = np.array([1040., 640., 0.])
    replay_origin = np.array([0., 80., 0.])
    source_root = np.array([1039.310302734375, 641.6612548828125, .5117088556], dtype=np.float32)
    delta = replay_scene_translation({'batch_scene_origin_m': source_origin}, replay_origin)
    restored = (source_root.astype(np.float64) + delta).astype(np.float32)
    assert verify_scene_position(restored, source_root, source_origin, replay_origin) < 1.e-6
    wrong = restored.copy()
    wrong[:2] += [1.44802594, -.30949783]
    with pytest.raises(RuntimeError, match='scene-relative position mismatch'):
        verify_scene_position(wrong, source_root, source_origin, replay_origin)


def test_scene_translation_includes_vertical_origin_and_not_robot_height():
    delta = replay_scene_translation({'batch_scene_origin_m': [1040,640,2]}, [0,80,5])
    np.testing.assert_equal(delta, [-1040,-560,3])


@pytest.mark.parametrize('provenance,target', [({},[0,0,0]),
    ({'batch_scene_origin_m':[0,0]},[0,0,0]),
    ({'batch_scene_origin_m':[0,0,np.nan]},[0,0,0]),
    ({'batch_scene_origin_m':[0,0,0]},[0,np.inf,0])])
def test_missing_or_invalid_origin_cannot_fall_back_to_reset(provenance,target):
    with pytest.raises(ValueError):replay_scene_translation(provenance,target)


def test_measured_ee_misalignment_is_rejected_even_when_root_is_correct():
    p=np.array([1040.1,640.2,.8],dtype=np.float32)
    q=p.astype(np.float64)-[1040,640,0]
    assert verify_scene_position(q,p,[1040,640,0],[0,0,0]) < 1.e-6
    q[0]+=.001
    with pytest.raises(RuntimeError):verify_scene_position(q,p,[1040,640,0],[0,0,0])


def test_source_quantization_is_allowed_but_millimeter_shift_is_not():
    p=np.array([1040.1,640.2,.8],dtype=np.float32)
    q=np.nextafter(p,np.float32(np.inf))
    verify_scene_position(q,p,[1040,640,0],[1040,640,0])
    q=p.copy();q[0]+=.001
    with pytest.raises(RuntimeError):verify_scene_position(q,p,[1040,640,0],[1040,640,0])


@pytest.mark.parametrize('point',[[np.nan,0,0],[np.inf,0,0],[0,0]])
def test_nonfinite_or_incomplete_measured_pose_aborts(point):
    with pytest.raises(RuntimeError):verify_scene_position(point,[0,0,0],[0,0,0],[0,0,0])


@pytest.mark.parametrize('point', [[0, 0], [np.nan, 0, 0], [0, np.inf, 0]])
@pytest.mark.parametrize('which', ['source', 'replay'])
def test_invalid_origin_rejected_by_independent_position_check(point, which):
    origins = [point, [0, 0, 0]] if which == 'source' else [[0, 0, 0], point]
    with pytest.raises(ValueError):
        verify_scene_position([0, 0, 0], [0, 0, 0], *origins)


def test_numpy_and_tensor_translation_preserve_recorded_inputs():
    import torch
    from gr00t.rl.data_collection.replay_alignment import translate_replay_positions

    points = np.array([[1040.1, 640.2, 2.8]], dtype=np.float32)
    original = points.copy()
    delta = replay_scene_translation({'batch_scene_origin_m': [1040, 640, 2]}, [0, 80, 5])
    numpy_result = translate_replay_positions(points, delta)
    tensor = torch.from_numpy(points.copy())
    tensor_result = translate_replay_positions(tensor, delta)
    np.testing.assert_array_equal(points, original)
    np.testing.assert_array_equal(tensor.numpy(), original)
    np.testing.assert_array_equal(tensor_result.numpy(), numpy_result.astype(np.float32))
    assert tensor_result.dtype == tensor.dtype and tensor_result.device == tensor.device
    verify_scene_position(tensor_result[0].numpy(), points[0], [1040, 640, 2], [0, 80, 5])


@pytest.mark.parametrize('error,parent_y', [(4.1484832763671875e-5,256.), (8.344650268554688e-5,512.)])
def test_ee_quantization_includes_parent_root_binade_boundary(error,parent_y):
    # Source EE and root straddle different FP32 ULP scales; the simulator
    # reconstructs child world positions from the rounded parent transform.
    recorded=np.array([1.,parent_y-.01,.8],dtype=np.float32)
    origin=np.array([0.,parent_y-4.,0.])
    actual=recorded.astype(np.float64)-origin+[0.,error,0.]
    verify_scene_position(actual,recorded,origin,[0,0,0],
        parent_actual=[0.,4.,.5], parent_recorded=[0.,parent_y,.5])
    shifted=actual.copy();shifted[1]+=.001
    with pytest.raises(RuntimeError,match='mismatch'):
        verify_scene_position(shifted,recorded,origin,[0,0,0],
            parent_actual=[0.,4.,.5],parent_recorded=[0.,parent_y,.5])


def test_invalid_parent_cannot_increase_replay_tolerance():
    with pytest.raises(ValueError,match='parent'):
        verify_scene_position([0,0,0],[0,0,0],[0,0,0],[0,0,0],
                              parent_actual=[0,0,0],parent_recorded=[0,np.nan,0])
