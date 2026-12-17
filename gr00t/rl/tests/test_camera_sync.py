import numpy as np
import pytest

from gr00t.rl.simulator.isaacsim.camera_sync import renderer_camera_parameters_match


def parameters():
    expected={'cameraViewTransform':np.eye(4),'cameraFocalLength':.41903168,
              'cameraAperture':[1.,.75]}
    expected['cameraViewTransform'][3,:3]=[-.719237783,42.8250869,48.23426]
    actual={k:np.asarray(v,dtype=np.float32).copy() for k,v in expected.items()}
    return actual,expected


def test_renderer_float_precision_at_large_world_coordinates():
    actual,expected=parameters()
    actual['cameraViewTransform'][3,0]+=1.4e-5
    assert not np.allclose(actual['cameraViewTransform'],expected['cameraViewTransform'],rtol=0,atol=1e-5)
    assert renderer_camera_parameters_match([(actual,expected)])


def test_rotation_rounding_keeps_the_same_camera_center():
    actual, expected = parameters()
    world = np.linalg.inv(expected['cameraViewTransform'])
    angle = 6e-7
    rounded = world.copy()
    rounded[:2, :2] = [[np.cos(angle), -np.sin(angle)],
                       [np.sin(angle), np.cos(angle)]]
    actual['cameraViewTransform'] = np.linalg.inv(rounded)
    assert np.max(np.abs(actual['cameraViewTransform'][3, :3] -
                         expected['cameraViewTransform'][3, :3])) > 1e-5
    assert renderer_camera_parameters_match([(actual, expected)])
    rounded[3, 0] += .001
    actual['cameraViewTransform'] = np.linalg.inv(rounded)
    assert not renderer_camera_parameters_match([(actual, expected)])


def test_singular_view_is_rejected():
    actual, expected = parameters()
    actual['cameraViewTransform'][2, 2] = 0
    expected['cameraViewTransform'][2, 2] = 0
    assert not renderer_camera_parameters_match([(actual, expected)])


@pytest.mark.parametrize('mismatch',['pose','rotation','lens','missing','nonfinite'])
def test_stale_pose_or_calibration_is_still_rejected(mismatch):
    actual,expected=parameters()
    if mismatch=='pose':actual['cameraViewTransform'][3,1]+=.005
    elif mismatch=='rotation':actual['cameraViewTransform'][0,1]=.001
    elif mismatch=='lens':actual['cameraFocalLength']+=.01
    elif mismatch=='missing':actual.pop('cameraViewTransform')
    else:actual['cameraViewTransform'][0,0]=np.nan
    assert not renderer_camera_parameters_match([(actual,expected)])
