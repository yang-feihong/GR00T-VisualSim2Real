import numpy as np
import pytest
import warp as wp
from gr00t.rl.auto_open.gripper_channel_guard import dyadic_boxes,ChannelGuard


def test_dyadic_partition_preserves_every_occupied_voxel_and_no_other_voxel():
    mask=np.zeros((11,9,7),dtype=bool);mask[1:9,1:8,1:6]=True;mask[3:5,4:7,2:4]=False
    centres,halves=dyadic_boxes(mask,np.zeros(3),1.)
    points=np.indices(mask.shape).reshape(3,-1).T
    count=np.zeros(len(points),int)
    for c,h in zip(centres,halves):count+=np.all(np.abs(points-c)<h,axis=-1)
    np.testing.assert_array_equal(count,mask.reshape(-1).astype(int))
    assert len(centres)<mask.sum()


def test_empty_guard_has_no_intersections():
    guard=ChannelGuard(np.empty((0,3)),np.empty((0,3)))
    np.testing.assert_array_equal(guard.intersects(np.zeros((2,3,3))),[False,False])


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_whole_triangle_intersection_catches_face_interior_and_rejects_aabb_only_overlap(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    guard=ChannelGuard(np.array([[0.,0.,0.]]),np.array([[1.,1.,1.]]),device=device)
    tri=np.array([[[-3,-3,0],[3,-3,0],[0,3,0]],  # no triangle vertex in box
                  [[.9,2,0],[2,.9,0],[2,2,0]], # bounding boxes overlap; SAT separates
                  [[-3,-3,2],[3,-3,2],[0,3,2]],
                  [[1,0,0],[1,1,0],[1,0,1]]],float)
    np.testing.assert_array_equal(guard.intersects(tri),[True,False,False,True])
