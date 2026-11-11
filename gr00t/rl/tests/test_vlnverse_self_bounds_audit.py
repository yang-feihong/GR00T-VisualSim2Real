"""Check the sign and scale of the offline convex separation certificate."""
import numpy as np
import pytest
from gr00t.rl.scripts.audit_vlnverse_native_self_bounds import hull_overlap,segment_distance


def box(center,half):
    normals=np.concatenate([np.eye(3),-np.eye(3)])
    return np.column_stack([normals,-normals@np.asarray(center)-half])


@pytest.mark.parametrize('separation,radius',[(3.,-.5),(2.,0.),(1.,.5)])
def test_separated_touching_and_overlapping_boxes(separation,radius):
    assert hull_overlap(box([0,0,0],1),box([separation,0,0],1))==pytest.approx(radius,abs=1e-8)


@pytest.mark.parametrize('first,second,distance',[
    ([[0,0,0],[2,0,0]],[[1,-1,1],[1,1,1]],1.),
    ([[0,0,0],[2,0,0]],[[1,1,0],[3,1,0]],1.),
    ([[0,0,0],[0,0,0]],[[1,0,0],[2,0,0]],1.),
    ([[0,0,0],[2,0,0]],[[1,-1,0],[1,1,0]],0.),
    ([[0,0,0],[1,0,0]],[[2,1,0],[2,2,0]],2**.5),
])
def test_finite_segment_distance(first,second,distance):
    assert segment_distance(first,second)==pytest.approx(distance,abs=1e-10)
