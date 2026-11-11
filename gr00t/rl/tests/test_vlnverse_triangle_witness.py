import numpy as np
from gr00t.rl.vlnverse_doors.triangle_witness import triangle_intersection_points,fcl_triangle_witnesses


def test_non_coplanar_intersection_lies_on_both_triangle_planes():
    a=np.array([[0.,0,0],[2,0,0],[0,2,0]])
    b=np.array([[.5,0,-1],[.5,0,1],[.5,1,0]])
    points=triangle_intersection_points(a,b)
    assert len(points)==2
    assert np.allclose(points[:,0],.5) and np.allclose(points[:,2],0)
    assert np.allclose(np.sort(points[:,1]),[0,1])


def test_separated_coplanar_and_parallel_triangles_do_not_intersect():
    a=np.array([[0.,0,0],[1,0,0],[0,1,0]])
    assert not len(triangle_intersection_points(a,a+[3,0,0]))
    assert not len(triangle_intersection_points(a,a+[0,0,.01]))


def test_coplanar_overlap_and_reversed_winding_are_consistent():
    a=np.array([[0.,0,0],[2,0,0],[0,2,0]])
    b=np.array([[.5,.5,0],[1,.5,0],[.5,1,0]])
    p=triangle_intersection_points(a,b[::-1])
    assert len(p)==3
    assert {tuple(v) for v in p}=={tuple(v) for v in b}


def test_bad_fcl_reference_point_is_not_used_as_a_geometric_witness():
    from types import SimpleNamespace
    a=np.array([[0.,0,0],[2,0,0],[0,2,0]])
    b=np.array([[.5,0,-1],[.5,0,1],[.5,1,0]])
    p,verified,unverified=fcl_triangle_witnesses([SimpleNamespace(b1=0,b2=0,pos=np.array([8,8,8]))],a,np.array([[0,1,2]]),b,np.array([[0,1,2]]))
    assert verified==1 and unverified==0
    assert np.allclose(p[:,0],.5) and np.allclose(p[:,2],0)
