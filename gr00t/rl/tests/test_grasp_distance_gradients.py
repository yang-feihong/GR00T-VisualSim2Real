"""Distance derivatives must match values at edges and overlapping CAD solids."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch
from gr00t.rl.auto_open.joint_grasp import MeshDistance
from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces


def box(center,half,flip=False):
    vertices=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)],np.float32)
    vertices=vertices*np.array(half,np.float32)+np.array(center,np.float32)
    faces=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    triangles=vertices[faces]
    return triangles[:,[0,2,1]] if flip else triangles


@pytest.mark.parametrize('kind',['outside_corner','overlapping_solids'])
def test_derivatives_match_finite_differences_without_changing_distances(kind):
    fixed=box([0,0,0],[.02,.03,.02],flip=kind=='outside_corner')
    target=np.array([.03,.04,.005])
    if kind=='overlapping_solids':
        fixed=np.concatenate((fixed,box([.015,0,0],[.02,.03,.02])))
        target=np.array([.005,.004,.001])
    def turn(angle):return torch.stack(((angle/2).cos(),angle*0,angle*0,(angle/2).sin()),-1)
    model=NS(fixed=MeshDistance(fixed,'cpu'),moving=MeshDistance(box([.3,0,0],[.01,.01,.01]),'cpu'),
        moving_pose=turn,pivot=torch.zeros(3,dtype=torch.float64),axis=torch.tensor([0.,0.,1.],dtype=torch.float64))
    lever=LeverSurfaces([target[None]],0,'cpu');lever.pose=torch.tensor([[0.,0.,0.,1.,0.,0.,0.]],dtype=torch.float64)
    rows=torch.tensor([0]);p=torch.zeros(1,3,dtype=torch.float64);q=lever.pose[:,3:7];a=p[:,0]*0
    old=lever.gaps(rows,model,p,q,a,return_points=True,maximum_distance=.5)
    new=lever.gaps(rows,model,p,q,a,return_points=True,maximum_distance=.5,distance_gradients=True)
    for x,y in zip(old[:2],new[:2]):assert torch.equal(x,y)
    numeric=[];epsilon=1e-4
    for axis in range(3):
        delta=torch.zeros_like(p);delta[:,axis]=epsilon
        lo=lever.gaps(rows,model,p-delta,q,a,maximum_distance=.5)[0]
        hi=lever.gaps(rows,model,p+delta,q,a,maximum_distance=.5)[0]
        numeric.append((hi-lo)/(2*epsilon))
    numeric=torch.stack(numeric,-1)
    torch.testing.assert_close(-new[2],numeric,atol=3e-4,rtol=2e-3)
    assert ((-old[2]-numeric).norm(dim=-1)>.1).all()
    # A caller asking for physical contact normals still gets the original API.
    again=lever.gaps(rows,model,p,q,a,maximum_distance=.5)
    assert torch.equal(again[2],old[2])


def test_withdrawal_uses_tcp_surfaces_without_changing_grasp_contact_model():
    from gr00t.rl.auto_open.joint_route_guidance import ReleaseGuide
    fixed=MeshDistance(box([.2,0,0],[.01,.01,.01]),'cpu')
    complete=MeshDistance(np.concatenate((box([.2,0,0],[.01,.01,.01]),
                                         box([0,0,0],[.01,.01,.01]))),'cpu')
    model=NS(fixed=fixed,withdrawal_fixed=complete,
        moving=MeshDistance(box([.3,0,0],[.01,.01,.01]),'cpu'),
        moving_pose=lambda a:torch.stack((a*0+1,a*0,a*0,a*0),-1),
        pivot=torch.zeros(3,dtype=torch.float64),axis=torch.tensor([0.,1.,0.],dtype=torch.float64))
    lever=LeverSurfaces([np.array([[.005,0.,0.]])],0,'cpu')
    lever.pose=torch.tensor([[0.,0.,0.,1.,0.,0.,0.]],dtype=torch.float64)
    rows=torch.tensor([0]);zero=torch.zeros(1,dtype=torch.float64)
    guide=ReleaseGuide(model,None,None,lever,rows,zero-1,zero,.02,
        torch.zeros(1,13,dtype=torch.float64),None,None)
    args=(rows,torch.zeros(1,3,dtype=torch.float64),lever.pose[:,3:7],zero)
    grasp=lever.gaps(args[0],model,*args[1:],maximum_distance=.5)[0]
    withdrawal=lever.gaps(args[0],guide.model,*args[1:],maximum_distance=.5)[0]
    assert grasp>.1 and withdrawal<-.004
    assert model.fixed is fixed and guide.model.fixed is complete
