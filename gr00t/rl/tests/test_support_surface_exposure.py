import numpy as np
import pytest
import torch
from gr00t.rl.scene.support_surface_exposure import SourceExposure


def solid_box(low,high):
    vertices=np.array([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])
    quads=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
    return vertices[np.array([tri for a,b,c,d in quads for tri in ((a,b,c),(a,c,d))])]


def cabinet(front='closed'):
    parts=[solid_box([-.3,-.3,0],[.3,.3,.1]),solid_box([-.3,-.3,2.7],[.3,.3,2.8]),
        solid_box([-.3,-.3,.1],[-.28,.3,2.7]),solid_box([.28,-.3,.1],[.3,.3,2.7]),
        solid_box([-.28,.28,.1],[.28,.3,2.7])]
    if front=='closed':parts.append(solid_box([-.28,-.3,.1],[.28,-.28,2.7]))
    if front=='half':
        parts.append(solid_box([-.28,-.3,.1],[0.,-.28,2.7]))
        parts.append(solid_box([-.01,-.28,.1],[.01,.28,2.7]))
    return np.concatenate(parts)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_closed_internal_base_is_not_an_exterior_support(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA')
    query=SourceExposure(cabinet(),device=device)
    exposed,_=query.exposed([[0,0,.1]],np.array([.025]),.006)
    assert not exposed.any()


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_open_lower_shelf_and_low_external_platform_are_retained(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA')
    query=SourceExposure(cabinet(front='open'),device=device)
    exposed,route=query.exposed([[0,0,.1]],np.array([.025]),.006)
    assert exposed.all() and route[0]==2
    platform=SourceExposure(solid_box([-.3,-.3,0],[.3,.3,.1]),device=device)
    exposed,route=platform.exposed([[0,0,.1]],np.array([.025]),.006)
    assert exposed.all() and route[0]==1


def test_exposure_is_per_position_not_an_entire_cabinet_rejection():
    query=SourceExposure(cabinet(front='half'))
    exposed,_=query.exposed([[-.15,0,.1],[.15,0,.1]],np.array([.025,.025]),.006)
    assert exposed.tolist()==[False,True]


def test_exposure_reader_never_silently_ignores_an_unknown_collider(tmp_path):
    from pxr import Usd,UsdGeom,UsdPhysics
    from gr00t.rl.scene.support_surface_exposure import collider_triangles
    stage=Usd.Stage.CreateInMemory();root=UsdGeom.Xform.Define(stage,'/asset')
    cube=UsdGeom.Cube.Define(stage,'/asset/blocker')
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
    with pytest.raises(ValueError,match='Unsupported exterior collision primitive'):
        collider_triangles(stage,UsdGeom.XformCache(),dict(id='/asset',source_primitives=['/asset']))
