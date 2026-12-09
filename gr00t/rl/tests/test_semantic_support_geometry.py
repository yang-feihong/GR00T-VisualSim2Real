import numpy as np
import pytest
import torch

from gr00t.rl.scene.semantic_support_geometry import read_semantic_support

DEVICES=['cpu',pytest.param('cuda:0',marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason='CUDA'))]


def plane(stage,path,xlo,xhi,ylo,yhi,z):
    from pxr import UsdGeom,UsdPhysics
    mesh=UsdGeom.Mesh.Define(stage,path)
    mesh.CreatePointsAttr([(xlo,ylo,z),(xhi,ylo,z),(xhi,yhi,z),(xlo,yhi,z)])
    mesh.CreateFaceVertexCountsAttr([3,3]);mesh.CreateFaceVertexIndicesAttr([0,1,2,0,2,3])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('right_class',['floor','wall'])
def test_ground_probe_can_span_floor_pieces_but_cannot_borrow_a_wall_base(tmp_path,device,right_class):
    from pxr import Usd
    source=tmp_path/'source.usda';stage=Usd.Stage.CreateNew(str(source))
    plane(stage,'/lower_floor',-.1,.1,-.1,.1,-.05)
    plane(stage,'/floor',-.1,.1,-.1,.0125,0.)
    plane(stage,'/right',-.1,.1,.0125,.1,0.)
    stage.GetRootLayer().Save()
    entities=[dict(id=key,raw_class=kind,source_primitives=[key]) for key,kind in [
        ('/lower_floor','floor'),('/floor','floor'),('/right',right_class)]]
    owners=np.full((17,17),-1);heights=np.full((17,17),np.nan)
    owners[4,4]=owners[8,8]=0;heights[4,4]=heights[8,8]=0.
    floor,_,proof=read_semantic_support(source,entities,
        dict(objects=[dict(owner_id=0,raw_class='floor')]),owners,heights,
        dict(shape=[17,17],x0=-.05,y0=-.05,step_m=.00625),[],device=device)
    assert floor[4,4]
    assert floor[8,8]==(right_class=='floor')
    assert proof['groups'][0]['source_backed_centers']==(2 if right_class=='floor' else 1)


@pytest.mark.parametrize('device',DEVICES)
def test_sill_probe_does_not_borrow_the_coplanar_kitchen_counter(tmp_path,device):
    from pxr import Usd
    source=tmp_path/'source.usda';stage=Usd.Stage.CreateNew(str(source))
    plane(stage,'/sill_wall',-.1,.1,0.,.05,.9)
    plane(stage,'/cabinet',-.1,.1,-.1,0.,.9)
    # This window member is outside the queried sill footprint.
    plane(stage,'/window',.2,.3,.2,.3,.9)
    stage.GetRootLayer().Save()
    entities=[dict(id=key,raw_class=kind,source_primitives=[key]) for key,kind in [
        ('/sill_wall','wall'),('/cabinet','cabinet'),('/window','window')]]
    owners=np.full((17,17),-1);heights=np.full((17,17),np.nan)
    owners[9,8]=owners[12,8]=0;heights[9,8]=heights[12,8]=.9
    mask=owners>=0
    candidate=dict(relation='windowsill_on',anchor=dict(id='/window'),room_id='r',mask=mask)
    _,windows,proof=read_semantic_support(source,entities,
        dict(objects=[dict(owner_id=0,raw_class='wall')]),owners,heights,
        dict(shape=[17,17],x0=-.05,y0=-.05,step_m=.00625),[candidate],device=device)
    assert not windows['/window'][9,8]
    assert windows['/window'][12,8]
    assert proof['groups'][1]['source_backed_centers']==1
