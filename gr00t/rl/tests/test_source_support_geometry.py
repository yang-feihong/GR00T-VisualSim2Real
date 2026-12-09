import numpy as np
import pytest
import torch

from gr00t.rl.scene.source_support_geometry import read_source_support


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda:0',marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason='CUDA'))])
def test_floor_cannot_supply_a_furniture_top_but_the_existing_probe_margin_is_preserved(tmp_path,device):
    from pxr import Usd,UsdGeom,UsdPhysics
    stage=Usd.Stage.CreateNew(str(tmp_path/'source.usda'))
    def plane(path,lo,hi,z,ylo=None,yhi=None):
        ylo=lo if ylo is None else ylo;yhi=hi if yhi is None else yhi
        mesh=UsdGeom.Mesh.Define(stage,path)
        mesh.CreatePointsAttr([(lo,ylo,z),(hi,ylo,z),(hi,yhi,z),(lo,yhi,z)])
        mesh.CreateFaceVertexCountsAttr([3,3]);mesh.CreateFaceVertexIndicesAttr([0,1,2,0,2,3])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    plane('/floor',-1,1,0)
    plane('/foot',-.005,.005,.001)
    plane('/table',.05,.15,.5,ylo=-.05,yhi=.05)
    stage.GetRootLayer().Save()
    entities=[dict(id=p,source_primitives=[p]) for p in ['/floor','/foot','/table']]
    support=dict(objects=[dict(asset='/foot',owner_id=0,raw_class='table'),
        dict(asset='/table',owner_id=1,raw_class='table')])
    # The scene-wide flatness test accepts the first center by borrowing floor.
    # The tabletop's center at .075 is only one probe half-width from its edge;
    # a second erosion of a previously qualified owner grid would remove it.
    owners=np.array([[0,1,1]]);heights=np.array([[.001,.5,.5]])
    accepted,evidence=read_source_support(tmp_path/'source.usda',entities,support,
        owners,heights,0.,0.,.075,device=device)
    assert accepted.tolist()==[[False,True,False]]
    assert evidence['assets'][0]['source_backed_centers']==0
    assert evidence['assets'][1]['source_backed_centers']==1
