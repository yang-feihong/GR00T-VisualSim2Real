"""A collision wrapper must retain source render settings and later layers."""
import json
from pathlib import Path
import shutil

import pytest
from pxr import Sdf,Usd,UsdGeom,Gf

from gr00t.rl.vlnverse_doors.revision_publication import sha
from gr00t.rl.vlnverse_doors.revision_root_metadata import preserve,verify


def test_root_metadata_is_retained_without_overwriting_later_layer_edits(tmp_path):
    release=tmp_path/'release';scene='room';directory=release/scene
    directory.mkdir(parents=True)
    source=directory/'original_source.usd'
    stage=Usd.Stage.CreateNew(str(source))
    root=UsdGeom.Xform.Define(stage,'/Root').GetPrim();stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
    metadata=dict(cameraSettings={'position':Gf.Vec3d(1,2,3)},
                  renderSettings={'rtx:raytracing:fractionalCutoutOpacity':True},
                  collision_simplification_release='accepted_prior_revision')
    stage.GetRootLayer().customLayerData=metadata;stage.GetRootLayer().Save()
    base=directory/'baseline.usdc';shutil.copy2(source,base)
    canonical=directory/'canonical.usdc'
    layer=Sdf.Layer.CreateNew(str(canonical));layer.subLayerPaths=[str(base)]
    wrapped=Usd.Stage.Open(layer);wrapped.SetDefaultPrim(wrapped.GetPrimAtPath('/Root'))
    UsdGeom.SetStageMetersPerUnit(wrapped,1.);UsdGeom.SetStageUpAxis(wrapped,'Z');layer.Save()
    receipt=dict(source_sha256=sha(source),output_sha256={str(canonical):sha(canonical),str(base):sha(base)})
    (directory/'clearance_status.json').write_text(json.dumps(receipt))
    preserve(release,scene)
    assert layer.customLayerData['renderSettings']==metadata['renderSettings']
    assert layer.customLayerData['cameraSettings']==metadata['cameraSettings']
    assert verify(release,scene)==sorted(metadata)
    later=directory/'later.usda';added=Sdf.Layer.CreateNew(str(later));added.Save()
    layer.subLayerPaths.insert(0,str(later));layer.Save();expected=sha(canonical)
    preserve(release,scene)
    assert sha(canonical)==expected
    assert str(later) in layer.subLayerPaths
    changed=dict(layer.customLayerData);changed['cameraSettings']={'position':Gf.Vec3d(9,9,9)}
    layer.customLayerData=changed;layer.Save();expected=sha(canonical)
    with pytest.raises(ValueError,match='metadata lost'):
        preserve(release,scene)
    assert sha(canonical)==expected
