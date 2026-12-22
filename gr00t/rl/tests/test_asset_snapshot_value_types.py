"""Snapshot round trips preserve shader vectors and typed arrays."""
import pytest
from pxr import Sdf, Usd
from gr00t.rl.simulator.isaacsim.asset_snapshot_restore import _source_usd_attribute_value


@pytest.mark.parametrize('value_type,value', [
    (Sdf.ValueTypeNames.Float4, [.1,.2,.3,.4]),
    (Sdf.ValueTypeNames.Color4f, [.1,.2,.3,.4]),
    (Sdf.ValueTypeNames.Double4, [.1,.2,.3,.4]),
    (Sdf.ValueTypeNames.Half3, [1,2,3]),
    (Sdf.ValueTypeNames.TexCoord2fArray, [[.1,.2],[.3,.4]]),
    (Sdf.ValueTypeNames.Float4Array, [[1,2,3,4]]),
    (Sdf.ValueTypeNames.FloatArray, [.1,.2,.3]),
    (Sdf.ValueTypeNames.Quath, dict(real=1,imaginary=[0,0,0])),
    (Sdf.ValueTypeNames.Quatf, dict(real=1,imaginary=[0,0,0])),
    (Sdf.ValueTypeNames.Quatd, dict(real=1,imaginary=[0,0,0])),
])
def test_restore_authored_type_is_settable(value_type,value):
    stage=Usd.Stage.CreateInMemory()
    attr=stage.DefinePrim('/Shader').CreateAttribute('inputs:value',value_type)
    typed=_source_usd_attribute_value(attr,value)
    assert isinstance(typed,value_type.type.pythonClass)
    attr.Set(typed)
    assert attr.Get()==typed
