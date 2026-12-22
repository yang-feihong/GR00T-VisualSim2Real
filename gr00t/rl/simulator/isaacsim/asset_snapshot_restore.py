"""Restore typed asset snapshots without a task or geometry generator."""
from pxr import Gf, Sdf, Usd, Vt


def _source_usd_attribute_value(attribute, value):
    type_name = str(attribute.GetTypeName())
    if isinstance(value, dict) and set(value) == {"real", "imaginary"}:
        imaginary = value["imaginary"]
        quaternion = attribute.GetTypeName().type.pythonClass
        vector = type(quaternion().GetImaginary())
        return quaternion(float(value['real']), vector(*imaginary))
    if isinstance(value, list):
        if type_name in {"matrix4d", "matrix4f"}:
            matrix = Gf.Matrix4d if type_name == "matrix4d" else Gf.Matrix4f
            return matrix(*[float(item) for row in value for item in row])
        if type_name in {"float2", "texCoord2f"}:
            return Gf.Vec2f(*value)
        if type_name == "double2":
            return Gf.Vec2d(*value)
        if type_name in {
            "float3",
            "color3f",
            "point3f",
            "vector3f",
            "normal3f",
        }:
            return Gf.Vec3f(*value)
        if type_name == "double3":
            return Gf.Vec3d(*value)
        if type_name in {"float3[]", "point3f[]", "vector3f[]"}:
            return Vt.Vec3fArray([Gf.Vec3f(*item) for item in value])
        if type_name == "double3[]":
            return Vt.Vec3dArray([Gf.Vec3d(*item) for item in value])
        if type_name == "token[]":
            return Vt.TokenArray(value)
        # Shader values also contain float4/color4 and vector arrays. Use the
        # authored Sdf type rather than guessing a vector's dimension/precision.
        value_type = attribute.GetTypeName()
        constructor = value_type.type.pythonClass
        if constructor is not None:
            return constructor(value) if value_type.isArray else constructor(*value)
    return value


def _source_usd_type(value):
    if isinstance(value, bool):
        return Sdf.ValueTypeNames.Bool
    if isinstance(value, int):
        return Sdf.ValueTypeNames.Int
    if isinstance(value, float):
        return Sdf.ValueTypeNames.Double
    if isinstance(value, str):
        return Sdf.ValueTypeNames.Token
    if isinstance(value, dict):
        return Sdf.ValueTypeNames.Quatd
    if isinstance(value, list) and len(value) == 4 and all(
        isinstance(row, list) and len(row) == 4 for row in value
    ):
        return Sdf.ValueTypeNames.Matrix4d
    if isinstance(value, list) and value and isinstance(value[0], list):
        return Sdf.ValueTypeNames.Float3Array
    if isinstance(value, list) and len(value) == 3:
        return Sdf.ValueTypeNames.Double3
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return Sdf.ValueTypeNames.TokenArray
    raise TypeError(f"cannot infer USD type for {value!r}")


def restore_asset_snapshot(stage, prim_path, snapshot, inherited_snapshot=None):
    source_root = str(snapshot["stage_prim_path"])

    def destination_path(source_path, *, preserve_external=False):
        source_path = str(source_path)
        if preserve_external and source_path == source_root.rsplit("/", 1)[0]:
            return prim_path.rsplit("/", 1)[0]
        if not source_path.startswith(source_root):
            if preserve_external:
                return source_path
            raise RuntimeError(f"asset snapshot path escapes its root: {source_path}")
        return prim_path + source_path[len(source_root) :]

    expected_by_path = {
        destination_path(item["path"]): item for item in snapshot["prims"]
    }

    def custom_value(value):
        if isinstance(value, dict):
            return {key: custom_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [custom_value(item) for item in value]
        if isinstance(value, str):
            return destination_path(value, preserve_external=True)
        return value
    root_prim = stage.GetPrimAtPath(prim_path)
    actual_paths = {
        str(prim.GetPath())
        for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies())
    }
    inherited_paths = set()
    if inherited_snapshot is not None:
        inherited_root = str(inherited_snapshot["stage_prim_path"])
        inherited_paths = {
            prim_path + str(item["path"])[len(inherited_root) :]
            for item in inherited_snapshot["prims"]
        }
    print(
        f"[asset][source-restore] prim={prim_path} "
        f"actual_prims={len(actual_paths)} expected_prims={len(expected_by_path)}",
        flush=True,
    )
    for path in sorted(
        (actual_paths | inherited_paths) - set(expected_by_path), reverse=True
    ):
        # The environment clone may compose env_0 children only after this
        # spawner returns.  Author an inactive override now so those deferred
        # inherited children cannot alter this episode's scene.
        stage.OverridePrim(path).SetActive(False)

    for path, expected in expected_by_path.items():
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid() or not prim.IsActive() or prim.GetTypeName() != expected["type"]:
            prim = stage.DefinePrim(path, expected["type"])
            prim.SetActive(True)
        if isinstance(expected.get("custom_data"), dict):
            prim.SetCustomData(custom_value(expected["custom_data"]))
        if 'applied_schemas' in expected:
            prim.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit(expected['applied_schemas']))
        for name, value in expected["attributes"].items():
            attribute = prim.GetAttribute(name)
            if not attribute.IsValid():
                attribute = prim.CreateAttribute(name, _source_usd_type(value))
            attribute.Set(_source_usd_attribute_value(attribute, value))
        for name, targets in expected["relationships"].items():
            prim.CreateRelationship(name).SetTargets(
                [
                    destination_path(target, preserve_external=True)
                    for target in targets
                ]
            )
