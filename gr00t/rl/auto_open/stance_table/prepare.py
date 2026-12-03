"""Prepare portable canonical CAD and current runtime targets, without simulation.

The controller's pure capture-frame initialization statements are executed
verbatim, not copied into another geometry implementation. AST selectors fail
closed if the controller's initialization structure changes. Inputs retain the
asset selection and robot CAD used for the reference reachability population.
"""
import argparse
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from .input_storage import read_input, publish_inputs
import numpy as np
import torch
from pxr import Usd, UsdGeom
from gr00t.rl.auto_open import lifecycle
from gr00t.rl.auto_open.geometry import _matrix_to_quat_np
from gr00t.rl.robot_control.geometry import (
    ColliderGeometry, read_gripper_colliders,
)
from gr00t.rl.scene.collision_grid import mesh_triangles



def robot_template():
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD
    stage = Usd.Stage.Open(str(ROBOT_USD))
    bodies = {p.GetName():p for p in stage.Traverse() if p.GetName() in ('link06','gripperMover','gripper_link')}
    xc = UsdGeom.XformCache()
    tcp = xc.GetLocalToWorldTransform(bodies['gripper_link'])
    inverse = tcp.GetInverse()
    result = {}
    geometry = read_gripper_colliders(stage, scopes=('fixed_finger', 'moving_finger'))
    for name, body, label in [('fixed', 'link06', 'fixed_finger'),
                              ('moving', 'gripperMover', 'moving_finger')]:
        geom = geometry[label]
        transform = np.asarray(xc.GetLocalToWorldTransform(bodies[body])*inverse)
        result[name] = geom.points_body@transform[:3,:3]+transform[3,:3]
    return result


def capture_frame_code():
    tree = ast.parse(Path(lifecycle.__file__).read_text())
    reset = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'reset_controller')
    blocks = [n for n in reset.body if isinstance(n, ast.If) and
              ast.unparse(n.test).startswith('robot_bodies is not None')]
    if len(blocks) != 1:
        raise ValueError('Capture-frame initialization changed; update input preparation')
    nodes = blocks[0].body
    ends = [i for i, n in enumerate(nodes) if isinstance(n, ast.Assign) and
            any(ast.unparse(t) == 'self.center_standoff_nominal_world' for t in n.targets)]
    if len(ends) != 1:
        raise ValueError('Capture-frame output boundary changed')
    return compile(ast.Module(body=nodes[:ends[0]+1], type_ignores=[]),
                   str(lifecycle.__file__), 'exec')


def canonical_cache(source, fixed, moving, panel_surface, door_q):
    """Evaluate the same reset geometry as runtime in a door-normal frame."""
    grasp = np.array([0., 0., source['handle_height']], np.float32)
    pose = np.array([0, 0, 0, 1, 0, 0, 0], np.float32)
    controller = SimpleNamespace(
        fixed_finger_body_idx=0, moving_finger_body_idx=1,
        center_geometry={
            'fixed_finger': ColliderGeometry('fixed', 'link06', fixed, ['fixed']),
            'moving_finger': ColliderGeometry('moving', 'gripperMover', moving, ['moving'])},
        grasp_center_pos=grasp, door_normal=np.array([1., 0, 0], np.float32),
        initial_ee_orientation=pose[3:], hinge_world=np.asarray(source['hinge'], np.float32),
        handle_axis_local=np.array([0., 1, 0], np.float32),
        target_tip_mid_world=grasp + np.array([.5*(panel_surface[0]-source["radius"]),0.,0.],np.float32))
    namespace = dict(vars(lifecycle))
    namespace.update(self=controller, robot_bodies=np.array([[pose, pose]]),
                     ee_pos=pose[:3], ee_quat=pose[3:],
                     handle_state=np.r_[source['axle'], door_q],
                     door_root=np.r_[np.zeros(3), door_q],
                     handle_radius=source['radius'], panel_surface=panel_surface)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(capture_frame_code(), namespace)
    result = dict(
        horizontal_orientation=controller.grasp_orientation_quat,
        center_standoff=controller.center_standoff_ee_world,
        fixed_surface_target_z=controller.fixed_surface_target_z,
        fixed_inner_center_local=controller.fixed_inner_center_local,
        grasp_center_pos=grasp,
        handle_free_axis_world=source['free_axis'],
        depth_axis=controller.open_template['depth_axis'],
        separation_axis=controller.open_template['separation_axis'],
        jaw_points=np.concatenate([fixed, moving]),
        outer_half_length=source['half_length']+source['radius'])
    return {k: np.asarray(v).tolist() for k, v in result.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--assets-root', type=Path, required=True)
    ap.add_argument('--model-snapshot', type=Path, required=True,
                    help='Saved runtime static_context containing the measured gripper model')
    args = ap.parse_args()
    with TemporaryDirectory(prefix='stance_inputs_') as directory:
        provenance = prepare_inputs(args, Path(directory))
        publish_inputs(directory)
    print(json.dumps(provenance), flush=True)


def prepare_inputs(args, directory):
    sources_bytes = read_input('sources.json')
    (directory/'sources.json').write_bytes(sources_bytes)
    sources = json.loads(sources_bytes)
    template = robot_template()
    np.savez_compressed(directory/'jaw_template.npz',**template)
    records = []
    for i, source in enumerate(sources):
        asset = args.assets_root / source['source_usd'].split('/door_assets/', 1)[1]
        stage = Usd.Stage.Open(str(asset))
        panel = next(p for p in stage.Traverse() if p.GetName() == 'door_panel')
        handle = next(p for p in stage.Traverse() if p.GetName() == 'door_handle')
        xc = UsdGeom.XformCache()
        hx = xc.GetLocalToWorldTransform(handle)
        hp = np.array(hx.ExtractTranslation())
        normal = np.asarray(source['normal_world'])
        tangent = np.cross([0.,0.,1.],normal)
        basis = np.column_stack([normal,tangent,[0.,0.,1.]])
        side = 1. if source['robot_side']=='positive_x' else -1.
        reference_normal = side*normal
        reference_basis = np.column_stack([reference_normal,np.cross([0.,0.,1.],reference_normal),[0.,0.,1.]])
        # Runtime installs source-world CAD in a normalized door frame; the
        # candidate articulation's own body axes are not the runtime body axes.
        door_q = _matrix_to_quat_np(basis.T@reference_basis)
        all_tri = [mesh_triangles(p,xc) for p in Usd.PrimRange(handle) if p.IsA(UsdGeom.Mesh)]
        chosen = [tri for tri in all_tri if np.dot(tri.reshape(-1,3).mean(0)-hp,normal)>0]
        local = (np.concatenate(chosen).reshape(-1,3)-hp)@reference_basis
        center_local = (local.min(0)+local.max(0))/2
        center = hp+reference_basis@center_local
        height = float(center[2]);offset=np.array([0.,0.,height])
        lever_tri=(np.concatenate(chosen)-center)@basis+offset
        panel_tri=(np.concatenate([mesh_triangles(p,xc) for p in Usd.PrimRange(panel)
                                  if p.IsA(UsdGeom.Mesh)])-center)@basis+offset
        panel_position=np.asarray(source["reference_center"])
        panel_surface=np.array([np.dot(panel_position-center,normal)+source['panel_thickness_m']/2,0.,height])
        radius=float((local[:,2].max()-local[:,2].min())/2)
        half=float((local[:,1].max()-local[:,1].min())/2-radius)
        free_axis=basis.T@reference_basis@np.array([0.,float(np.sign(center_local[1])),0.])
        normalized=dict(source,handle_height=height,radius=radius,half_length=half,
                        free_axis=free_axis.tolist())
        cache=canonical_cache(normalized,template['fixed'],template['moving'],panel_surface,door_q)
        record={k:v for k,v in normalized.items() if k not in ('cache','normal_world','source_usd')}
        record.update(cache=cache,cad=f'case_{i:02d}.npz',source_asset=str(asset),
                      source_asset_sha256=hashlib.sha256(stage.Flatten().ExportToString().encode()).hexdigest())
        np.savez_compressed(directory/record['cad'],lever=lever_tri.astype(np.float32),panel=panel_tri.astype(np.float32))
        records.append(record)
    (directory/'cases.json').write_text(json.dumps(records, indent=2)+'\n')
    payload = torch.load(args.model_snapshot, weights_only=False, map_location='cpu')
    model = payload['model']
    packed = {k: np.asarray(v) for k, v in model.items() if k not in ('fixed_parts', 'moving_parts')}
    for kind in ('fixed_parts', 'moving_parts'):
        packed[kind+'_lengths'] = np.array([len(v) for v in model[kind]])
        packed[kind] = np.concatenate([np.asarray(v) for v in model[kind]])
    np.savez_compressed(directory/'gripper_model.npz', **packed)
    provenance = dict(lifecycle_sha256=hashlib.sha256(Path(lifecycle.__file__).read_bytes()).hexdigest(),
                      model_snapshot=str(args.model_snapshot),
                      model_snapshot_sha256=hashlib.sha256(args.model_snapshot.read_bytes()).hexdigest(),
                      cases=len(records))
    (directory/'preparation.json').write_text(json.dumps(provenance, indent=2)+'\n')
    return provenance


if __name__ == '__main__':
    main()


def kinematic_orientation(case):
    """Run the production wrist-frame selection using pivot/side metadata only.

    No handle mesh, radius, section, cached contact target or legacy capture
    frame is read. The AST boundary is the same reset block used above.
    """
    tree=ast.parse(Path(lifecycle.__file__).read_text())
    reset=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='reset_controller')
    block=next(n for n in reset.body if isinstance(n,ast.If) and
               ast.unparse(n.test).startswith('robot_bodies is not None'))
    def assigns(node,name):
        return isinstance(node,ast.Assign) and any(ast.unparse(t)==name for t in node.targets)
    begin=next(i for i,n in enumerate(block.body) if assigns(n,'desired_axis_world'))
    end=next(i for i,n in enumerate(block.body) if assigns(n,'self.grasp_orientation_quat'))
    code=compile(ast.Module(body=block.body[begin:end+1],type_ignores=[]),str(lifecycle.__file__),'exec')
    q=np.array([1.,0,0,0] if case['robot_side']=='positive_x' else [0.,0,0,1.],np.float32)
    controller=SimpleNamespace(door_normal=np.array([1.,0,0],np.float32),
        handle_axis_local=np.array([0.,1.,0],np.float32),hinge_world=np.asarray(case['hinge'],np.float32))
    namespace=dict(vars(lifecycle));namespace.update(self=controller,
        handle_state=np.r_[case['axle'],q],door_root=np.r_[np.zeros(3),q],ee_quat=np.array([1.,0,0,0],np.float32))
    exec(code,namespace)
    return controller.grasp_orientation_quat
