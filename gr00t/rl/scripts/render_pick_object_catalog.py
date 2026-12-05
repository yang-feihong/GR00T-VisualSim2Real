"""Render native textured objects and every reviewed resting class without changing admission.

Run in the Isaac Python environment with pyrender/PyOpenGL and PYOPENGL_PLATFORM=egl.
Use --names for a preview; the manifest binds every rendered class to its review entry.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
if importlib.util.find_spec('pxr') is None and not os.environ.get('PICK_CATALOG_USD_BOOTSTRAPPED'):
    from gr00t.rl.pick.object_benchmark.cli import python_environment
    environment = python_environment()
    environment['PICK_CATALOG_USD_BOOTSTRAPPED'] = '1'
    os.execve(sys.executable, [sys.executable, *sys.argv], environment)

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import numpy as np
from PIL import Image, ImageDraw
import pyrender
import trimesh
from pxr import Usd, UsdGeom


def camera_pose(direction, target):
    backward = np.asarray(direction, dtype=float)
    backward /= np.linalg.norm(backward)
    up = np.array([0., 0., 1.]) if abs(backward[2]) < .99 else np.array([0., 1., 0.])
    right = np.cross(up, backward); right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    pose = np.eye(4); pose[:3,:3] = np.column_stack([right, up, backward])
    pose[:3,3] = np.asarray(target) + backward * 2.
    return pose


def native_mesh(asset):
    if asset.get('asset_schema') == 'authored_compound_asset_v1':
        from gr00t.rl.pick.authored_assets import visual_meshes
        return visual_meshes(asset)
    stage = Usd.Stage.Open(asset['usd_path'])
    surface = UsdGeom.Mesh(stage.GetPrimAtPath('/Object/Scan'))
    vertices = np.asarray(surface.GetPointsAttr().Get(), dtype=float)
    counts = np.asarray(surface.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(surface.GetFaceVertexIndicesAttr().Get())
    if not np.all(counts == 3):
        raise ValueError('Expected native triangulated visual mesh')
    faces = indices.reshape(-1, 3)
    uv_attr = UsdGeom.PrimvarsAPI(surface).GetPrimvar('st')
    texture_path = Path(asset['usd_path']).with_name('albedo.png')
    if uv_attr and uv_attr.HasValue() and texture_path.exists():
        uv = np.asarray(uv_attr.ComputeFlattened(), dtype=float)
        if uv_attr.GetInterpolation() == 'faceVarying':
            vertices = vertices[faces].reshape(-1, 3)
            faces = np.arange(len(vertices)).reshape(-1, 3)
        visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=Image.open(texture_path).convert('RGB'))
        mesh = trimesh.Trimesh(vertices, faces, visual=visual, process=False)
    else:
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        mesh.visual.vertex_colors = [190, 150, 60, 255]
    return mesh


def render_assets(output, names=None):
    from gr00t.rl.pick.asset_library import installed_assets
    from gr00t.rl.pick.settled_poses.catalog import REGISTRY, classes_for_asset
    registry = json.loads(REGISTRY.read_text())
    admission_path = ROOT/'gr00t/rl/config/pick/object_benchmark_v1/admission.csv'
    admission = {r['source_asset']:r for r in csv.DictReader(admission_path.open())}
    assets = {a['name']:a for a in installed_assets()}
    selected = sorted(registry['assets']) if not names else names
    output.mkdir(parents=True, exist_ok=True)
    renderer = pyrender.OffscreenRenderer(480, 384)
    objects = []
    try:
        for index, name in enumerate(selected):
            asset = assets[name]; entry = classes_for_asset(asset)
            record = admission.get(name, dict(object_zh=asset.get('object_zh',name),
                admitted='False',reason='object_benchmark_missing',complete_successes=0,comfortable_attempts=0))
            folder = output/name; folder.mkdir(exist_ok=True)
            source = native_mesh(asset)
            support = np.load(Path(asset['usd_path']).with_name('collision_support.npy'))
            diameter = float(2*np.linalg.norm(support,axis=1).max())
            frame = max(.055, diameter*1.30)
            background = [.38,.43,.50,1] if name == 'photo_product_bottle' else [1,1,1,1]
            scene = pyrender.Scene(bg_color=background,ambient_light=[.60,.60,.60])
            sources = source if isinstance(source, list) else [source]
            nodes = [scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=True)) for mesh in sources]
            floor = trimesh.creation.box(extents=[frame*3,frame*3,.004])
            floor.visual.vertex_colors=[150,159,168,255]
            floor_node = pyrender.Node(mesh=pyrender.Mesh.from_trimesh(floor,smooth=False),matrix=np.eye(4))
            floor_node.matrix[:3,3]=[0,0,-.002]
            camera = pyrender.OrthographicCamera(xmag=frame*.625,ymag=frame*.5,znear=.01,zfar=10.)
            cam_node = scene.add(camera)
            for direction, intensity in [([1,-2,3],2.8),([-2,1,1],1.3),([1,2,2],1.3)]:
                scene.add(pyrender.DirectionalLight(color=np.ones(3),intensity=intensity),pose=camera_pose(direction,[0,0,0]))
            def draw(rotation,direction,path,ground=False,triad=False):
                rotated=support@rotation.T
                transform=np.eye(4);transform[:3,:3]=rotation
                if ground:transform[2,3]=-float(rotated[:,2].min())
                for node in nodes:
                    scene.set_pose(node,transform)
                target=(rotated.min(0)+rotated.max(0))/2+transform[:3,3]
                pose=camera_pose(direction,target);scene.set_pose(cam_node,pose)
                if ground:scene.add_node(floor_node)
                rgb,_=renderer.render(scene,flags=pyrender.RenderFlags.RGBA | pyrender.RenderFlags.SHADOWS_DIRECTIONAL)
                if ground:scene.remove_node(floor_node)
                im=Image.alpha_composite(Image.new("RGBA",(rgb.shape[1],rgb.shape[0]),(255,255,255,255)),Image.fromarray(rgb)).convert("RGB")
                if triad:
                    painter=ImageDraw.Draw(im);origin=np.array([432.,335.])
                    painter.rounded_rectangle((385,285,477,379),radius=8,fill=(255,255,255))
                    for axis,(color,label) in enumerate([('#d64c49','X'),('#389568','Y'),('#397bc4','Z')]):
                        vector=pose[:3,:3].T@rotation[:,axis]
                        end=origin+np.array([vector[0],-vector[1]])*29
                        painter.line([tuple(origin),tuple(end)],fill=color,width=3)
                        painter.text(tuple(end+np.array([1,-6])),label,fill=color)
                    painter.ellipse((429,332,435,338),fill='#40515c')
                im.save(path,quality=89,subsampling=0)
            views=[]
            for label,direction in [('front',[0,-1,0]),('right',[1,0,0]),('top',[0,0,1]),('isometric',[1,-1,.8])]:
                path=folder/f'{label}.jpg';draw(np.eye(3),direction,path)
                views.append(dict(view=label,image=str(path.relative_to(output))))
            poses=[]
            for group in entry['classes']:
                cid=group['class_id'];path=folder/f'pose_{cid:03}.jpg'
                rotation=np.array(group['rotation'])
                draw(rotation,[1,-1,.8],path,ground=True,triad=True)
                poses.append(dict(class_id=cid,image=str(path.relative_to(output)),rotation=group['rotation'],up_native=group['up_native']))
            objects.append(dict(name=name,object_zh=record['object_zh'] or asset.get('object_zh',name),admitted=record['admitted']=='True',reason=record['reason'],size_m=asset['size_m'],mass_kg=asset['mass_kg'],mass_status=asset.get('mass_status'),successes=int(record['complete_successes']),attempts=int(record['comfortable_attempts']),frame_height_m=frame,class_count=len(poses),source_fingerprint=entry['source_fingerprint'],catalog_id=entry['catalog_id'],views=views,poses=poses))
            print('RENDERED',index+1,'/',len(selected),name,'poses',len(poses),flush=True)
    finally:
        renderer.delete()
    manifest=dict(protocol=registry['protocol'],review_sha256=hashlib.sha256(REGISTRY.read_bytes()).hexdigest(),admission_sha256=hashlib.sha256(admission_path.read_bytes()).hexdigest(),angular_resolution_deg=registry['angular_resolution_deg'],image_size=[480,384],objects=objects)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--names',nargs='+')
    args=parser.parse_args();render_assets(args.output,args.names)
