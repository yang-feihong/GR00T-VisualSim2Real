"""Exact conservative union of the same per-door sweep bounding boxes.

This is an index reduction only: every triangle that can pass any existing
per-door crop is retained. No triangle vertices or asset geometry are changed.
"""
import json,os
import numpy as np
from analyze_angles import OUT,digest

def crop_scene(records,t,g,info):
 scene=records[0]['scene_id'];dest=OUT/'cache'/(scene+'_sweep_scope.npz');meta=dest.with_suffix('.json');ids=[r['asset_id'] for r in records]
 if dest.exists() and meta.exists():
  audit=json.loads(meta.read_text())
  if audit['source_sha256']==info['source_sha256'] and audit['asset_ids']==ids:
   arrays=np.load(dest);return arrays['triangles'],arrays['groups'],audit
 bounds=[]
 for r in records:
  prefix='/Root'+r['scene_mechanism_path'];moving_ids=[i for i,p in enumerate(info['paths']) if p.startswith(prefix+'/door_panel/') or p.startswith(prefix+'/door_handle/')]
  m=t[np.isin(g,moving_ids)];assert len(m),r['asset_id'];h=np.asarray(r['hinge_position']);radius=float(np.linalg.norm((m-h)[...,:2],axis=-1).max());lo=float(m[:,:,2].min());hi=float(m[:,:,2].max())
  low=np.array([h[0]-radius-.02,h[1]-radius-.02,lo-1e-6]);high=np.array([h[0]+radius+.02,h[1]+radius+.02,hi+1e-6]);bounds.append({'asset_id':r['asset_id'],'low':low.tolist(),'high':high.tolist(),'moving_triangles':len(m)})
 keep=np.zeros(len(t),bool)
 for start in range(0,len(t),262144):
  chunk=t[start:start+262144];low=chunk.min(1);high=chunk.max(1);mask=np.zeros(len(chunk),bool)
  for b in bounds:mask|=(high>=b['low']).all(1)&(low<=b['high']).all(1)
  keep[start:start+len(chunk)]=mask
 cropped=t[keep];labels=g[keep]
 # The complete target moving bodies must survive the conservative index.
 for b,r in zip(bounds,records):
  prefix='/Root'+r['scene_mechanism_path'];moving_ids=[i for i,p in enumerate(info['paths']) if p.startswith(prefix+'/door_panel/') or p.startswith(prefix+'/door_handle/')]
  assert int(np.isin(labels,moving_ids).sum())==b['moving_triangles'],r['asset_id']
 tmp=dest.with_name(dest.stem+'.tmp.npz');np.savez_compressed(tmp,triangles=cropped,groups=labels);os.replace(tmp,dest)
 audit={'passed':True,'rule':'exact_union_of_existing_per_door_crop_boxes_v1','source_sha256':info['source_sha256'],'scene':scene,'asset_ids':ids,'input_triangles':len(t),'retained_triangles':len(cropped),'all_target_moving_geometry_preserved':True,'triangle_coordinates_unchanged':True,'bounds':bounds};meta.write_text(json.dumps(audit,indent=2));return cropped,labels,audit
