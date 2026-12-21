"""Read-only 3-D current-collision sweep, independent of authored 90-degree limits.

Run with the mounted analysis container; outputs and dependencies stay in /output.
No USD is saved. Door motion is unlocked, lever neutral, vertical measured hinge.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MPLBACKEND','Agg')
import json,math,time,hashlib,argparse,collections,sys
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics
from gr00t.rl.simulator.isaacsim.collision_mesh import indexed_world_mesh
from gr00t.rl.vlnverse_doors.initial_clearance import collision_triangles
OUT=Path('/output')

def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def enabled(p):
 q=p
 while q and not q.HasAPI(UsdPhysics.CollisionAPI):q=q.GetParent()
 return bool(q and UsdPhysics.CollisionAPI(q).GetCollisionEnabledAttr().Get() is not False)

def triangles(p,cache):
 if p.IsA(UsdGeom.Mesh):
  v,f=indexed_world_mesh(p,cache);return v[f]
 if p.IsA(UsdGeom.Cube):return collision_triangles(p,cache)
 # All real source primitive types must be represented or flagged explicitly.
 import trimesh
 if p.IsA(UsdGeom.Cylinder):
  sh=UsdGeom.Cylinder(p);mesh=trimesh.creation.cylinder(radius=sh.GetRadiusAttr().Get(),height=sh.GetHeightAttr().Get(),sections=96);axis=sh.GetAxisAttr().Get()
 elif p.IsA(UsdGeom.Sphere):
  sh=UsdGeom.Sphere(p);mesh=trimesh.creation.icosphere(subdivisions=3,radius=sh.GetRadiusAttr().Get());axis='Z'
 elif p.IsA(UsdGeom.Capsule):
  sh=UsdGeom.Capsule(p);mesh=trimesh.creation.capsule(radius=sh.GetRadiusAttr().Get(),height=sh.GetHeightAttr().Get(),count=[32,32]);axis=sh.GetAxisAttr().Get()
 else:raise ValueError('unsupported collider '+str(p.GetPath())+' type '+p.GetTypeName())
 v=np.asarray(mesh.vertices)
 if axis=='X':v=v[:,[2,1,0]]
 elif axis=='Y':v=v[:,[0,2,1]]
 m=np.asarray(cache.GetLocalToWorldTransform(p));return (v@m[:3,:3]+m[3,:3])[mesh.faces]

def clean(t):
 t=np.asarray(t,dtype=np.float64).reshape(-1,3,3)
 good=np.isfinite(t).all((1,2)) & (np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>1e-12)
 return t[good]

def extract_scene(records):
 scene=records[0]['scene_id'];dest=OUT/'cache'/(scene+'_surfaces.npz');meta=dest.with_suffix('.json')
 source=records[0]['scene_usd_path'];sha=digest(source)
 if dest.exists() and meta.exists() and json.loads(meta.read_text()).get('source_sha256')==sha:
  d=np.load(dest);return d['triangles'],d['groups'],json.loads(meta.read_text())
 s=Usd.Stage.Open(source);cache=UsdGeom.XformCache();parts=[];groups=[];names=[];kinds=[]
 for p in s.Traverse(Usd.TraverseInstanceProxies()):
  if not p.IsA(UsdGeom.Gprim) or not enabled(p):continue
  if p.IsA(UsdGeom.Mesh) or p.GetTypeName() in ('Cube','Cylinder','Capsule','Sphere'):
   t=clean(triangles(p,cache))
   if not len(t):continue
   names.append(str(p.GetPath()));kinds.append(p.GetTypeName());parts.append(t.astype(np.float64));groups.append(np.full(len(t),len(names)-1,dtype=np.int32))
  else:raise ValueError('unhandled enabled geometry '+str(p.GetPath())+' '+p.GetTypeName())
 t=np.concatenate(parts);g=np.concatenate(groups);np.savez_compressed(dest,triangles=t,groups=g)
 info={'scene':scene,'source_usd':source,'source_sha256':sha,'paths':names,'types':kinds,'triangles':len(t),'colliders':len(names)};meta.write_text(json.dumps(info,indent=2));return t,g,info

def masks_for_door(r,g,info):
 prefix='/Root'+r['scene_mechanism_path'];types=[]
 for p in info['paths']:
  if p.startswith(prefix+'/door_panel/') or p.startswith(prefix+'/door_handle/'):types.append(1)
  elif p.startswith(prefix+'/source_frame/') or p.startswith(prefix+'/root_'):types.append(2)
  elif p.startswith(prefix+'/'):types.append(3) # synthetic unlocked latch and guides excluded
  else:types.append(0)
 tags=np.asarray(types,dtype=np.int8)[g]
 return tags

def model(t):
 import fcl
 t=np.asarray(t,dtype=np.float64).reshape(-1,3,3);v=np.ascontiguousarray(t.reshape(-1,3),dtype=np.float64);f=np.arange(len(v),dtype=np.int32).reshape(-1,3)
 b=fcl.BVHModel();b.beginModel(len(v),len(f));b.addSubModel(v,f);b.endModel();return b

class Query:
 def __init__(self,moving,static,labels,paths,hinge,sign):
  import fcl
  self.fcl=fcl;self.hinge=np.asarray(hinge);self.sign=sign;self.labels=labels;self.paths=paths
  self.radius=float(np.linalg.norm((moving-self.hinge)[...,:2],axis=-1).max());self.moving=model(moving-self.hinge);self.static=model(static-self.hinge)
  self.moving_triangles=np.asarray(moving)-self.hinge;self.static_triangles=np.asarray(static)-self.hinge
  self.a=fcl.CollisionObject(self.moving);self.b=fcl.CollisionObject(self.static)
 def __call__(self,angle):
  fcl=self.fcl;a=math.radians(angle*self.sign);c,s=math.cos(a),math.sin(a);rot=np.array([[c,-s,0],[s,c,0],[0,0,1]],dtype=float)
  self.a.setTransform(fcl.Transform(rot,np.zeros(3)))
  res=fcl.DistanceResult();d=fcl.distance(self.a,self.b,fcl.DistanceRequest(enable_nearest_points=True),res)
  b=int(res.b2);pa,pb=(np.asarray(p)+self.hinge for p in res.nearest_points)
  collision=d<=0
  if collision:
   cr=fcl.CollisionResult();fcl.collide(self.a,self.b,fcl.CollisionRequest(num_max_contacts=16,enable_contact=True),cr)
   from triangle_witness import intersection
   verified=False
   for contact in cr.contacts:
    i,j=int(contact.b1),int(contact.b2)
    if not (0<=i<len(self.moving_triangles) and 0<=j<len(self.static_triangles)):continue
    point=intersection(self.moving_triangles[i]@rot.T,self.static_triangles[j])
    if point is not None:
     pa=pb=point+self.hinge;b=j;verified=True;break
   if not verified:raise ValueError('FCL collision has no verified triangle intersection at angle '+str(angle))
  label=int(self.labels[b]) if 0<=b<len(self.labels) else None
  return {'angle_deg':float(angle),'distance_m':float(max(d,0)),'collision':bool(collision),'moving_point':pa.tolist(),'fixed_point':pb.tolist(),'blocker_path':self.paths[label] if label is not None else None,'fixed_triangle_index':b,'witness_method':'exact_triangle_intersection' if collision else 'FCL_nearest_surface_points'}

def crop_static(t,g,hinge,radius,lo,hi):
 low=np.asarray([hinge[0]-radius-.02,hinge[1]-radius-.02,lo-1e-6]);high=np.asarray([hinge[0]+radius+.02,hinge[1]+radius+.02,hi+1e-6]);mask=(t.max(1)>=low).all(1)&(t.min(1)<=high).all(1)
 return t[mask],g[mask]

def prepare_queries(r,t,g,info):
 tags=masks_for_door(r,g,info);m=t[tags==1];assert len(m),r['asset_id']
 h=np.asarray(r['hinge_position']);radius=np.linalg.norm((m-h)[...,:2],axis=-1).max();lo=m[:,:,2].min();hi=m[:,:,2].max()
 queries={};geos={'moving':m}
 for kind,mask in [('frame',tags==2),('room',tags==0)]:
  st,sg=crop_static(t[mask],g[mask],h,radius,lo,hi);geos[kind]=st;geos[kind+'_groups']=sg
  queries[kind]=Query(m,st,sg,info['paths'],h,r['opening_world_z_sign']) if len(st) else None
 return queries,geos

# Global interval certification: a rotated vertex moves at most R * delta_angle.
# Endpoint distances cover the whole interval when their safe radii overlap.
CONTACT_TOLERANCE_M=0.00005
ANGLE_PRECISION_DEG=0.025
MIN_INTERVAL_DEG=0.0005

def sweep(query,upper=180.,with_curve=True):
 if query is None:return {'status':'no_obstacles_in_swept_height','clear_through_deg':upper,'first_event':None,'query_count':0,'curve':[]}
 memo={};certified=0;uncertain=[]
 def q(a):
  a=round(float(a),9)
  if a not in memo:memo[a]=query(a)
  return memo[a]
 def hit(v):return v['collision'] or v['distance_m']<=CONTACT_TOLERANCE_M
 def search(a,b,qa,qb):
  nonlocal certified
  delta=math.radians(b-a)*query.radius
  if not hit(qa) and not hit(qb) and qa['distance_m']+qb['distance_m']>delta+2*CONTACT_TOLERANCE_M:
   certified+=1;return None
  if hit(qa):return {'lower_deg':a,'upper_deg':a,'sample':qa,'confirmed':True}
  if b-a<=ANGLE_PRECISION_DEG and hit(qb):return {'lower_deg':a,'upper_deg':b,'sample':qb,'confirmed':True}
  if b-a<=MIN_INTERVAL_DEG:
   uncertain.append([a,b]);return {'lower_deg':a,'upper_deg':b,'sample':qa if qa['distance_m']<qb['distance_m'] else qb,'confirmed':False}
  mid=(a+b)/2;qm=q(mid)
  left=search(a,mid,qa,qm)
  return left if left is not None else search(mid,b,qm,qb)
 initial=q(0.)
 if hit(initial):event={'lower_deg':0.,'upper_deg':0.,'sample':initial,'confirmed':True};status='initial_contact_or_overlap'
 else:
  event=None;a=0.;qa=initial
  for b in np.arange(1.,upper+0.0001,1.):
   qb=q(b);event=search(a,float(b),qa,qb)
   if event is not None:
    if not event['confirmed']:
     lower=event['lower_deg']
     for later in np.arange(lower+.0025,min(upper,lower+ANGLE_PRECISION_DEG)+1e-10,.0025):
      observed=q(later)
      if hit(observed):
       event={'lower_deg':lower,'upper_deg':float(later),'sample':observed,'confirmed':True};break
    break
   a=float(b);qa=qb
  status=('contact_bracket' if event and event['confirmed'] else 'unresolved_near_contact') if event else 'clear_to_scan_cap'
 # Curves are diagnostic postures only: later free angles never replace the
 # first event on the connected opening path from closed.
 curve=[q(a) for a in np.arange(0.,upper+.0001,1.)] if with_curve else [memo[a] for a in sorted(memo) if a==int(a)]
 return {'status':status,'scan_cap_deg':upper,'clear_through_deg':event['lower_deg'] if event else upper,'first_event':event,'initial':initial,'curve':curve,'query_count':len(memo),'certified_intervals':certified,'unresolved_intervals':uncertain,'max_radius_m':query.radius}

def result_for_door(r,t,g,info):
 start=time.time();queries,geos=prepare_queries(r,t,g,info)
 results={k:sweep(q,with_curve=False) for k,q in queries.items()}
 current=min(results,key=lambda k:results[k]['clear_through_deg']);limit=results[current]
 # Reuse already-computed samples; never evaluate physically unreachable post-contact poses just to draw a curve.
 end=limit['first_event']['upper_deg'] if limit.get('first_event') else 180.
 for kind,x in results.items():
  x['curve']=[v for v in x['curve'] if v['angle_deg']<=end]
  if kind==current and x.get('first_event'):
   sample=x['first_event']['sample']
   if not x['curve'] or x['curve'][-1]['angle_deg']!=sample['angle_deg']:x['curve'].append(sample)
 # 180 degrees is the experimental cap, never an inferred physical stop.
 event=limit['first_event'];qualified=limit['status'] not in ('initial_contact_or_overlap','unresolved_near_contact')
 if limit['status'] in ('clear_to_scan_cap','no_obstacles_in_swept_height'):recommendation={'status':'lower_bound_only','geometric_bound_deg':180.,'proposed_working_limit_deg':None,'reason':'No contact found up to the 180-degree study cap; true hinge stop unknown.'}
 elif qualified:
  recommendation={'status':'reviewable_geometric_estimate','geometric_bound_deg':event['lower_deg'],'contact_interval_deg':[event['lower_deg'],event['upper_deg']],'proposed_working_limit_deg':math.floor(max(0.,event['lower_deg']-.5)*10)/10,'angular_reserve_deg':.5,'reason':'Conservative pre-contact angle for this fixed scene; not a verified hinge rating.'}
 else:recommendation={'status':'manual_review_required','geometric_bound_deg':limit['clear_through_deg'],'proposed_working_limit_deg':None,'reason':'Initial contact or unresolved near-contact prevents a supported connected-path maximum.'}
 stem=r['asset_id'].replace(':','_');np.savez_compressed(OUT/'cache'/(stem+'_door_geometry.npz'),**geos)
 row={'asset_id':r['asset_id'],'scene_id':r['scene_id'],'label':r['atlas_label'],'record':r,'current_geometry':results,'limiting_category':current,'recommendation':recommendation,'mechanical_hinge_limit':'unknown; not determined by the current collision sweep','geometry_cache':str(OUT/'cache'/(stem+'_door_geometry.npz')),'source_scene_sha256':info['source_sha256'],'current_triangle_counts':{k:len(geos[k]) for k in ('moving','frame','room')},'diagnostic_curve_policy':'cached samples through the first connected obstruction only','elapsed_s':round(time.time()-start,3)}
 (OUT/'results'/(stem+'.json')).write_text(json.dumps(row,ensure_ascii=False,indent=2));return row

if __name__=='__main__':
 raise SystemExit('Use run_offline.py for the complete all-door offline pipeline.')
