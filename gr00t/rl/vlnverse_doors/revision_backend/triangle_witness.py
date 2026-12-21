"""Construct actual triangle-surface witnesses; FCL contact.pos is not assumed exact."""
import numpy as np

def intersection(a,b,tolerance=1e-8):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
 na=np.cross(a[1]-a[0],a[2]-a[0]);nb=np.cross(b[1]-b[0],b[2]-b[0]);la=np.linalg.norm(na);lb=np.linalg.norm(nb)
 if min(la,lb)<1e-16:return None
 na/=la;nb/=lb
 def inside(p,t):
  e=t[1]-t[0];f=t[2]-t[0];v=p-t[0];ee=e@e;ef=e@f;ff=f@f;det=ee*ff-ef*ef
  if det<1e-24:return False
  u=(ff*(v@e)-ef*(v@f))/det;w=(ee*(v@f)-ef*(v@e))/det
  return u>=-tolerance and w>=-tolerance and u+w<=1+tolerance
 if np.linalg.norm(np.cross(na,nb))<1e-8 and abs((a[0]-b[0])@nb)<tolerance:
  from shapely.geometry import Polygon
  drop=int(np.argmax(np.abs(na)));keep=[i for i in range(3) if i!=drop];g=Polygon(a[:,keep]).intersection(Polygon(b[:,keep]))
  if g.is_empty:return None
  pt=g.representative_point() if g.area>0 else g.centroid;out=np.zeros(3);out[keep]=[pt.x,pt.y];out[drop]=a[0,drop]-(na[keep]@(out[keep]-a[0,keep]))/na[drop];return out
 points=[]
 for src,dst,n in [(a,b,nb),(b,a,na)]:
  for i in range(3):
   x=src[i];y=src[(i+1)%3];dx=(x-dst[0])@n;dy=(y-dst[0])@n
   if abs(dx)<=tolerance and inside(x,dst):points.append(x)
   if abs(dx-dy)>1e-16:
    u=dx/(dx-dy)
    if -tolerance<=u<=1+tolerance:
     p=x+u*(y-x)
     if inside(p,dst):points.append(p)
 return np.mean(points,axis=0) if points else None
