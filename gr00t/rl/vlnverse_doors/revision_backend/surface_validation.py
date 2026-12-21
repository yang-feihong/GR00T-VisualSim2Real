"""Scale-independent point-to-triangle surface checks.

Project to the triangle plane and test dimensionless oriented barycentrics;
outside the face, choose the nearest of the three clamped edge projections.
Avoid the dimensional absolute region tolerance in trimesh.closest_point.
"""
import numpy as np

def closest_points(triangles,points):
 t=np.asarray(triangles,dtype=np.float64);p=np.asarray(points,dtype=np.float64)
 assert t.shape==(len(p),3,3) and p.shape[1:]==(3,)
 a=t[:,0];u=t[:,1]-a;v=t[:,2]-a
 scale=np.sqrt(np.maximum.reduce([np.einsum('ij,ij->i',u,u),np.einsum('ij,ij->i',v,v),np.einsum('ij,ij->i',v-u,v-u)]));scale=np.where(scale>0,scale,1.)
 u=u/scale[:,None];v=v/scale[:,None];q=(p-a)/scale[:,None];n=np.cross(u,v);nn=np.einsum('ij,ij->i',n,n)
 normal_distance=np.divide(np.einsum('ij,ij->i',q,n),nn,out=np.zeros(len(p)),where=nn>0);projected=q-normal_distance[:,None]*n
 b=np.divide(np.einsum('ij,ij->i',np.cross(projected,v),n),nn,out=np.zeros(len(p)),where=nn>0);c=np.divide(np.einsum('ij,ij->i',np.cross(u,projected),n),nn,out=np.zeros(len(p)),where=nn>0)
 inside=(nn>0)&(b>=-1e-12)&(c>=-1e-12)&(b+c<=1+1e-12)
 best=np.zeros_like(q);distance=np.full(len(p),np.inf)
 for start,end in [(np.zeros_like(u),u),(u,v),(v,np.zeros_like(v))]:
  edge=end-start;den=np.einsum('ij,ij->i',edge,edge);fraction=np.clip(np.divide(np.einsum('ij,ij->i',q-start,edge),den,out=np.zeros(len(p)),where=den>0),0,1);candidate=start+fraction[:,None]*edge;d=np.einsum('ij,ij->i',candidate-q,candidate-q);mask=d<distance;best[mask]=candidate[mask];distance[mask]=d[mask]
 best[inside]=projected[inside]
 return a+best*scale[:,None]

def verify():
 from analyze_angles import OUT
 from run_full import save
 checks=[]
 for scale in (1e-5,1e-3,1.,1000.):
  origin=np.array([13.,-7.,.05]);t=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])*scale+origin
  pairs=[([.25,.25,.3],[.25,.25,0]),([.7,.7,0],[.5,.5,0]),([.25,0,0],[.25,0,0]),([-1,-1,0],[0,0,0])]
  for p,want in pairs:
   result=closest_points(t[None],(np.asarray(p)*scale+origin)[None])[0];error=float(np.linalg.norm(result-(np.asarray(want)*scale+origin)));assert error<max(1e-12,scale*1e-12);checks.append(error)
 # Actual small-mesh edge that the legacy library's dimensional tolerance misclassified.
 t=np.array([[.3048100158795105,-6.5774569589510925,.06732969686826196],[.3030489989501636,-6.577620266148791,.06431879908883842],[.30321236336832336,-6.5774569589510925,.0645981160042659]])
 p=np.array([.3043481455209565,-6.5774569589510925,.0665400156176528]);error=float(np.linalg.norm(closest_points(t[None],p[None])[0]-p));assert error<1e-12;checks.append(error)
 save(OUT/'results/surface_validation_kernel_verification.json',{'passed':True,'analytic_and_real_edge_cases':len(checks),'scales_m':[1e-5,1e-3,1.,1000.],'max_analytic_error_m':max(checks),'dimensional_fixed_absolute_region_tolerance_avoided':True})
 print('SURFACE_VALIDATOR_VERIFIED',len(checks),max(checks),flush=True)
if __name__=='__main__':verify()
