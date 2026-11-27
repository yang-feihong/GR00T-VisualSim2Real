"""FP64 triangle/rounded-OBB support certificates, entirely on the GPU."""
import torch
import warp as wp
mat43d=wp.types.matrix(shape=(4,3),dtype=wp.float64)
wp.set_module_options({'enable_backward':False,'fast_math':False})
@wp.func
def row3(p:mat43d,i:int):
 return wp.vec3d(p[i,0],p[i,1],p[i,2])
@wp.func
def closest(p:mat43d,count:int):
 best=row3(p,0);best2=wp.dot(best,best);ii=int(0);jj=int(0);kk=int(0);size=int(1)
 for i in range(1,4):
  v=row3(p,i);norm=wp.dot(v,v)
  if count>i and norm<best2:
   best=v;best2=norm;ii=i;jj=i;kk=i;size=1
 for i in range(4):
  for j in range(i+1,4):
   a=row3(p,i);edge=row3(p,j)-a;t=-wp.dot(a,edge)/wp.max(wp.dot(edge,edge),wp.float64(1.e-30));v=a+t*edge;norm=wp.dot(v,v)
   if count>j and t>wp.float64(0.) and t<wp.float64(1.) and norm<best2:
    best=v;best2=norm;ii=i;jj=j;kk=i;size=2
 for i in range(4):
  for j in range(i+1,4):
   for k in range(j+1,4):
    a=row3(p,i);u=row3(p,j)-a;v=row3(p,k)-a;uu=wp.dot(u,u);vv=wp.dot(v,v);uv=wp.dot(u,v);au=wp.dot(a,u);av=wp.dot(a,v);det=uu*vv-uv*uv
    ss=(uv*av-vv*au)/wp.max(det,wp.float64(1.e-30));tt=(uv*au-uu*av)/wp.max(det,wp.float64(1.e-30));value=a+ss*u+tt*v;norm=wp.dot(value,value)
    if count>k and det>wp.float64(1.e-24) and ss>wp.float64(0.) and tt>wp.float64(0.) and ss+tt<wp.float64(1.) and norm<best2:
     best=value;best2=norm;ii=i;jj=j;kk=k;size=3
 a=row3(p,0);u=row3(p,1)-a;v=row3(p,2)-a;w=row3(p,3)-a;cross=wp.cross(v,w);det=wp.dot(u,cross);divisor=wp.float64(1.)
 if wp.abs(det)>wp.float64(1.e-24):divisor=det
 ss=wp.dot(-a,cross)/divisor;tt=wp.dot(u,wp.cross(-a,w))/divisor;zz=wp.dot(u,wp.cross(v,-a))/divisor
 if count==4 and wp.abs(det)>wp.float64(1.e-24) and ss>=wp.float64(0.) and tt>=wp.float64(0.) and zz>=wp.float64(0.) and ss+tt+zz<=wp.float64(1.):best=wp.vec3d(wp.float64(0.))
 reduced=mat43d(wp.float64(0.));r0=row3(p,ii);r1=row3(p,jj);r2=row3(p,kk)
 for d in range(3):
  reduced[0,d]=r0[d];reduced[1,d]=r1[d];reduced[2,d]=r2[d]
 return best,reduced,size
@wp.func
def sign64(x:wp.float64):
 value=wp.float64(0.)
 if x>wp.float64(0.):value=wp.float64(1.)
 elif x<wp.float64(0.):value=wp.float64(-1.)
 return value
@wp.func
def support(direction:wp.vec3d,origin:wp.vec3d,x:wp.vec3d,y:wp.vec3d,z:wp.vec3d,half:wp.vec3d,a:wp.vec3d,b:wp.vec3d,c:wp.vec3d,up:wp.vec3d,radius:wp.float64,height:wp.float64):
 robot=origin+x*(half[0]*sign64(wp.dot(x,direction)))+y*(half[1]*sign64(wp.dot(y,direction)))+z*(half[2]*sign64(wp.dot(z,direction)))
 obstacle=a;score=wp.dot(a,direction)
 if wp.dot(b,direction)<score:obstacle=b;score=wp.dot(b,direction)
 if wp.dot(c,direction)<score:obstacle=c
 dv=wp.dot(direction,up);dh=direction-dv*up;envelope=radius*dh/wp.max(wp.length(dh),wp.float64(1.e-30))+height*sign64(dv)*up
 return robot-obstacle+envelope
@wp.kernel
def certificates(origins:wp.array2d(dtype=wp.float64),axes:wp.array3d(dtype=wp.float64),halves:wp.array2d(dtype=wp.float64),triangles:wp.array3d(dtype=wp.float64),ups:wp.array2d(dtype=wp.float64),padding:wp.array(dtype=wp.float64),max_iterations:int,safe:wp.array(dtype=wp.int32),resolved:wp.array(dtype=wp.int32)):
 i=wp.tid();origin=wp.vec3d(origins[i,0],origins[i,1],origins[i,2]);half=wp.vec3d(halves[i,0],halves[i,1],halves[i,2]);up=wp.vec3d(ups[i,0],ups[i,1],ups[i,2])
 x=wp.vec3d(axes[i,0,0],axes[i,1,0],axes[i,2,0]);y=wp.vec3d(axes[i,0,1],axes[i,1,1],axes[i,2,1]);z=wp.vec3d(axes[i,0,2],axes[i,1,2],axes[i,2,2])
 a=wp.vec3d(triangles[i,0,0],triangles[i,0,1],triangles[i,0,2]);b=wp.vec3d(triangles[i,1,0],triangles[i,1,1],triangles[i,1,2]);c=wp.vec3d(triangles[i,2,0],triangles[i,2,1],triangles[i,2,2])
 direction=origin-(a+b+c)/wp.float64(3.)
 if wp.length(direction)<=wp.float64(1.e-12):direction=wp.vec3d(wp.float64(1.),wp.float64(0.),wp.float64(0.))
 point=support(direction,origin,x,y,z,half,a,b,c,up,padding[0],padding[2]);simplex=mat43d(wp.float64(0.))
 for d in range(3):simplex[0,d]=point[d]
 nearest=point;count=int(1);safe[i]=0;resolved[i]=0
 for iteration in range(max_iterations):
  upper=wp.length(nearest);w=support(-nearest,origin,x,y,z,half,a,b,c,up,padding[0],padding[2]);lower=wp.dot(nearest,w)/wp.max(upper,wp.float64(1.e-30))
  proved=lower>=wp.float64(1.e-9)
  if proved or wp.abs(upper-lower)<wp.float64(1.e-10):
   if proved:safe[i]=1
   resolved[i]=1
   break
  for d in range(3):simplex[count,d]=w[d]
  nearest,reduced,size=closest(simplex,count+1)
  for j in range(3):
   for d in range(3):simplex[j,d]=reduced[j,d]
  count=size

def triangle_certificates(origin,axes,half,triangles,up,padding,max_iterations=64):
 wp.init()
 n=len(origin);device=origin.device
 safe=torch.empty(n,device=device,dtype=torch.int32);resolved=torch.empty_like(safe)
 stream=wp.stream_from_torch(torch.cuda.current_stream(device))
 args=[wp.from_torch(t.contiguous(),dtype=wp.float64)for t in (origin,axes,half,triangles,up,padding)]
 wp.launch(certificates,dim=n,inputs=[*args,max_iterations,wp.from_torch(safe,dtype=wp.int32),wp.from_torch(resolved,dtype=wp.int32)],device=str(device),stream=stream)
 return safe.bool(),resolved.bool()

_PREPARED=set()
def prepare(device):
 wp.init();key=str(device)
 if key not in _PREPARED:
  wp.load_module(module=__name__,device=key)
  _PREPARED.add(key)
