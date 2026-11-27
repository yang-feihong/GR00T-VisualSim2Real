"""Float64 support certificates for OBBs with horizontal/vertical distance margins.

The bounded GJK and closest-simplex rules match convex_margin_certificate.
Fuse their small tensor operations into one GPU thread per candidate pair;
no budget exhaustion or uncertain upper estimate can declare clearance.
"""
import torch
import warp as wp

# Match the existing separate float64 multiply/add operations at tangency.
wp.set_module_options({"fuse_fp": False})
Mat43d=wp.mat(shape=(4,3),dtype=wp.float64)

@wp.func
def choose(best:wp.vec3d,squared:wp.float64,keep:wp.vec3i,size:int,value:wp.vec3d,eligible:bool,ids:wp.vec3i,count:int):
    norm=wp.dot(value,value)
    if eligible and norm<squared:return value,norm,ids,count
    return best,squared,keep,size

@wp.func
def closest(p:Mat43d,count:int):
    best=p[0];squared=wp.dot(best,best);keep=wp.vec3i(0,0,0);size=int(1)
    for i in range(1,4):
        best,squared,keep,size=choose(best,squared,keep,size,p[i],count>i,wp.vec3i(i,i,i),1)
    for i in range(4):
        for j in range(4):
            if i<j:
                a=p[i];edge=p[j]-a
                t=-wp.dot(a,edge)/wp.max(wp.dot(edge,edge),wp.float64(1.e-30))
                best,squared,keep,size=choose(best,squared,keep,size,a+t*edge,count>j and t>wp.float64(0.) and t<wp.float64(1.),wp.vec3i(i,j,i),2)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                if i<j and j<k:
                    a=p[i];u=p[j]-a;v=p[k]-a
                    uu=wp.dot(u,u);vv=wp.dot(v,v);uv=wp.dot(u,v);au=wp.dot(a,u);av=wp.dot(a,v)
                    det=uu*vv-uv*uv;den=wp.max(det,wp.float64(1.e-30))
                    s=(uv*av-vv*au)/den;t=(uv*au-uu*av)/den
                    eligible=count>k and det>wp.float64(1.e-24) and s>wp.float64(0.) and t>wp.float64(0.) and s+t<wp.float64(1.)
                    best,squared,keep,size=choose(best,squared,keep,size,a+s*u+t*v,eligible,wp.vec3i(i,j,k),3)
    a=p[0];u=p[1]-a;v=p[2]-a;w=p[3]-a;cross=wp.cross(v,w);det=wp.dot(u,cross);den=wp.float64(1.)
    if wp.abs(det)>wp.float64(1.e-24):den=det
    s=wp.dot(-a,cross)/den;t=wp.dot(u,wp.cross(-a,w))/den;z=wp.dot(u,wp.cross(v,-a))/den
    inside=count==4 and wp.abs(det)>wp.float64(1.e-24) and s>=wp.float64(0.) and t>=wp.float64(0.) and z>=wp.float64(0.) and s+t+z<=wp.float64(1.)
    upper_valid=bool(True)
    if inside:
        # Edge/face values are explicit convex combinations. A tetrahedron
        # classification can be ill-conditioned near coplanarity; only use
        # its forced zero as an interior proof when all face distances have
        # a numerical buffer. Other cases retain the reference arithmetic.
        if wp.length(best)>wp.float64(1.e-12):
            b=p[1];c=p[2];d=p[3]
            n0=wp.cross(b-a,c-a);n1=wp.cross(b-a,d-a);n2=wp.cross(c-a,d-a);n3=wp.cross(c-b,d-b)
            f0=wp.abs(wp.dot(a,n0))/wp.max(wp.length(n0),wp.float64(1.e-30))
            f1=wp.abs(wp.dot(a,n1))/wp.max(wp.length(n1),wp.float64(1.e-30))
            f2=wp.abs(wp.dot(a,n2))/wp.max(wp.length(n2),wp.float64(1.e-30))
            f3=wp.abs(wp.dot(b,n3))/wp.max(wp.length(n3),wp.float64(1.e-30))
            upper_valid=wp.min(wp.min(f0,f1),wp.min(f2,f3))>wp.float64(1.e-7)
        best=wp.vec3d(wp.float64(0.))
    return best,p[keep[0]],p[keep[1]],p[keep[2]],size,upper_valid

@wp.func
def support(delta:wp.vec3d,aa:wp.mat33d,ab:wp.mat33d,ha:wp.vec3d,hb:wp.vec3d,radius:wp.float64,height:wp.float64,direction:wp.vec3d):
    qa=wp.transpose(aa)*direction;qb=wp.transpose(ab)*direction
    a=aa*wp.vec3d(ha[0]*wp.sign(qa[0]),ha[1]*wp.sign(qa[1]),ha[2]*wp.sign(qa[2]))
    b=ab*wp.vec3d(hb[0]*wp.sign(qb[0]),hb[1]*wp.sign(qb[1]),hb[2]*wp.sign(qb[2]))
    norm=wp.max(wp.sqrt(direction[0]*direction[0]+direction[1]*direction[1]),wp.float64(1.e-30))
    envelope=wp.vec3d(radius*direction[0]/norm,radius*direction[1]/norm,height*wp.sign(direction[2]))
    return delta+a+b+envelope

@wp.kernel(enable_backward=False)
def certify(delta:wp.array(dtype=wp.vec3d),aa:wp.array(dtype=wp.mat33d),ab:wp.array(dtype=wp.mat33d),ha:wp.array(dtype=wp.vec3d),hb:wp.array(dtype=wp.vec3d),padding:wp.array(dtype=wp.float64),iterations:int,safe:wp.array(dtype=wp.bool),resolved:wp.array(dtype=wp.bool),needs_reference:wp.array(dtype=wp.bool)):
    i=wp.tid();radius=padding[0];height=padding[2];d=delta[i];direction=wp.vec3d(wp.float64(1.),wp.float64(0.),wp.float64(0.))
    if wp.length(d)>wp.float64(1.e-12):direction=d
    p=Mat43d(wp.float64(0.));v=support(d,aa[i],ab[i],ha[i],hb[i],radius,height,direction);p[0]=v;count=int(1);upper_valid=bool(True)
    for step in range(iterations):
        upper=wp.length(v);w=support(d,aa[i],ab[i],ha[i],hb[i],radius,height,-v);lower=wp.dot(v,w)/wp.max(upper,wp.float64(1.e-30))
        proved=lower>=wp.float64(1.e-9);finished=proved or upper<wp.float64(0.) or wp.abs(upper-lower)<wp.float64(1.e-10)
        if finished:
            safe[i]=proved;resolved[i]=True
            trusted=proved and lower>wp.float64(1.e-7)
            if not proved:trusted=upper_valid and upper<wp.float64(1.e-12)
            needs_reference[i]=not trusted
            return
        p[count]=w
        v,x,y,z,count,upper_valid=closest(p,count+1);p[0]=x;p[1]=y;p[2]=z
    safe[i]=False;resolved[i]=False;needs_reference[i]=True

def box_distance_certificate(delta,aa,ab,ha,hb,margin,*,max_iterations=64):
    """Return clearance proof and backend-local convergence bits on CUDA.

    ``safe`` requires a separating-plane proof; exhausted queries stay unsafe.
    ``resolved`` records termination in the selected backend. Valid support
    tie choices can make it differ from the Torch reference's convergence bit.
    """
    wp.init()
    args=[v.contiguous() for v in(delta,aa,ab,ha,hb)]
    padding=torch.as_tensor(margin,device=delta.device,dtype=delta.dtype).contiguous()
    safe=torch.zeros(len(delta),device=delta.device,dtype=torch.bool)
    resolved=torch.zeros_like(safe)
    needs_reference=torch.ones_like(safe)
    # Follow the caller's stream; do not depend on a global Warp default or
    # introduce synchronization into each scene-query chunk.
    stream=wp.stream_from_torch(torch.cuda.current_stream(delta.device))
    wp.launch(certify,dim=len(delta),inputs=[
        wp.from_torch(args[0],dtype=wp.vec3d),
        wp.from_torch(args[1],dtype=wp.mat33d),
        wp.from_torch(args[2],dtype=wp.mat33d),
        wp.from_torch(args[3],dtype=wp.vec3d),
        wp.from_torch(args[4],dtype=wp.vec3d),wp.from_torch(padding),
        max_iterations,wp.from_torch(safe),wp.from_torch(resolved),wp.from_torch(needs_reference)],
        device=str(delta.device),stream=stream)
    # Tangencies and unresolved cases retain the original Torch arithmetic.
    # The1e-7 guard selects a backend only; the original1e-9 proof tolerance
    # and64-iteration rejection rule are never widened.
    uncertain=torch.arange(len(delta),device=delta.device) if max_iterations!=64 else torch.where(needs_reference)[0]
    if len(uncertain):
        from gr00t.rl.robot_control.convex_margin import convex_margin_certificate
        dd,ra,rb,ah,bh=(value[uncertain] for value in args)
        def original_support(ids,direction):
            def box(rotation,half):
                local=(rotation[ids].transpose(-1,-2)@direction[...,None]).squeeze(-1)
                return(rotation[ids]@(half[ids]*local.sign())[...,None]).squeeze(-1)
            envelope=torch.cat((padding[0]*direction[:,:2]/direction[:,:2].norm(dim=-1,keepdim=True).clamp_min(1e-30),padding[2]*direction[:,2:].sign()),-1)
            return dd[ids]+box(ra,ah)+box(rb,bh)+envelope
        old_safe,old_resolved=convex_margin_certificate(original_support,dd,0.,max_iterations=max_iterations)
        safe[uncertain],resolved[uncertain]=old_safe,old_resolved
    return safe,resolved
