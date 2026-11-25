#include <algorithm>
#include <cmath>
#include <limits>

// Exact sphere-to-OBB signed distances. Boxes are NOT replaced by their AABBs;
// those are used only as conservative broad-phase lower bounds.
extern "C" void sphere_boxes(int samples, int spheres, int boxes,
    const double* points, const double* radii, const double* body,
    double cutoff, double* distances, double* gradients) {
  for (int i=0; i<samples*spheres; ++i) {
    const double* point=points+3*i;
    double radius=radii[i%spheres], best=cutoff, grad[3]={0,0,0};
    for (int b=0; b<boxes; ++b) {
      const double* box=body+18*b;
      double v[3], lower=0, inside=-std::numeric_limits<double>::infinity();
      bool rejected=false;
      for (int k=0;k<3;++k) {
        v[k]=point[k]-box[k];
        double signed_axis=std::abs(v[k])-box[15+k];
        // Each signed AABB axis is already a conservative lower bound.
        // Reject distant boxes before completing three axes or a square root.
        // The tolerance only weakens culling at floating-point boundaries.
        if(signed_axis-radius>best+1e-12) {rejected=true;break;}
        inside=std::max(inside,signed_axis);
        double d=std::max(signed_axis,0.);
        lower+=d*d;
      }
      if(rejected) continue;
      if (std::sqrt(lower)+std::min(inside,0.)-radius>best) continue;
      double local[3], d[3], out[3], norm=0;
      int axis=0;
      for (int k=0;k<3;++k) {
        local[k]=v[0]*box[3+k]+v[1]*box[6+k]+v[2]*box[9+k];
        d[k]=std::abs(local[k])-box[12+k];
        if (d[k]>d[axis]) axis=k;
        out[k]=std::max(d[k],0.);
        norm+=out[k]*out[k];
      }
      norm=std::sqrt(norm);
      double value=norm+std::min(d[axis],0.)-radius;
      if (value>=best) continue;
      best=value;
      double direction[3];
      for (int k=0;k<3;++k)
        direction[k]=(norm>1e-12?out[k]/norm:(k==axis?1.:0.))*(local[k]>=0?1.:-1.);
      for (int k=0;k<3;++k)
        grad[k]=box[3+3*k]*direction[0]+box[4+3*k]*direction[1]+box[5+3*k]*direction[2];
    }
    distances[i]=best;
    for (int k=0;k<3;++k) gradients[3*i+k]=grad[k];
  }
}

struct Transform { double r[9], t[3]; };
static Transform compose(const Transform& a,const Transform& b) {
  Transform out{};
  for(int i=0;i<3;++i) {
    out.t[i]=a.t[i];
    for(int k=0;k<3;++k) out.t[i]+=a.r[3*i+k]*b.t[k];
    for(int j=0;j<3;++j) for(int k=0;k<3;++k) out.r[3*i+j]+=a.r[3*i+k]*b.r[3*k+j];
  }
  return out;
}

// Full URDF FK, signed-clearance residual and analytic joint gradient in one
// native call; no Python loop or finite-difference optimizer evaluations.
extern "C" double joint_cost(int samples,int spheres,int boxes,
    const double* q,const double* joint_origins,const double* joint_axes,
    const double* local,const int* depths,const double* radii,const double* body,
    const double* margins,const double* initial_distances,double* qgradient) {
  double cost=0;
  const double scale=4000./(samples*spheres);
  for(int n=0;n<samples;++n) {
    Transform chain[6], current{{1,0,0,0,1,0,0,0,1},{0,0,0}};
    double axes[6][3], origins[6][3];
    for(int j=0;j<6;++j) {
      Transform origin{}, motion{};
      for(int k=0;k<9;++k) origin.r[k]=joint_origins[12*j+k];
      for(int k=0;k<3;++k) origin.t[k]=joint_origins[12*j+9+k];
      current=compose(current,origin);
      const double* a=joint_axes+3*j;
      for(int k=0;k<3;++k) {
        axes[j][k]=0; origins[j][k]=current.t[k];
        for(int m=0;m<3;++m) axes[j][k]+=current.r[3*k+m]*a[m];
      }
      double c=std::cos(q[6*n+j]),s=std::sin(q[6*n+j]),v=1-c;
      double skew[9]={0,-a[2],a[1],a[2],0,-a[0],-a[1],a[0],0};
      for(int k=0;k<3;++k) for(int m=0;m<3;++m)
        motion.r[3*k+m]=(k==m?c:0)+v*a[k]*a[m]+s*skew[3*k+m];
      current=compose(current,motion);chain[j]=current;
    }
    for(int j=0;j<6;++j) qgradient[6*n+j]=0;
    for(int p=0;p<spheres;++p) {
      const Transform& frame=chain[depths[p]-1];
      double world[3], world_grad[3];
      for(int k=0;k<3;++k) {
        world[k]=frame.t[k];
        for(int m=0;m<3;++m) world[k]+=frame.r[3*k+m]*local[3*p+m];
      }
      double distance;
      double cutoff=margins[n*spheres+p];
      sphere_boxes(1,1,boxes,world,radii+p,body,cutoff,&distance,world_grad);
      if(n==0) continue; // Fixed start cannot be repaired by changing the path.
      double deficit=std::min(distance-margins[n*spheres+p],0.);
      double weight=distance<0?4.:1.;
      cost+=scale*weight*deficit*deficit;
      double multiplier=2*scale*weight*deficit;
      for(int k=0;k<depths[p];++k) {
        double v[3];for(int m=0;m<3;++m)v[m]=world[m]-origins[k][m];
        double cross[3]={axes[k][1]*v[2]-axes[k][2]*v[1],axes[k][2]*v[0]-axes[k][0]*v[2],axes[k][0]*v[1]-axes[k][1]*v[0]};
        for(int m=0;m<3;++m) qgradient[6*n+k]+=multiplier*world_grad[m]*cross[m];
      }
    }
  }
  return cost;
}
