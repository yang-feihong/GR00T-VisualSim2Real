// GPU implementation of visual_wholebody 37f05e7 preset planning.
// One block per request; all path samples run in parallel within that block.
// Includes are expanded by the loader before NVRTC compilation.
#pragma diag_suppress 2464
#include "blas.cuh"
#include "lbfgsb.cuh"

constexpr int SP=GEOMETRY_SPHERES, BX=GEOMETRY_BOXES, CP=11, DIM=66, FREE=30, MAX_GRID=182;
#define INF (__longlong_as_double(0x7ff0000000000000ULL))

struct Geometry {
    const double *origin,*axis,*lc,*lcos,*lsin,*radii,*body,*lower,*upper,*seeds,*rate1,*rate2,*grid;
    const int* depth;
};
struct Assessment {
    double duration,velocity,acceleration,minimum,recovery,release,penetration;
    int valid,recontact;
};
struct Work {
    double control[66],linear[66],trial[9][30],best[66],local[SP*3],initial[SP];
    double initial_min,direction[6],hint,initial_margin[SP];
    double phase[362],distance[362],grid[MAX_GRID],sample_cost[MAX_GRID],qgradient[MAX_GRID][6];
    double cost,gradient[30],incumbent[30],incumbent_cost;
    Assessment assessment,best_assessment,trial_assessment[9];
    int phase_count,grid_count,trial_count,escape,order[9],evals,iterations,best_dense,finished,mode;
    double x[30],g[30],lb[30],ub[30],f,wa[1930],dsave[29];
    int nbd[30],iwa[90],task[2],lsave[4],isave[44],ln_task[2];
    unsigned long long started;
};
static_assert(sizeof(Work)<=8192*sizeof(double), "Preset workspace capacity");

__device__ void basis(double t,double* b) {
    double knots[17]={0,0,0,0,0,0,1./6,2./6,3./6,4./6,5./6,1,1,1,1,1,1};
    double v[16];
    for(int i=0;i<16;++i) v[i]=(t>=knots[i] && t<knots[i+1])?1.:0.;
    for(int d=1;d<=5;++d) for(int i=0;i<16-d;++i) {
        double a=knots[i+d]-knots[i],c=knots[i+d+1]-knots[i+1];
        v[i]=(a>0.?(t-knots[i])/a*v[i]:0.)+(c>0.?(knots[i+d+1]-t)/c*v[i+1]:0.);
    }
    for(int i=0;i<11;++i) b[i]=t>=1.?(i==10?1.:0.):v[i];
}
__device__ void sample(const double* c,double t,double* q) {
    double b[11];basis(fmin(1.,fmax(0.,t)),b);
    for(int j=0;j<6;++j) {q[j]=0.;for(int i=0;i<11;++i) q[j]+=b[i]*c[6*i+j];}
}
__device__ void rates(const Geometry& g,const double* c,Assessment& a) {
    double knots[17]={0,0,0,0,0,0,1./6,2./6,3./6,4./6,5./6,1,1,1,1,1,1};
    double d[66];for(int i=0;i<66;++i)d[i]=c[i];
    double hull[3]={0,0,0};
    for(int k=0;k<3;++k) for(int i=0;i<10-k;++i) for(int j=0;j<6;++j) {
        d[6*i+j]=(5.-k)*(d[6*(i+1)+j]-d[6*i+j])/(knots[i+6]-knots[i+k+1]);
        hull[k]=fmax(hull[k],fabs(d[6*i+j]));
    }
    double vmax=0.,amax=0.;
    for(int t=0;t<121;++t)for(int j=0;j<6;++j) {
        double v=0.,acc=0.;for(int i=0;i<11;++i){v+=g.rate1[t*11+i]*c[6*i+j];acc+=g.rate2[t*11+i]*c[6*i+j];}
        vmax=fmax(vmax,fabs(v));amax=fmax(amax,fabs(acc));
    }
    a.acceleration=fmin(hull[1],amax+hull[2]/240.);
    a.velocity=fmin(hull[0],vmax+a.acceleration/240.);
    a.duration=fmax(.1,fmax(a.velocity/1.6,sqrt(a.acceleration/4.)));
}
struct Frame {double r[9],t[3];};
__device__ Frame compose(const Frame& a,const Frame& b) {
    Frame o={};for(int i=0;i<3;++i) {o.t[i]=a.t[i];for(int k=0;k<3;++k)o.t[i]+=a.r[3*i+k]*b.t[k];
        for(int j=0;j<3;++j)for(int k=0;k<3;++k)o.r[3*i+j]+=a.r[3*i+k]*b.r[3*k+j];}
    return o;
}
__device__ double box_distance(const Geometry& g,const double* point,double radius,double cutoff,double* gradient) {
    double best=cutoff;for(int k=0;k<3;++k)gradient[k]=0.;
    for(int b=0;b<BX;++b) {
        const double* box=g.body+18*b;double v[3],lower=0.,inside=-INF;bool reject=false;
        for(int k=0;k<3;++k){v[k]=point[k]-box[k];double d=fabs(v[k])-box[15+k];
            if(d-radius>best+1e-12){reject=true;break;} inside=fmax(inside,d);lower+=fmax(d,0.)*fmax(d,0.);}
        if(reject || sqrt(lower)+fmin(inside,0.)-radius>best)continue;
        double local[3],d[3],out[3],norm=0.;int axis=0;
        for(int k=0;k<3;++k){local[k]=v[0]*box[3+k]+v[1]*box[6+k]+v[2]*box[9+k];
            d[k]=fabs(local[k])-box[12+k];if(d[k]>d[axis])axis=k;out[k]=fmax(d[k],0.);norm+=out[k]*out[k];}
        norm=sqrt(norm);double value=norm+fmin(d[axis],0.)-radius;if(value>=best)continue;best=value;
        double direction[3];for(int k=0;k<3;++k)direction[k]=(norm>1e-12?out[k]/norm:(k==axis?1.:0.))*(local[k]>=0?1.:-1.);
        for(int k=0;k<3;++k)gradient[k]=box[3+3*k]*direction[0]+box[4+3*k]*direction[1]+box[5+3*k]*direction[2];
    }return best;
}
// The same URDF FK and analytic joint Jacobian as the original native kernel.
__device__ double geometry_query(const Geometry& g,Work* w,const double* q,double cutoff,
                                 double ramp,int objective,double* grad,double* per_sphere) {
    Frame chain[6],current={{1,0,0,0,1,0,0,0,1},{0,0,0}};
    double axes[6][3],origins[6][3];
    for(int j=0;j<6;++j){Frame origin={},motion={};for(int k=0;k<9;++k)origin.r[k]=g.origin[12*j+k];
        for(int k=0;k<3;++k)origin.t[k]=g.origin[12*j+9+k];current=compose(current,origin);
        const double* ax=g.axis+3*j;for(int k=0;k<3;++k){axes[j][k]=0.;origins[j][k]=current.t[k];
            for(int m=0;m<3;++m)axes[j][k]+=current.r[3*k+m]*ax[m];}
        double c=cos(q[j]),s=sin(q[j]),v=1.-c,skew[9]={0,-ax[2],ax[1],ax[2],0,-ax[0],-ax[1],ax[0],0};
        for(int k=0;k<3;++k)for(int m=0;m<3;++m)motion.r[3*k+m]=(k==m?c:0.)+v*ax[k]*ax[m]+s*skew[3*k+m];
        current=compose(current,motion);chain[j]=current;
    }
    if(grad)for(int j=0;j<6;++j)grad[j]=0.;double best=INF,cost=0.;
    for(int p=0;p<SP;++p){const Frame& f=chain[g.depth[p]-1];double point[3],wg[3];
        for(int k=0;k<3;++k){point[k]=f.t[k];for(int m=0;m<3;++m)point[k]+=f.r[3*k+m]*w->local[3*p+m];}
        double margin=objective?w->initial_margin[p]+ramp*(.031-w->initial_margin[p]):cutoff;
        double distance=box_distance(g,point,g.radii[p],margin,wg);if(per_sphere)per_sphere[p]=distance;
        double multiplier=1.;
        if(objective){double deficit=fmin(distance-margin,0.),weight=distance<0.?4.:1.;
            cost+=4000./(w->grid_count*SP)*weight*deficit*deficit;multiplier=8000./(w->grid_count*SP)*weight*deficit;}
        bool nearest=distance<best;
        if(grad && (objective || nearest)) {
            if(!objective)for(int j=0;j<6;++j)grad[j]=0.;
            for(int j=0;j<g.depth[p];++j){double v[3];for(int k=0;k<3;++k)v[k]=point[k]-origins[j][k];
                double cross[3]={axes[j][1]*v[2]-axes[j][2]*v[1],axes[j][2]*v[0]-axes[j][0]*v[2],axes[j][0]*v[1]-axes[j][1]*v[0]};
                for(int k=0;k<3;++k)grad[j]+=multiplier*wg[k]*cross[k];}
        }
        best=fmin(best,distance);
    }return objective?cost:best;
}

__device__ void assess(const Geometry& g,Work* w,int count) {
    if(threadIdx.x==0) {
        rates(g,w->control,w->assessment);double stop=fmin(1.,1./w->assessment.duration);
        int i=0,j=0,n=0;double previous=-1.;
        while(i<count || j<61){double a=i<count?double(i)/(count-1):INF,b=j<61?double(j)*stop/60.:INF;
            double v=fmin(a,b);if(a<=b)++i;if(b<=a)++j;
            if(v!=previous){w->phase[n++]=v;previous=v;}}
        w->phase_count=n;
    }__syncthreads();
    for(int i=threadIdx.x;i<w->phase_count;i+=blockDim.x){double q[6];sample(w->control,w->phase[i],q);
        w->distance[i]=geometry_query(g,w,q,.035,0.,0,nullptr,nullptr);}
    __syncthreads();
    if(threadIdx.x==0) {
        Assessment& a=w->assessment;a.minimum=INF;a.recovery=1.;a.release=INF;a.recontact=0;a.penetration=0.;
        bool suffix=true,all_clear=true,released=false;
        for(int i=w->phase_count-1;i>=0;--i){bool clear=w->distance[i]>=.025-.0001;all_clear&=clear;suffix&=clear;
            if(suffix)a.recovery=w->phase[i];}
        for(int i=0;i<w->phase_count;++i){double d=w->distance[i];a.minimum=fmin(a.minimum,d);a.penetration+=fmin(d,0.)*fmin(d,0.);
            if(!released && d>0.){a.release=w->phase[i]*a.duration;released=true;}
            if(released && d<=0.)a.recontact=1;}
        a.penetration/=w->phase_count;
        a.valid=w->initial_min>=.025-.0001?all_clear:(a.recovery<1. && a.release<=1. && !a.recontact);
    }__syncthreads();
}
__device__ bool better(const Assessment& a,const Assessment& b) {
    if(a.valid!=b.valid)return a.valid>b.valid;
    double ar=a.valid?0.:fmax(0.,a.release-1.),br=b.valid?0.:fmax(0.,b.release-1.);
    if(ar!=br)return ar<br;ar=a.valid?0.:a.recovery;br=b.valid?0.:b.recovery;
    if(ar!=br)return ar<br;return a.penetration<b.penetration;
}
__device__ void objective(const Geometry& g,Work* w) {
    for(int t=threadIdx.x;t<w->grid_count;t+=blockDim.x) {
        double q[6],r=fmin(1.,fmax(0.,w->grid[t]*w->hint/.8));r=r*r*r*(10.-15.*r+6.*r*r);
        sample(w->control,w->grid[t],q);
        w->sample_cost[t]=geometry_query(g,w,q,.031,r,1,w->qgradient[t],nullptr);
        if(t==0){w->sample_cost[t]=0.;for(int j=0;j<6;++j)w->qgradient[t][j]=0.;}
    }__syncthreads();
    if(threadIdx.x==0){w->cost=0.;for(int j=0;j<30;++j)w->gradient[j]=0.;
        for(int t=0;t<w->grid_count;++t){w->cost+=w->sample_cost[t];double b[11];basis(w->grid[t],b);
            for(int i=0;i<5;++i)for(int j=0;j<6;++j)w->gradient[6*i+j]+=b[i+3]*w->qgradient[t][j];}
        double cg[66]={};
        for(int i=0;i<9;++i)for(int j=0;j<6;++j){double v=w->control[6*i+j]-2.*w->control[6*(i+1)+j]+w->control[6*(i+2)+j];
            w->cost+=.03*v*v;cg[6*i+j]+=.06*v;cg[6*(i+1)+j]-=.12*v;cg[6*(i+2)+j]+=.06*v;}
        for(int i=0;i<10;++i)for(int j=0;j<6;++j){double v=w->control[6*(i+1)+j]-w->control[6*i+j];
            w->cost+=.003*v*v;cg[6*i+j]-=.006*v;cg[6*(i+1)+j]+=.006*v;}
        for(int i=0;i<30;++i)w->gradient[i]+=cg[18+i];
        if(w->cost<w->incumbent_cost){w->incumbent_cost=w->cost;for(int i=0;i<30;++i)w->incumbent[i]=w->control[18+i];}
        w->f=w->cost;for(int i=0;i<30;++i)w->g[i]=w->gradient[i];++w->evals;
    }__syncthreads();
}
__device__ double clip(double x,double lo,double hi){return fmin(hi,fmax(lo,x));}
__device__ void load_trial(Work* w,int trial){for(int i=0;i<30;++i)w->control[18+i]=w->trial[trial][i];}

extern "C" __global__ void preset_plan(
    const double* start,const double* goal,const double* gripper,
    const double* origin,const double* axis,const double* lc,const double* lcos,const double* lsin,
    const int* depth,const double* radii,const double* body,const double* lower,const double* upper,
    const double* seeds,const double* rate1,const double* rate2,const double* grid,
    double* workspace,double* controls,double* reports,int* statuses,double clock_khz) {
    int row=blockIdx.x;Work* w=reinterpret_cast<Work*>(workspace+row*8192);
    Geometry g={origin,axis,lc,lcos,lsin,radii,body,lower,upper,seeds,rate1,rate2,grid,depth};
    if(threadIdx.x==0){w->started=clock64();w->finished=0;w->evals=0;w->grid_count=GEOMETRY_GRID;
        for(int i=0;i<GEOMETRY_GRID;++i)w->grid[i]=grid[i];
        bool valid=isfinite(gripper[row]);
        for(int j=0;j<6;++j)valid&=isfinite(start[6*row+j]) && isfinite(goal[6*row+j]) &&
            fmin(start[6*row+j],goal[6*row+j])>=lower[j]-1e-6 && fmax(start[6*row+j],goal[6*row+j])<=upper[j]+1e-6;
        w->mode=valid?0:-1;
        for(int i=0;i<66;++i){int j=i%6,k=i/6;double a=start[6*row+j],b=goal[6*row+j];
            w->linear[i]=a+double(k)/10.*(b-a);w->control[i]=k<3?a:k>=8?b:w->linear[i];w->best[i]=isfinite(a)?a:0.;}
        for(int i=0;i<SP*3;++i)w->local[i]=lc[i]+lcos[i]*cos(gripper[row])+lsin[i]*sin(gripper[row]);
    }__syncthreads();
    if(w->mode<0){for(int i=threadIdx.x;i<66;i+=blockDim.x)controls[row*66+i]=w->best[i];
        if(threadIdx.x==0){statuses[row]=-1;for(int i=0;i<12;++i)reports[row*12+i]=0.;}return;}
    if(threadIdx.x==0){
        w->initial_min=geometry_query(g,w,start+6*row,INF,0.,0,w->direction,w->initial);
        for(int i=0;i<SP;++i)w->initial_margin[i]=fmin(w->initial[i],.031);
        double norm=0.;for(int j=0;j<6;++j)norm+=w->direction[j]*w->direction[j];norm=sqrt(norm);
        w->escape=w->initial_min<.025 && norm>1e-9;
        if(w->escape)for(int j=0;j<6;++j)w->direction[j]/=norm;
        int n=0;for(int i=0;i<30;++i)w->trial[n][i]=w->control[18+i];++n;
        if(w->escape){for(int k=0;k<5;++k)for(int j=0;j<6;++j){int i=6*k+j;
            w->trial[n][i]=.85*clip(w->control[18+i]+(1.5-double(k)*1.5/4.)*w->direction[j],lower[j],upper[j])+.15*w->linear[18+i];}++n;}
        for(int r=0;r<3;++r){for(int i=0;i<30;++i){int j=i%6;
            w->trial[n][i]=.85*clip(w->control[18+i]+seeds[6*r+j],lower[j],upper[j])+.15*w->linear[18+i];}++n;}
        for(int r=0;r<2;++r){double scale=r==0?.7:1.;double arch[30];bool any=false;
            for(int k=0;k<5;++k)for(int j=0;j<6;++j){int i=6*k+j;double folded=(lower[j]+upper[j])/2.;
                if(j==2)folded=.6*lower[j];if(j==3)folded=.8*upper[j];double v=w->control[18+i];
                if(j>=1 && j<=3)v=(1.-scale)*v+scale*folded;
                if(j==0 && k==0)v=start[6*row];if(j==0 && k==1)v=.8*start[6*row]+.2*goal[6*row];
                any|=v!=w->control[18+i];arch[i]=clip(v,lower[j],upper[j]);}
            for(int i=0;i<30;++i)w->trial[n][i]=any?.85*arch[i]+.15*w->linear[18+i]:arch[i];++n;}
        if(w->escape)for(int r=0;r<2;++r){double length=r==0?.15:.4;
            for(int k=0;k<5;++k)for(int j=0;j<6;++j){double a=start[6*row+j],v=w->control[18+6*k+j];
                if(k==0)v=a+length*w->direction[j];if(k==1)v=a+1.5*length*w->direction[j]+.1*(goal[6*row+j]-a);
                w->trial[n][6*k+j]=clip(v,lower[j],upper[j]);}++n;}
        w->trial_count=n;
    }__syncthreads();
    for(int trial=0;trial<w->trial_count;++trial){
        if(threadIdx.x==0)load_trial(w,trial);__syncthreads();assess(g,w,61);
        if(w->assessment.valid){assess(g,w,301);if(threadIdx.x==0){for(int i=0;i<66;++i)w->best[i]=w->control[i];
                w->best_assessment=w->assessment;w->best_dense=1;w->finished=1;}__syncthreads();break;}
        if(threadIdx.x==0){w->trial_assessment[trial]=w->assessment;w->order[trial]=trial;
            if(trial==0 || better(w->assessment,w->best_assessment)){w->best_assessment=w->assessment;w->best_dense=0;
                for(int i=0;i<66;++i)w->best[i]=w->control[i];}}
        __syncthreads();
    }
    if(!w->finished){
        if(threadIdx.x==0)for(int i=1;i<w->trial_count;++i){int v=w->order[i],j=i-1;
            while(j>=0 && better(w->trial_assessment[v],w->trial_assessment[w->order[j]])){w->order[j+1]=w->order[j];--j;}w->order[j+1]=v;}
        __syncthreads();
        for(int rank=0;rank<w->trial_count && w->evals<8;++rank){
            if(threadIdx.x==0){load_trial(w,w->order[rank]);rates(g,w->control,w->assessment);w->hint=w->assessment.duration;
                w->incumbent_cost=INF;w->iterations=0;
                for(int i=0;i<30;++i){w->x[i]=w->control[18+i];w->incumbent[i]=w->x[i];w->lb[i]=lower[i%6];w->ub[i]=upper[i%6];w->nbd[i]=2;}
                for(int i=0;i<1930;++i)w->wa[i]=0.;for(int i=0;i<90;++i)w->iwa[i]=0.;
                for(int i=0;i<44;++i)w->isave[i]=0.;for(int i=0;i<29;++i)w->dsave[i]=0.;
                for(int i=0;i<4;++i)w->lsave[i]=0.;w->task[0]=w->task[1]=w->ln_task[0]=w->ln_task[1]=0;
            }__syncthreads();
            // Reverse communication remains entirely on the GPU. Both the
            // solver and its objective share this block's bounded work budget.
            while(true){
                if(threadIdx.x==0){setulb(30,10,w->x,w->lb,w->ub,w->nbd,&w->f,w->g,1e-8/2.220446049250313e-16,1e-5,
                    w->wa,w->iwa,w->task,w->lsave,w->isave,w->dsave,8,w->ln_task);
                    for(int i=0;i<30;++i)w->control[18+i]=w->x[i];w->mode=w->task[0];}
                __syncthreads();
                if(w->mode==3){
                    if(w->evals>=8){if(threadIdx.x==0)for(int i=0;i<30;++i)w->control[18+i]=w->incumbent[i];__syncthreads();break;}
                    objective(g,w);
                }else if(w->mode==1){
                    if(threadIdx.x==0)++w->iterations;__syncthreads();
                    if(w->iterations%3==0){assess(g,w,151);if(w->assessment.valid)break;}
                    if(w->iterations>=8)break;
                }else break;
            }
            assess(g,w,301);
            if(threadIdx.x==0 && better(w->assessment,w->best_assessment)){w->best_assessment=w->assessment;w->best_dense=1;
                for(int i=0;i<66;++i)w->best[i]=w->control[i];}
            __syncthreads();if(w->assessment.valid || w->evals>=8)break;
            // Independent uniform dense check inserts its five worst phases.
            if(threadIdx.x==0){for(int i=0;i<301;++i)w->phase[i]=double(i)/300.;w->phase_count=301;}
            __syncthreads();for(int i=threadIdx.x;i<301;i+=blockDim.x){double q[6];sample(w->control,w->phase[i],q);
                w->distance[i]=geometry_query(g,w,q,.035,0.,0,nullptr,nullptr);}__syncthreads();
            if(threadIdx.x==0){for(int k=0;k<5;++k){int best=0;for(int i=1;i<301;++i)if(w->distance[i]<w->distance[best])best=i;
                    double t=w->phase[best];w->distance[best]=INF;
                    for(int j=-1;j<=1;++j){double v=clip(t+.003*j,0.,1.);int pos=0;
                        while(pos<w->grid_count && w->grid[pos]<v)++pos;
                        if(pos<w->grid_count && w->grid[pos]==v)continue;
                        for(int i=w->grid_count;i>pos;--i)w->grid[i]=w->grid[i-1];w->grid[pos]=v;++w->grid_count;}}}
            __syncthreads();
        }
    }
    if(threadIdx.x==0)for(int i=0;i<66;++i)w->control[i]=w->best[i];__syncthreads();
    if(!w->best_dense){assess(g,w,301);if(threadIdx.x==0)w->best_assessment=w->assessment;__syncthreads();}
    for(int i=threadIdx.x;i<66;i+=blockDim.x)controls[row*66+i]=w->best[i];
    if(threadIdx.x==0){Assessment a=w->best_assessment;statuses[row]=a.valid?(a.recovery==0.?0:1):2;
        double* r=reports+row*12;r[0]=a.duration;r[1]=double(clock64()-w->started)/clock_khz;r[2]=w->initial_min;r[3]=a.minimum;
        r[4]=a.recovery;r[5]=a.velocity/a.duration;r[6]=a.acceleration/(a.duration*a.duration);r[7]=a.release;r[8]=a.recontact;
        r[9]=w->evals;r[10]=w->trial_count;r[11]=sizeof(Work);}
}

extern "C" __global__ void preset_sample(const double* controls,const double* reports,const int* status,
    double dt,int capacity,int count,double* commands,int* lengths,bool* valid,bool* overflow) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=count*capacity)return;
    int row=index/capacity,tick=index%capacity;int required=int(ceil(reports[row*12]/dt))+1;
    bool over=status[row]>=0 && required>capacity,ok=status[row]>=0 && !over;
    double q[6];sample(controls+row*66,ok?double(tick)*dt/reports[row*12]:0.,q);
    for(int j=0;j<6;++j)commands[index*6+j]=q[j];
    if(tick==0){lengths[row]=ok?required:1;valid[row]=ok;overflow[row]=over;}
}
