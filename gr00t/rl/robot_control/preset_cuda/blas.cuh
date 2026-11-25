// Small column-major BLAS/LAPACK operations for the unmodified L-BFGS-B solver.
// Executed by the control thread of each independent GPU block, never on CPU.
__device__ void dcopy_(int* n,double* x,int* ix,double* y,int* iy) {
    for(int i=0;i<*n;++i) y[i**iy]=x[i**ix];
}
__device__ void daxpy_(int* n,double* a,double* x,int* ix,double* y,int* iy) {
    for(int i=0;i<*n;++i) y[i**iy]+=*a*x[i**ix];
}
__device__ void dscal_(int* n,double* a,double* x,int* ix) {
    for(int i=0;i<*n;++i) x[i**ix]*=*a;
}
__device__ double ddot_(int* n,double* x,int* ix,double* y,int* iy) {
    double s=0.;for(int i=0;i<*n;++i) s+=x[i**ix]*y[i**iy];return s;
}
__device__ double dnrm2_(int* n,double* x,int* ix) {
    double scale=0., ss=1.;
    for(int i=0;i<*n;++i) {double v=fabs(x[i**ix]);if(v!=0.) {
        if(scale<v) {ss=1.+ss*(scale/v)*(scale/v);scale=v;}
        else ss+=(v/scale)*(v/scale);
    }}
    return scale*sqrt(ss);
}
__device__ void dpotrf_(char* uplo,int* n,double* a,int* lda,int* info) {
    *info=0;
    for(int j=0;j<*n;++j) {
        double s=a[j+j**lda];
        for(int k=0;k<j;++k) s-=a[k+j**lda]*a[k+j**lda];
        if(s<=0. || isnan(s)) {*info=j+1;return;}
        a[j+j**lda]=sqrt(s);
        for(int i=j+1;i<*n;++i) {
            double v=a[j+i**lda];
            for(int k=0;k<j;++k) v-=a[k+j**lda]*a[k+i**lda];
            a[j+i**lda]=v/a[j+j**lda];
        }
    }
}
__device__ void dtrtrs_(char* uplo,char* trans,char* diag,int* n,int* nrhs,
                        double* a,int* lda,double* b,int* ldb,int* info) {
    *info=0;
    for(int i=0;i<*n;++i) if(a[i+i**lda]==0.) {*info=i+1;return;}
    for(int r=0;r<*nrhs;++r) {
        if(*trans=='N') {
            for(int i=*n-1;i>=0;--i) {
                double v=b[i+r**ldb];
                for(int j=i+1;j<*n;++j) v-=a[i+j**lda]*b[j+r**ldb];
                b[i+r**ldb]=v/a[i+i**lda];
            }
        } else {
            for(int i=0;i<*n;++i) {
                double v=b[i+r**ldb];
                for(int j=0;j<i;++j) v-=a[j+i**lda]*b[j+r**ldb];
                b[i+r**ldb]=v/a[i+i**lda];
            }
        }
    }
}
