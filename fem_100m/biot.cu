#include <cuda_runtime.h>
#include <cmath>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
// Darcy stiffness. Interpolate log10(k) to all eight Gauss points, integrate
// the four transverse gradients with the two linear functions along y.
__global__ void darcy(int ne,int ny,int ns,double scale,double h,
    const double2 *basis,const double *logp,const int *lo,const double *wt,
    const int *slots,double *out) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=ne*(ny-1)) return;
    int e=t/(ny-1), j=t%(ny-1);
    double ll[4],lr[4],rr[4],dy[4];
    constexpr double a=.5+.5/1.7320508075688772935, b=1-a;
    #pragma unroll
    for(int g=0;g<4;g++){
        const auto k=logp+(e*4+g)*ns;
        int s=lo[2*j],r=lo[2*j+1];
        double c=pow(10.,k[s]+wt[2*j]*(k[s+1]-k[s]))*(scale*h*.5);
        double d=pow(10.,k[r]+wt[2*j+1]*(k[r+1]-k[r]))*(scale*h*.5);
        ll[g]=a*a*c+b*b*d; lr[g]=a*b*(c+d); rr[g]=b*b*c+a*a*d;
        dy[g]=(c+d)/(h*h);
    }
    for(int p=0;p<16;p++){
        double l=0,m=0,r=0;
        #pragma unroll
        for(int g=0;g<4;g++){
            double2 v=basis[(4*e+g)*16+p];
            l+=ll[g]*v.x+dy[g]*v.y;
            m+=lr[g]*v.x-dy[g]*v.y;
            r+=rr[g]*v.x+dy[g]*v.y;
        }
        int slot=slots[e*16+p];
        double *row=out+3*slot*ny+j;
        atomicAdd(row+ny,l);
        atomicAdd(row+ny+1,r);
        atomicAdd(row+2*ny,m);
        atomicAdd(row+1,m);
    }
}
API int setup(int ne,int ny,int ns,double scale,double h,const double2 *basis,
    const double *logp,const int *lo,const double *wt,const int *slots,double *out) {
    darcy<<<(ne*(ny-1)+127)/128,128>>>(ne,ny,ns,scale,h,basis,logp,lo,wt,slots,out);
    return cudaGetLastError();
}

template<class T> struct alignas(sizeof(T)*2) C {
    T r,i;
    __device__ C(T a=0,T b=0):r(a),i(b){}
    __device__ C operator+(C o)const{return {r+o.r,i+o.i};}
    __device__ C operator-(C o)const{return {r-o.r,i-o.i};}
    __device__ C operator*(T a)const{return {r*a,i*a};}
    __device__ C im()const{return {-i,r};}
    __device__ void operator+=(C o){r+=o.r;i+=o.i;}
};
template<class T> __device__ inline void line(const C<T>*f, int pos, int j, int ny,
     T n, T h, C<T>& mass, C<T>& stiff, C<T>& grad){
    auto m=f[pos],l=j?f[pos-1]:C<T>(),r=(j<ny-1)?f[pos+1]:C<T>();
    mass=(m*(2*n)+(l+r))*(h/T(6));
    stiff=(m*n-(l+r))*(1/h);
    grad=(r-l)*T(.5);
}
// Each row of the x,z adjacency graph couples three consecutive y planes.
// The analytically integrated y factors include half support on the end planes.
// Normal displacement on those planes is identically zero.
template<class T,bool smooth>
__global__ void op(int n2,int ny,T h,T lam,T storage,const int *ptr,const int *col,
    const double *coeff,const double *diff,const int *flag,const int *diag,
    const C<T>* __restrict__ x,const C<T>* __restrict__ rhs,C<T>* __restrict__ result,T omega) {
    int t=blockIdx.x*blockDim.x+threadIdx.x, N=n2*ny;
    if(t>=N)return;
    int i=t/ny,j=t%ny;
    T n=(j>0 && j<ny-1)?T(2):T(1);
    C<T> u,v,w,q;
    for(int b=ptr[i]; b<ptr[i+1]; b++){
        int a=col[b]*ny+j;
        auto f=coeff+9*b;
        T m=f[0],xx=f[1],xz=f[2],zx=f[3],zz=f[4],xi=f[5],zi=f[6],xj=f[7],zj=f[8];
        C<T> mu,su,du,mv,sv,dv,mw,sw,dw;
        line(x,a,j,ny,n,h,mu,su,du);
        line(x+N,a,j,ny,n,h,mv,sv,dv);
        line(x+2*N,a,j,ny,n,h,mw,sw,dw);
        const C<T>*P=x+3*N+a;
        C<T> mid=P[0],l=j?P[-1]:C<T>(),r=(j<ny-1)?P[1]:C<T>();
        auto mq=(mid*(2*n)+(l+r))*(h/T(6));
        auto dq=(r-l)*T(.5);
        u+=mu*((lam+2)*xx+zz)+su*m+mw*(lam*xz+zx)+dv*(lam*xi-xj)-mq*xi;
        v+=mv*(xx+zz)+sv*((lam+2)*m)+du*(xi-lam*xj)+dw*(zi-lam*zj)+dq*m;
        w+=mw*((lam+2)*zz+xx)+sw*m+mu*(lam*zx+xz)+dv*(lam*zi-zj)-mq*zi;
        auto d=diff+3*b*ny+j;
        q+=l*T(d[0])+mid*T(d[ny])+r*T(d[2*ny])+(mu*xj+mw*zj+dv*m+mq*(storage*m)).im();
    }
    if(rhs){
        u=rhs[t]-u;v=rhs[N+t]-v;w=rhs[2*N+t]-w;q=rhs[3*N+t]-q;
    }
    if(smooth){
        int d=diag[i];
        auto f=coeff+9*d;
        T m=f[0],xx=f[1],zz=f[4], my=n*h/T(3), sy=n/h;
        u=x[t]+u*(omega/(((lam+2)*xx+zz)*my+m*sy));
        v=x[t+N]+v*(omega/((xx+zz)*my+(lam+2)*m*sy));
        w=x[t+2*N]+w*(omega/(((lam+2)*zz+xx)*my+m*sy));
        T dr=diff[(3*d+1)*ny+j],di=storage*m*my;
        q=x[t+3*N]+(q*dr-q.im()*di)*(omega/(dr*dr+di*di));
    }
    int mask=flag[i];
    result[t]=(mask&1)?u:C<T>();
    result[t+N]=(mask&2)&&j&&j<ny-1?v:C<T>();
    result[t+2*N]=(mask&4)?w:C<T>();
    result[t+3*N]=(mask&8)?q:C<T>();
}
API int apply(int prec,int n2,int ny,double h,double lam,double storage,
    const int* ptr,const int* col,const double* coeff,const double* diff,const int* flag,
    const int* diag,const void* x,const void* rhs,void* out,double omega) {
    int nb=(n2*ny+127)/128;
    #define RUN(T,S) op<T,S><<<nb,128>>>(n2,ny,h,lam,storage,ptr,col,coeff,diff,flag,diag,(const C<T>*)x,(const C<T>*)rhs,(C<T>*)out,omega)
    if(prec){if(omega!=0){RUN(double,true);}else{RUN(double,false);}}
    else {if(omega!=0){RUN(float,true);}else{RUN(float,false);}}
    return cudaGetLastError();
}

template<class T,bool down>
__global__ void move_grid(int ni,int yi,int no,int yo,const int* ptr,const int* ids,
     const float* weights,const int* mask,const C<T>* in,C<T>* out,bool add){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=4*no*yo)return;
    int j=t%yo,i=t/yo%no,d=t/(no*yo);
    if(!(mask[i]&(1<<d)) || (d==1 && (!j||j==yo-1))){out[t]=C<T>();return;}
    C<T> v=add?out[t]:C<T>();
    for(int k=ptr[i];k<ptr[i+1];k++){
        auto f=in+(ni*d+ids[k])*yi;
        C<T> s;
        if(down){
            s=f[2*j];
            if(j>0) s+=f[2*j-1]*T(.5);
            if(j<yo-1)s+=f[2*j+1]*T(.5);
        }else{
            s=f[j/2];
            if(j&1)s=(s+f[j/2+1])*T(.5);
        }
        v+=s*T(weights[k]);
    }
    out[t]=v;
}
API int transfer(int prec,int ni,int yi,int no,int yo,const int* ptr,const int* ids,
     const float* weights,const int* mask,const void* x,void* out,int add){
    int nb=(4*no*yo+127)/128;
    #define TRANS(T,D) move_grid<T,D><<<nb,128>>>(ni,yi,no,yo,ptr,ids,weights,mask,(const C<T>*)x,(C<T>*)out,add)
    if(prec){ if(ni>no){TRANS(double,true);}else{TRANS(double,false);} }
    else { if(ni>no){TRANS(float,true);}else{TRANS(float,false);} }
    return cudaGetLastError();
}
