// Eight lanes per H8 cell, in corner/subpoint order z,y,x (x fastest).
// H = [[.75,.25],[.25,.75]]. D H^{-1} = 2 [[-1,1],[-1,1]] / dx.
// Apply H in each dimension once, then local differences. Adjoint for scatter.
#include <cuda_runtime.h>
template<class T> __device__ inline T other(T a,int bit) {
    return __shfl_xor_sync(__activemask(),a,bit,8);
}
template<class T> __device__ inline T interp(T a) {
    #pragma unroll
    for(int k=1;k<=4;k*=2) a=T(.75)*a+T(.25)*other(a,k);
    return a;
}
template<class T> __device__ inline T grad(T a,int k,T step) {
    T d=a-other(a,k);
    return step*((threadIdx.x&k)?d:-d);
}
template<class T> __device__ inline T adj(T a,int k,T step) {
    T d=a+other(a,k);
    return step*((threadIdx.x&k)?d:-d);
}
template<class T> __device__ inline T sq(T a,int axis) {
    #pragma unroll
    for(int k=1;k<=4;k*=2) {
        T b=other(a,k);
        a=(k==axis)?(a+b):(T(.5625)*a+T(.0625)*b);
    }
    return a;
}
template<class T,bool diagonal> __global__ void h8(
    int nx,int ny,int nz,const double *dx,const double *dy,const double *dz,
    const double *vol,const double *kr,T lam,T mp,T me,T az,const T *x,T *y) {
    int m=blockIdx.x*blockDim.x+threadIdx.x;
    int c=m/8, cx=nx-1, cy=ny-1, cells=cx*cy*(nz-1);
    // Block size multiple of 8. Return only complete groups.
    if(c>=cells) return;
    int i=c%cx, j=c/cx%cy, k=c/(cx*cy);
    int n=nx*ny*nz;
    int a=(k+((m>>2)&1))*ny*nx+(j+((m>>1)&1))*nx+i+(m&1);
    T X=dx[i],Y=dy[j],Z=dz[k],v=vol[m],vk=v*T(kr[m]);
    if(diagonal) {
        T ax=sq(v,1)*X*X, ay=sq(v,2)*Y*Y, zz=sq(v,4)*Z*Z;
        // Hydraulic permeability is kr * diag(1,1,az).
        T d=sq(vk,1)*X*X+sq(vk,2)*Y*Y+az*sq(vk,4)*Z*Z;
        T s=ax+ay+zz;
        atomicAdd(y+a,s+(lam+1)*ax);
        atomicAdd(y+n+a,s+(lam+1)*ay);
        atomicAdd(y+2*n+a,s+(lam+1)*zz);
        atomicAdd(y+3*n+a,d);
        atomicAdd(y+4*n+a,sq(v,0)*mp);
        return;
    }
    X*=2; Y*=2; Z*=2;
    T storage[2];
    #pragma unroll
    for(int b=0;b<2;b++) {
        T u=interp(x[2*a+b]),w=interp(x[2*(n+a)+b]);
        T t=interp(x[2*(2*n+a)+b]),q=interp(x[2*(3*n+a)+b]);
        T xx=grad(u,1,X),yy=grad(w,2,Y),zz=grad(t,4,Z);
        T div=xx+yy+zz, p=lam*div-q;
        T xy=v*(grad(u,2,Y)+grad(w,1,X));
        T xz=v*(grad(u,4,Z)+grad(t,1,X));
        T yz=v*(grad(w,4,Z)+grad(t,2,Y));
        T U=adj(v*(2*xx+p),1,X)+adj(xy,2,Y)+adj(xz,4,Z);
        T V=adj(xy,1,X)+adj(v*(2*yy+p),2,Y)+adj(yz,4,Z);
        T W=adj(xz,1,X)+adj(yz,2,Y)+adj(v*(2*zz+p),4,Z);
        storage[b]=v*(mp*q+me*div);
        T Q=adj(vk*grad(q,1,X),1,X)+adj(vk*grad(q,2,Y),2,Y)+adj(az*vk*grad(q,4,Z),4,Z);
        atomicAdd(y+2*a+b,interp(U));
        atomicAdd(y+2*(n+a)+b,interp(V));
        atomicAdd(y+2*(2*n+a)+b,interp(W));
        atomicAdd(y+2*(3*n+a)+b,interp(Q));
    }
    atomicAdd(y+2*(3*n+a),-interp(storage[1]));
    atomicAdd(y+2*(3*n+a)+1,interp(storage[0]));
}
extern "C" int apply_h8(int mode,int nx,int ny,int nz,const double *dx,const double *dy,const double *dz,
                       const double *v,const double *k,double lam,double mp,double me,double az,
                       const void *x,void *y,cudaStream_t stream) {
    int grid=((nx-1)*(ny-1)*(nz-1)*8+127)/128;
    #define RUN(T,D) h8<T,D><<<grid,128,0,stream>>>(nx,ny,nz,dx,dy,dz,v,k,lam,mp,me,az,(const T*)x,(T*)y)
    if(mode==0) RUN(float,false);
    else if(mode==1) RUN(double,false);
    else RUN(float,true);
    return int(cudaGetLastError());
}

