// Fine-grid CSR transfer with real weights and two FP32 lanes per unknown.
// Full-grid row pointers repeat at constrained nodes. One stored copy serves P and P^T.
#include <cuda_runtime.h>
template<bool down> __global__ void move_csr(int n,const int* row,const int* col,
                      const float* val,const float2* src,float2* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float2 v=down?src[i]:make_float2(0.f,0.f);
    for(int j=row[i];j<row[i+1];++j){
        int k=col[j]; float w=val[j];
        if(down){
            atomicAdd(&dst[k].x,w*v.x);
            atomicAdd(&dst[k].y,w*v.y);
        }else{
            float2 u=src[k];
            v.x+=w*u.x;
            v.y+=w*u.y;
        }
    }
    if(!down)dst[i]=v;
}
extern "C" int apply_csr(int down,int n,const int* row,const int* col,
    const float* val,const float2* src,float2* dst,cudaStream_t stream){
    if(down)move_csr<true><<<(n+255)/256,256,0,stream>>>(n,row,col,val,src,dst);
    else move_csr<false><<<(n+255)/256,256,0,stream>>>(n,row,col,val,src,dst);
    return int(cudaGetLastError());
}
