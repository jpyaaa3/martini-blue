// Exact minimum of 8-bit Y error over all shared RGB alpha in [0,1].
// A donor channel is represented in half-units (median camera offset).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
using byte=unsigned char;
static void check(cudaError_t e){if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));abort();}}
struct Context{int n; byte *left,*target,*valid,*out; short *right2;};
extern "C" void* make_context(int n){
 auto p=new Context{};p->n=n;
 check(cudaMalloc(&p->left,n*3));check(cudaMalloc(&p->right2,n*3*sizeof(short)));
 check(cudaMalloc(&p->target,n));check(cudaMalloc(&p->valid,n));check(cudaMalloc(&p->out,n*3));return p;
}
__device__ int lum(const int* x){return (4899*x[0]+9617*x[1]+1868*x[2]+8192)>>14;}
__device__ void test(int num,int den,int side,const int* a,const int* d,int target,int& best,int* result){
 int val[3];
 for(int c=0;c<3;c++){
    int n=2*a[c]*den+d[c]*num,base=n/(2*den),r=n%(2*den);
    val[c]=base+(r>den || (r==den && (side*d[c]>0 || (side*d[c]==0 && (base&1)))));
 }
 int err=abs(lum(val)-target);
 if(err<best){best=err;for(int c=0;c<3;c++)result[c]=val[c];}
}
__global__ void optimize(Context p){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.n)return;
 int a[3],d[3],result[3];
 for(int c=0;c<3;c++){a[c]=p.left[3*i+c];result[c]=a[c];d[c]=p.right2[3*i+c]-2*a[c];}
 int t=p.target[i],best=abs(lum(a)-t);
 if(p.valid[i] && best){
   // Ties retain the first minimizer encountered: left, donor, then events.
   test(1,1,0,a,d,t,best,result);
   bool monotone=(d[0]>=0 && d[1]>=0 && d[2]>=0)||(d[0]<=0 && d[1]<=0 && d[2]<=0);
   int end[3];for(int c=0;c<3;c++){int z=p.right2[3*i+c];end[c]=z/2+((z%4)==3);}
   if(!monotone || (t>min(lum(a),lum(end)) && t<max(lum(a),lum(end)))){
    for(int c=0;c<3 && best;c++){
     int den=abs(d[c]);
     for(int num=1;num<=den && best;num+=2){
       test(num,den,-1,a,d,t,best,result);
       test(num,den,0,a,d,t,best,result);
       if(num<den)test(num,den,1,a,d,t,best,result);
     }
    }
   }
 }
 for(int c=0;c<3;c++)p.out[3*i+c]=result[c];
}
extern "C" void apply_oracle(void* ctx,const byte* a,const short* r,const byte* t,const byte* valid,byte* out){
 auto p=*static_cast<Context*>(ctx);
 check(cudaMemcpy(p.left,a,3*p.n,cudaMemcpyHostToDevice));check(cudaMemcpy(p.right2,r,6*p.n,cudaMemcpyHostToDevice));
 check(cudaMemcpy(p.target,t,p.n,cudaMemcpyHostToDevice));check(cudaMemcpy(p.valid,valid,p.n,cudaMemcpyHostToDevice));
 optimize<<<(p.n+255)/256,256>>>(p);check(cudaGetLastError());check(cudaMemcpy(out,p.out,3*p.n,cudaMemcpyDeviceToHost));
}
