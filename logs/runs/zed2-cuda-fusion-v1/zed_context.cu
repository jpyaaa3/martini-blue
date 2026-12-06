// CUDA port of the frozen sunny_fusion_v1 context weights.
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cstdio>
#include <cstdlib>
#include <cmath>

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr,"CUDA fusion: %s\n",cudaGetErrorString(err));
        abort();
    }
}
template<class T> static void alloc(T*& p,size_t n) {check(cudaMalloc(&p,n*sizeof(T)));}
struct Buffers {
    int w,h;
    unsigned char *a,*b,*valid,*out;
    int *hist;
    float *offset,*agree,*delta,*support,*freq;
    double *rows;
};
extern "C" void* fusion_create(int w,int h) {
    auto p=new Buffers{};
    p->w=w; p->h=h;
    int n=w*h;
    alloc(p->a,3*n); alloc(p->b,3*n); alloc(p->valid,n); alloc(p->out,3*n);
    alloc(p->hist,3*511); alloc(p->offset,3); alloc(p->agree,n); alloc(p->delta,n);
    alloc(p->support,n); alloc(p->freq,51*n); alloc(p->rows,51*n);
    return p;
}
__global__ void histogram(Buffers p) {
    __shared__ int bins[1533];
    for(int j=threadIdx.x;j<1533;j+=blockDim.x) bins[j]=0;
    __syncthreads();
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<p.w*p.h && p.valid[i])
        for(int c=0;c<3;c++) atomicAdd(&bins[c*511+255+p.a[3*i+c]-p.b[3*i+c]],1);
    __syncthreads();
    for(int j=threadIdx.x;j<1533;j+=blockDim.x) if(bins[j]) atomicAdd(p.hist+j,bins[j]);
}
__global__ void median(Buffers p) {
    int c=threadIdx.x,n=0,sum=0,lo=0,hi=0;
    for(int j=0;j<511;j++) n+=p.hist[c*511+j];
    for(int j=0;j<511;j++) {
        int next=sum+p.hist[c*511+j];
        if(sum<=(n-1)/2 && next>(n-1)/2) lo=j-255;
        if(sum<=n/2 && next>n/2) hi=j-255;
        sum=next;
    }
    p.offset[c]=(lo+hi)*0.5f;
}
__device__ float donor(Buffers p,int i,int c) {return fminf(255,fmaxf(0,p.b[3*i+c]+p.offset[c]));}
__global__ void agreement(Buffers p) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p.w*p.h) return;
    float d=0;
    for(int c=0;c<3;c++) d+=fabsf(p.a[3*i+c]-donor(p,i,c));
    p.delta[i]=d/3;
    p.agree[i]=p.valid[i]*fmaxf(0,1-p.delta[i]/15);
}
// One block per row and bin. Prefix sums give replicated-border horizontal box sums.
__global__ void horizontal(Buffers p) {
    constexpr int T=256;
    using Scan=cub::BlockScan<double,T>;
    __shared__ typename Scan::TempStorage scratch;
    extern __shared__ double prefix[];
    __shared__ double carry;
    int t=threadIdx.x,y=blockIdx.x,bin=blockIdx.y,c=bin/17,center=16*(bin%17);
    if(t==0) carry=0;
    __syncthreads();
    for(int base=0;base<p.w;base+=T) {
        int x=base+t,i=y*p.w+x;
        double v=0;
        if(x<p.w) {
            float mid=(p.a[3*i+c]+donor(p,i,c))*0.5f;
            v=p.agree[i]*fmaxf(0,1-fabsf(mid-center)/24);
        }
        double sum;
        Scan(scratch).InclusiveSum(v,sum);
        sum+=carry;
        if(x<p.w) prefix[x]=sum;
        __syncthreads();
        if(t==T-1) carry=sum;
        __syncthreads();
    }
    for(int x=t;x<p.w;x+=T) {
        int l=x-23,r=x+23;
        double s=prefix[min(r,p.w-1)]-(l>0?prefix[l-1]:0);
        s+=max(0,-l)*prefix[0]+max(0,r-p.w+1)*(prefix[p.w-1]-prefix[p.w-2]);
        p.rows[(bin*p.h+y)*p.w+x]=s;
    }
}
__global__ void vertical(Buffers p) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,bin=blockIdx.y;
    if(x>=p.w) return;
    // Independent 32-row stripes keep enough warps active.
    int y0=blockIdx.z*32,base=bin*p.h*p.w+x;
    double s=0;
    for(int k=-23;k<=23;k++) s+=p.rows[base+min(p.h-1,max(0,y0+k))*p.w];
    for(int y=y0;y<min(y0+32,p.h);y++) {
        p.freq[base+y*p.w]=float(s/2209.0);
        s+=p.rows[base+min(p.h-1,y+24)*p.w]-p.rows[base+max(0,y-23)*p.w];
    }
}
__global__ void support(Buffers p) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=p.w*p.h;
    if(i>=n) return;
    float s=0;
    for(int c=0;c<3;c++) {
        float a=p.a[3*i+c],b=donor(p,i,c),ac=0,bc=0;
        for(int k=0;k<17;k++) {
            float f=p.freq[(17*c+k)*n+i];
            ac+=f*fmaxf(0,1-fabsf(a-16*k)/16);
            bc+=f*fmaxf(0,1-fabsf(b-16*k)/16);
        }
        s+=(bc-ac)/3;
    }
    p.support[i]=s;
}
__global__ void blend(Buffers p) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p.w*p.h) return;
    int x=i%p.w,y=i/p.w;
    double sum=0;
    for(int dy=-2;dy<=2;dy++)
        for(int dx=-2;dx<=2;dx++)
            sum+=p.support[min(p.h-1,max(0,y+dy))*p.w+min(p.w-1,max(0,x+dx))];
    float confidence=fminf(1,fmaxf(0,(float(sum/25.0)-0.025f)/0.18f));
    float alpha=p.valid[i]*confidence*fminf(1,fmaxf(0,(p.delta[i]-9)/22));
    for(int c=0;c<3;c++) {
        float a=p.a[3*i+c];
        p.out[3*i+c]=__float2int_rn(a+alpha*(donor(p,i,c)-a));
    }
}
extern "C" void fusion_run(void* ctx,const void* a,const void* b,const void* valid,void* out) {
    auto p=*static_cast<Buffers*>(ctx);
    int n=p.w*p.h,g=(n+255)/256;
    check(cudaMemcpy(p.a,a,3*n,cudaMemcpyHostToDevice));
    check(cudaMemcpy(p.b,b,3*n,cudaMemcpyHostToDevice));
    check(cudaMemcpy(p.valid,valid,n,cudaMemcpyHostToDevice));
    check(cudaMemset(p.hist,0,1533*sizeof(int)));
    histogram<<<g,256>>>(p); median<<<1,3>>>(p); agreement<<<g,256>>>(p);
    horizontal<<<dim3(p.h,51),256,sizeof(double)*p.w>>>(p);
    vertical<<<dim3((p.w+63)/64,51,(p.h+31)/32),64>>>(p);
    support<<<g,256>>>(p); blend<<<g,256>>>(p);
    check(cudaGetLastError());
    check(cudaMemcpy(out,p.out,3*n,cudaMemcpyDeviceToHost));
}
extern "C" void fusion_free(void* ctx) {
    auto p=static_cast<Buffers*>(ctx);
    for(void* ptr : {static_cast<void*>(p->a),(void*)p->b,(void*)p->valid,(void*)p->out,(void*)p->hist,(void*)p->offset,(void*)p->agree,(void*)p->delta,(void*)p->support,(void*)p->freq,(void*)p->rows})
        check(cudaFree(ptr));
    delete p;
}
