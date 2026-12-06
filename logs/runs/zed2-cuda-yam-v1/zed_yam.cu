// Frozen sunny_surface_v1 eye selection, using 8-connected components.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
using byte=unsigned char;
// 64-bit sum of squares is required for frame-sized components.
struct Sums {unsigned n,a,b; unsigned long long aa,bb; double ea,eb;};
struct State {int w,h; byte *left,*right,*valid,*a,*b,*tmp,*eye,*out;
    int *hist,*offset,*parent; Sums *sum;};
static void ck(cudaError_t e){if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));abort();}}
template<class T> void allocate(T*& p,int n){ck(cudaMalloc(&p,sizeof(T)*n));}
extern "C" void* yam_create(int w,int h){
    auto p=new State{}; p->w=w;p->h=h;int n=w*h;
    allocate(p->left,3*n);allocate(p->right,3*n);allocate(p->valid,n);
    allocate(p->a,n);allocate(p->b,n);allocate(p->tmp,n);allocate(p->eye,n);allocate(p->out,3*n);
    allocate(p->hist,511);allocate(p->offset,1);allocate(p->parent,n);allocate(p->sum,n);
    return p;
}
__device__ int gray(const byte* rgb){return (9798*rgb[0]+19235*rgb[1]+3735*rgb[2]+16384)>>15;}
__global__ void grayscale(State p){
    __shared__ unsigned counts[511];
    for(int j=threadIdx.x;j<511;j+=blockDim.x)counts[j]=0;
    __syncthreads();
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<p.w*p.h){int a=gray(p.left+3*i),b=gray(p.right+3*i);p.a[i]=a;p.b[i]=b;
        if(p.valid[i])atomicAdd(counts+255+a-b,1);}
    __syncthreads();
    for(int j=threadIdx.x;j<511;j+=blockDim.x)if(counts[j])atomicAdd(p.hist+j,counts[j]);
}
__global__ void offset(State p){
    int n=0,prev=0,low=0,high=0;
    for(int j=0;j<511;j++)n+=p.hist[j];
    for(int j=0;j<511;j++){int v=prev+p.hist[j];
        if(prev<=(n-1)/2 && v>(n-1)/2) low=j-255;
        if(prev<=n/2 && v>n/2)high=j-255;
        prev=v;}
    *p.offset=low+high;
}
__global__ void candidate(State p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.w*p.h)return;
    int b=max(0,min(510,2*p.b[i]+*p.offset))/2;p.b[i]=b;p.eye[i]=p.valid[i] && abs(p.a[i]-b)>=20;
}
template<bool erode> __global__ void cross(State p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.w*p.h)return;
    int x=i%p.w,y=i/p.w;
    auto a=erode?p.eye:p.tmp;
    int v=a[i]+(x?a[i-1]:erode)+(x+1<p.w?a[i+1]:erode)
           +(y?a[i-p.w]:erode)+(y+1<p.h?a[i+p.w]:erode);
    if(erode)p.tmp[i]=(v==5);
    else {p.eye[i]=v>0;p.parent[i]=v?i:-1;}
}
__device__ int root(int *parent,int i){
    int j;
    while((j=atomicAdd(parent+i,0))!=i)i=j;
    return i;
}
__device__ void join(int *parent,int i,int j){
    while(true){i=root(parent,i);j=root(parent,j);if(i==j)return;
        int hi=max(i,j),lo=min(i,j);
        if(atomicCAS(parent+hi,hi,lo)==hi)return;}
}
__global__ void connect(State p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.w*p.h||!p.eye[i])return;
    int x=i%p.w;
    if(x && p.eye[i-1])join(p.parent,i,i-1);
    if(i>=p.w)for(int dx=-1;dx<=1;dx++)if(x+dx>=0 && x+dx<p.w && p.eye[i-p.w+dx])join(p.parent,i,i-p.w+dx);
}
__device__ float variance(const byte* img,int w,int h,int x,int y){
    int s=0,ss=0;
    for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
        int yy=y+dy,xx=x+dx;
        yy=yy<0?1:yy>=h?h-2:yy;xx=xx<0?1:xx>=w?w-2:xx;
        int t=img[yy*w+xx];s+=t;ss+=t*t;}
    float m=float(s/9.0);
    return float(ss/9.0)-m*m;
}
__global__ void accumulate(State p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.w*p.h||!p.eye[i])return;
    int r=root(p.parent,i);atomicExch(p.parent+i,r);
    auto s=p.sum+r;unsigned a=p.a[i],b=p.b[i];
    atomicAdd(&s->n,1);atomicAdd(&s->a,a);atomicAdd(&s->b,b);
    atomicAdd(&s->aa,(unsigned long long)(a*a));atomicAdd(&s->bb,(unsigned long long)(b*b));
    int x=i%p.w,y=i/p.w;bool edge=false;
    for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++)
        if(x+dx<0||x+dx>=p.w||y+dy<0||y+dy>=p.h||!p.eye[i+dy*p.w+dx])edge=true;
    if(edge){atomicAdd(&s->ea,(double)variance(p.a,p.w,p.h,x,y));atomicAdd(&s->eb,(double)variance(p.b,p.w,p.h,x,y));}
}
__global__ void select_eye(State p){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.w*p.h)return;
    int eye=p.valid[i]?0:3;
    int r=p.parent[i];
    if(r>=0){auto s=p.sum[r];
        if(s.n>=12){double a=double(s.a)/s.n,b=double(s.b)/s.n;
            double va=double(s.aa)/s.n-a*a,vb=double(s.bb)/s.n-b*b;
            bool right;
            if(fmax(va,vb)<=800)right=s.ea>s.eb;
            else if(fmin(va,vb)>800 && fabs(va-vb)>50)right=va<vb;
            else right=a+b>200?a>b:a<b;
            eye=right?2:1;}}
    p.eye[i]=eye;
    for(int c=0;c<3;c++)p.out[3*i+c]=(eye==2?p.right:p.left)[3*i+c];
}
extern "C" void yam_run(void* ctx,const byte* a,const byte* b,const byte* valid,byte* out){
    auto p=*static_cast<State*>(ctx);int n=p.w*p.h,g=(n+255)/256;
    ck(cudaMemcpy(p.left,a,3*n,cudaMemcpyHostToDevice));ck(cudaMemcpy(p.right,b,3*n,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(p.valid,valid,n,cudaMemcpyHostToDevice));ck(cudaMemset(p.hist,0,511*sizeof(int)));
    ck(cudaMemset(p.sum,0,n*sizeof(Sums)));
    grayscale<<<g,256>>>(p);offset<<<1,1>>>(p);candidate<<<g,256>>>(p);
    cross<true><<<g,256>>>(p);cross<false><<<g,256>>>(p);connect<<<g,256>>>(p);
    accumulate<<<g,256>>>(p);select_eye<<<g,256>>>(p);ck(cudaGetLastError());
    ck(cudaMemcpy(out,p.out,3*n,cudaMemcpyDeviceToHost));
}
extern "C" void yam_eye(void* ctx,byte* eye){auto p=*static_cast<State*>(ctx);ck(cudaMemcpy(eye,p.eye,p.w*p.h,cudaMemcpyDeviceToHost));}
extern "C" void yam_free(void* ctx){auto p=static_cast<State*>(ctx);
    for(void* q:{(void*)p->left,(void*)p->right,(void*)p->valid,(void*)p->a,(void*)p->b,(void*)p->tmp,(void*)p->eye,(void*)p->out,(void*)p->hist,(void*)p->offset,(void*)p->parent,(void*)p->sum})ck(cudaFree(q));
    delete p;
}
