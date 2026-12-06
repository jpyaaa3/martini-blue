#include <libsgm.h>
#include <cuda_runtime.h>
extern "C" void* create_matcher(int w,int h) {
    return new sgm::StereoSGM(w,h,128,8,16,sgm::EXECUTE_INOUT_HOST2HOST,
        sgm::StereoSGM::Parameters(10,120,0.95f,true));
}
extern "C" int disparity(void* ctx,const void* a,const void* b,void* out) {
    static_cast<sgm::StereoSGM*>(ctx)->execute(a,b,out);
    return cudaDeviceSynchronize();
}
extern "C" void release_matcher(void* ctx) { delete static_cast<sgm::StereoSGM*>(ctx); }
