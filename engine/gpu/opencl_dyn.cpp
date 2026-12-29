#include "opencl_dyn.h"

#ifdef __ANDROID__
#include <dlfcn.h>
#endif

namespace sm8650 {

bool OpenCLApi::load(std::string* err) {
#ifdef __ANDROID__
    if (lib_handle) return true;
    const char* candidates[] = {
        "libOpenCL.so",
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL.so",
    };
    for (const char* path : candidates) {
        lib_handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (lib_handle) break;
    }
    if (!lib_handle) {
        if (err) {
            const char* de = dlerror();
            *err = std::string("dlopen libOpenCL.so failed: ") + (de ? de : "unknown");
        }
        return false;
    }

    auto sym = [&](const char* name) -> void* { return dlsym(lib_handle, name); };
    clGetPlatformIDs = reinterpret_cast<decltype(clGetPlatformIDs)>(sym("clGetPlatformIDs"));
    clGetDeviceIDs = reinterpret_cast<decltype(clGetDeviceIDs)>(sym("clGetDeviceIDs"));
    clGetDeviceInfo = reinterpret_cast<decltype(clGetDeviceInfo)>(sym("clGetDeviceInfo"));
    clCreateContext = reinterpret_cast<decltype(clCreateContext)>(sym("clCreateContext"));
    clReleaseContext = reinterpret_cast<decltype(clReleaseContext)>(sym("clReleaseContext"));
    clCreateCommandQueue = reinterpret_cast<decltype(clCreateCommandQueue)>(sym("clCreateCommandQueue"));
    clCreateCommandQueueWithProperties = reinterpret_cast<decltype(clCreateCommandQueueWithProperties)>(sym("clCreateCommandQueueWithProperties"));
    clReleaseCommandQueue = reinterpret_cast<decltype(clReleaseCommandQueue)>(sym("clReleaseCommandQueue"));
    clFlush = reinterpret_cast<decltype(clFlush)>(sym("clFlush"));
    clFinish = reinterpret_cast<decltype(clFinish)>(sym("clFinish"));
    clCreateBuffer = reinterpret_cast<decltype(clCreateBuffer)>(sym("clCreateBuffer"));
    clCreateSubBuffer = reinterpret_cast<decltype(clCreateSubBuffer)>(sym("clCreateSubBuffer"));
    clReleaseMemObject = reinterpret_cast<decltype(clReleaseMemObject)>(sym("clReleaseMemObject"));
    clEnqueueWriteBuffer = reinterpret_cast<decltype(clEnqueueWriteBuffer)>(sym("clEnqueueWriteBuffer"));
    clEnqueueReadBuffer = reinterpret_cast<decltype(clEnqueueReadBuffer)>(sym("clEnqueueReadBuffer"));
    clEnqueueMapBuffer = reinterpret_cast<decltype(clEnqueueMapBuffer)>(sym("clEnqueueMapBuffer"));
    clEnqueueUnmapMemObject = reinterpret_cast<decltype(clEnqueueUnmapMemObject)>(sym("clEnqueueUnmapMemObject"));
    clGetEventProfilingInfo = reinterpret_cast<decltype(clGetEventProfilingInfo)>(sym("clGetEventProfilingInfo"));
    clReleaseEvent = reinterpret_cast<decltype(clReleaseEvent)>(sym("clReleaseEvent"));
    clCreateProgramWithSource = reinterpret_cast<decltype(clCreateProgramWithSource)>(sym("clCreateProgramWithSource"));
    clCreateProgramWithBinary = reinterpret_cast<decltype(clCreateProgramWithBinary)>(sym("clCreateProgramWithBinary"));
    clGetProgramInfo = reinterpret_cast<decltype(clGetProgramInfo)>(sym("clGetProgramInfo"));
    clBuildProgram = reinterpret_cast<decltype(clBuildProgram)>(sym("clBuildProgram"));
    clGetProgramBuildInfo = reinterpret_cast<decltype(clGetProgramBuildInfo)>(sym("clGetProgramBuildInfo"));
    clReleaseProgram = reinterpret_cast<decltype(clReleaseProgram)>(sym("clReleaseProgram"));
    clCreateKernel = reinterpret_cast<decltype(clCreateKernel)>(sym("clCreateKernel"));
    clReleaseKernel = reinterpret_cast<decltype(clReleaseKernel)>(sym("clReleaseKernel"));
    clSetKernelArg = reinterpret_cast<decltype(clSetKernelArg)>(sym("clSetKernelArg"));
    clEnqueueNDRangeKernel = reinterpret_cast<decltype(clEnqueueNDRangeKernel)>(sym("clEnqueueNDRangeKernel"));

    if (!clGetPlatformIDs || !clGetDeviceIDs || !clCreateContext || !clCreateCommandQueue ||
        !clCreateBuffer || !clCreateProgramWithSource || !clBuildProgram || !clCreateKernel ||
        !clSetKernelArg || !clEnqueueNDRangeKernel || !clEnqueueWriteBuffer || !clEnqueueReadBuffer ||
        !clFinish) {
        if (err) *err = "Missing required OpenCL symbols in libOpenCL.so";
        unload();
        return false;
    }
    return true;
#else
    if (err) *err = "OpenCL dynamic loader is Android-only in this build";
    return false;
#endif
}

void OpenCLApi::unload() {
#ifdef __ANDROID__
    if (lib_handle) {
        dlclose(lib_handle);
    }
#endif
    *this = OpenCLApi{};
}

}  // namespace sm8650
