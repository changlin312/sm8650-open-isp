#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

// Minimal self-contained OpenCL 1.2 C ABI definitions for dynamic loading
// from /vendor/lib64/libOpenCL.so without external header dependencies.
extern "C" {

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef uint64_t cl_queue_properties;
typedef uint32_t cl_bool;
typedef cl_uint cl_platform_info;
typedef cl_uint cl_device_info;
typedef cl_uint cl_program_info;
typedef cl_uint cl_program_build_info;
typedef cl_uint cl_buffer_create_type;
typedef cl_uint cl_profiling_info;
typedef cl_bitfield cl_map_flags;
typedef intptr_t cl_context_properties;

typedef struct _cl_buffer_region {
    size_t origin;
    size_t size;
} cl_buffer_region;

typedef struct _cl_platform_id* cl_platform_id;
typedef struct _cl_device_id* cl_device_id;
typedef struct _cl_context* cl_context;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem* cl_mem;
typedef struct _cl_program* cl_program;
typedef struct _cl_kernel* cl_kernel;
typedef struct _cl_event* cl_event;

static constexpr cl_int CL_SUCCESS = 0;
static constexpr cl_bool CL_TRUE = 1;
static constexpr cl_bool CL_FALSE = 0;
static constexpr cl_device_type CL_DEVICE_TYPE_GPU = (1ULL << 2);
static constexpr cl_device_type CL_DEVICE_TYPE_ALL = 0xFFFFFFFFULL;
static constexpr cl_device_info CL_DEVICE_NAME = 0x102B;
static constexpr cl_device_info CL_DEVICE_VENDOR = 0x102C;
static constexpr cl_device_info CL_DRIVER_VERSION = 0x102D;
static constexpr cl_device_info CL_DEVICE_VERSION = 0x102F;
static constexpr cl_device_info CL_DEVICE_EXTENSIONS = 0x1030;
static constexpr cl_device_info CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
static constexpr cl_device_info CL_DEVICE_LOCAL_MEM_SIZE = 0x1023;
static constexpr cl_mem_flags CL_MEM_READ_WRITE = (1ULL << 0);
static constexpr cl_mem_flags CL_MEM_WRITE_ONLY = (1ULL << 1);
static constexpr cl_mem_flags CL_MEM_READ_ONLY = (1ULL << 2);
static constexpr cl_mem_flags CL_MEM_USE_HOST_PTR = (1ULL << 3);
static constexpr cl_mem_flags CL_MEM_ALLOC_HOST_PTR = (1ULL << 4);
static constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR = (1ULL << 5);
static constexpr cl_command_queue_properties CL_QUEUE_PROFILING_ENABLE = (1ULL << 1);
static constexpr cl_queue_properties CL_QUEUE_PROPERTIES = 0x1093;
static constexpr cl_queue_properties CL_QUEUE_PRIORITY_KHR = 0x1096;
static constexpr cl_queue_properties CL_QUEUE_PRIORITY_LOW_KHR = (1ULL << 2);
static constexpr cl_map_flags CL_MAP_READ = (1ULL << 0);
static constexpr cl_map_flags CL_MAP_WRITE = (1ULL << 1);
static constexpr cl_map_flags CL_MAP_WRITE_INVALIDATE_REGION = (1ULL << 2);
static constexpr cl_profiling_info CL_PROFILING_COMMAND_QUEUED = 0x1280;
static constexpr cl_profiling_info CL_PROFILING_COMMAND_SUBMIT = 0x1281;
static constexpr cl_profiling_info CL_PROFILING_COMMAND_START = 0x1282;
static constexpr cl_profiling_info CL_PROFILING_COMMAND_END = 0x1283;
static constexpr cl_program_info CL_PROGRAM_BINARY_SIZES = 0x1165;
static constexpr cl_program_info CL_PROGRAM_BINARIES = 0x1166;
static constexpr cl_program_build_info CL_PROGRAM_BUILD_LOG = 0x1183;
static constexpr cl_buffer_create_type CL_BUFFER_CREATE_TYPE_REGION = 0x1220;

}  // extern "C"

namespace sm8650 {

struct OpenCLApi {
    void* lib_handle = nullptr;

    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*) = nullptr;
    cl_context (*clCreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*,
                                  void (*)(const char*, const void*, size_t, void*), void*, cl_int*) = nullptr;
    cl_int (*clReleaseContext)(cl_context) = nullptr;
    cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*) = nullptr;
    cl_command_queue (*clCreateCommandQueueWithProperties)(cl_context, cl_device_id, const cl_queue_properties*, cl_int*) = nullptr;
    cl_int (*clReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_int (*clFlush)(cl_command_queue) = nullptr;
    cl_int (*clFinish)(cl_command_queue) = nullptr;
    cl_mem (*clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
    cl_mem (*clCreateSubBuffer)(cl_mem, cl_mem_flags, cl_buffer_create_type, const void*, cl_int*) = nullptr;
    cl_int (*clReleaseMemObject)(cl_mem) = nullptr;
    cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*,
                                   cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*,
                                  cl_uint, const cl_event*, cl_event*) = nullptr;
    void* (*clEnqueueMapBuffer)(cl_command_queue, cl_mem, cl_bool, cl_map_flags, size_t, size_t,
                                cl_uint, const cl_event*, cl_event*, cl_int*) = nullptr;
    cl_int (*clEnqueueUnmapMemObject)(cl_command_queue, cl_mem, void*,
                                      cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clGetEventProfilingInfo)(cl_event, cl_profiling_info, size_t, void*, size_t*) = nullptr;
    cl_int (*clReleaseEvent)(cl_event) = nullptr;
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_program (*clCreateProgramWithBinary)(cl_context, cl_uint, const cl_device_id*, const size_t*,
                                            const unsigned char**, cl_int*, cl_int*) = nullptr;
    cl_int (*clGetProgramInfo)(cl_program, cl_program_info, size_t, void*, size_t*) = nullptr;
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*,
                             void (*)(cl_program, void*), void*) = nullptr;
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*) = nullptr;
    cl_int (*clReleaseProgram)(cl_program) = nullptr;
    cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (*clReleaseKernel)(cl_kernel) = nullptr;
    cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*,
                                     const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;

    bool load(std::string* err = nullptr);
    void unload();
    bool is_loaded() const { return lib_handle != nullptr; }
};

}  // namespace sm8650
