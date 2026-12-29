cmake_minimum_required(VERSION 3.22)
project(sm8650_open_isp_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_QNN "Enable Qualcomm QNN HTP v75 runtime backend" ON)
option(ENABLE_OPENCL "Enable dynamic Adreno OpenCL HDR+ backend" ON)
set(QAIRT_SDK_ROOT "C:/QualcomnSDK/qairt/2.53.0.261127" CACHE PATH "Path to QAIRT 2.53.0 SDK root")

set(ENGINE_CORE_SRCS
    core/dng_io.cpp
    core/hp3_ksigma.cpp
    core/bayer_tiler.cpp
)

set(ENGINE_GPU_SRCS
    gpu/opencl_dyn.cpp
    gpu/hdrplus_opencl.cpp
)

set(ENGINE_NPU_SRCS
    npu/qnn_htp_runner.cpp
)

set(ENGINE_DEVELOP_SRCS
    develop/isp_stage3.cpp
    develop/rcd_demosaic.cpp
    develop/hdr_iso21496.cpp
    develop/uhdr_jpeg_encoder.cpp
)

set(ENGINE_API_SRCS
    api/raw_pipe_api.cpp
)

set(ALL_ENGINE_SRCS
    ${ENGINE_CORE_SRCS}
    ${ENGINE_GPU_SRCS}
    ${ENGINE_NPU_SRCS}
    ${ENGINE_DEVELOP_SRCS}
    ${ENGINE_API_SRCS}
)

# Compile engine sources once into an OBJECT library (shared by myrawpipe and myrawpipe_static)
add_library(myrawpipe_obj OBJECT ${ALL_ENGINE_SRCS})
target_include_directories(myrawpipe_obj PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if(ANDROID)
    target_compile_options(myrawpipe_obj PRIVATE -O3 -march=armv8.2-a+fp16+dotprod -ffunction-sections -fdata-sections -fPIC -Wall -Wextra)
else()
    target_compile_options(myrawpipe_obj PRIVATE -O3 -Wall -Wextra)
endif()

# Shared library for Android APK / JNI integration
set(OPENISP_JNI_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../app/openisp/jni/openisp_jni.cpp")
if(ANDROID AND EXISTS "${OPENISP_JNI_SRC}")
    add_library(myrawpipe SHARED $<TARGET_OBJECTS:myrawpipe_obj> "${OPENISP_JNI_SRC}" npu/video_denoise_runner.cpp)
    target_compile_definitions(myrawpipe PRIVATE ENABLE_VIDEO_GL_NPU=1)
    target_compile_options(myrawpipe PRIVATE -O3 -march=armv8.2-a+fp16+dotprod -ffunction-sections -fdata-sections -Wall -Wextra)
else()
    add_library(myrawpipe SHARED $<TARGET_OBJECTS:myrawpipe_obj>)
endif()
target_include_directories(myrawpipe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Static library linked into CLI & unit tests
add_library(myrawpipe_static STATIC $<TARGET_OBJECTS:myrawpipe_obj>)
target_include_directories(myrawpipe_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Optional native libjpeg-turbo + libultrahdr static integration (S2 fast Ultra HDR + EXIF)
set(THIRD_PARTY_ARM64_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../local_data/third_party/install_arm64")
if(ANDROID AND EXISTS "${THIRD_PARTY_ARM64_DIR}/lib/libuhdr.a" AND EXISTS "${THIRD_PARTY_ARM64_DIR}/lib/libturbojpeg.a")
    message(STATUS "Enabling native libultrahdr + libjpeg-turbo NEON encoder from ${THIRD_PARTY_ARM64_DIR}")
    target_compile_definitions(myrawpipe_obj PUBLIC ENABLE_UHDR=1)
    target_include_directories(myrawpipe_obj PRIVATE "${THIRD_PARTY_ARM64_DIR}/include")
    foreach(tgt myrawpipe myrawpipe_static)
        target_compile_definitions(${tgt} PUBLIC ENABLE_UHDR=1)
        target_include_directories(${tgt} PRIVATE "${THIRD_PARTY_ARM64_DIR}/include")
        target_link_libraries(${tgt} PUBLIC
            "${THIRD_PARTY_ARM64_DIR}/lib/libuhdr.a"
            "${THIRD_PARTY_ARM64_DIR}/lib/libturbojpeg.a"
            "${THIRD_PARTY_ARM64_DIR}/lib/libjpeg.a"
        )
    endforeach()
endif()

if(ANDROID AND ENABLE_QNN)
    if(NOT EXISTS "${QAIRT_SDK_ROOT}/include/QNN/QnnInterface.h")
        message(FATAL_ERROR "QAIRT QNN headers not found at ${QAIRT_SDK_ROOT}/include/QNN")
    endif()
    foreach(tgt myrawpipe_obj myrawpipe myrawpipe_static)
        target_compile_definitions(${tgt} PUBLIC ENABLE_QNN=1)
        target_include_directories(${tgt} PRIVATE "${QAIRT_SDK_ROOT}/include/QNN")
    endforeach()
endif()

if(ANDROID AND ENABLE_OPENCL)
    foreach(tgt myrawpipe_obj myrawpipe myrawpipe_static)
        target_compile_definitions(${tgt} PUBLIC ENABLE_OPENCL=1)
    endforeach()
endif()

if(ANDROID)
    target_link_options(myrawpipe PRIVATE -Wl,--gc-sections -Wl,--strip-debug)
    target_link_libraries(myrawpipe PUBLIC dl log EGL GLESv3 android)
    target_link_libraries(myrawpipe_static PUBLIC dl log)
endif()

add_executable(raw_pipe_cli cli/main.cpp)
target_link_libraries(raw_pipe_cli PRIVATE myrawpipe_static)
target_compile_options(raw_pipe_cli PRIVATE -O3 -Wall -Wextra)
if(ANDROID)
    target_link_libraries(raw_pipe_cli PRIVATE dl log)
endif()

option(BUILD_CORE_TESTS "Build test_core_cpu unit test binary" OFF)
if(NOT ANDROID OR BUILD_CORE_TESTS)
    add_executable(test_core_cpu tests/test_core_cpu.cpp)
    target_link_libraries(test_core_cpu PRIVATE myrawpipe_static)
    target_compile_options(test_core_cpu PRIVATE -O2 -Wall -Wextra)
    if(ANDROID)
        target_link_libraries(test_core_cpu PRIVATE dl log)
    endif()
endif()
