# CMakeLists.txt — NoteDream engine native build
#
# Target SoC: Samsung Note 20 Ultra, Snapdragon 865+ (Cortex-A77).
# Cortex-A77 supports ARMv8.2-A + fp16 + dotprod ONLY.
# NEVER pass i8mm, bf16, or sve flags — those SIGILL on SD865+!

cmake_minimum_required(VERSION 3.22.1)
project(notedream_engine LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(NOTEDREAM_HOST_TESTS "Build host-side unit tests" OFF)

# llama.cpp is enabled by default only when the submodule is present.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
    set(NOTEDREAM_DEFAULT_LLAMA ON)
else()
    set(NOTEDREAM_DEFAULT_LLAMA OFF)
endif()
option(NOTEDREAM_ENABLE_LLAMA_CPP "Build with llama.cpp backend" ${NOTEDREAM_DEFAULT_LLAMA})

if(ANDROID)
    set(NOTEDREAM_DEFAULT_VULKAN ON)
    set(NOTEDREAM_DEFAULT_OPENCL ON)
else()
    set(NOTEDREAM_DEFAULT_VULKAN OFF)
    set(NOTEDREAM_DEFAULT_OPENCL OFF)
endif()
option(NOTEDREAM_ENABLE_VULKAN "Enable Vulkan compute backend" ${NOTEDREAM_DEFAULT_VULKAN})
option(NOTEDREAM_ENABLE_OPENCL "Enable OpenCL compute backend" ${NOTEDREAM_DEFAULT_OPENCL})

# ---------------------------------------------------------------------------
# Core static library
# ---------------------------------------------------------------------------
add_library(notedream_core STATIC
    src/gguf_inspector.cpp
    src/roofline_model.cpp
    src/causal_microbatch_scheduler.cpp
    src/trace_optimizer.cpp
    src/hardware_probe.cpp
    src/nnapi_npu_backend.cpp
    src/qnn_v66_backend.cpp
    src/sidecar_manager.cpp
    src/steering_engine.cpp
    src/interp_lab.cpp
    src/notedream_engine.cpp
    src/heteroinfer_partitioner.cpp
)

target_include_directories(notedream_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_include_directories(notedream_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor
)

target_compile_definitions(notedream_core PUBLIC
    $<$<BOOL:${NOTEDREAM_ENABLE_VULKAN}>:NOTEDREAM_ENABLE_VULKAN=1>
    $<$<BOOL:${NOTEDREAM_ENABLE_OPENCL}>:NOTEDREAM_ENABLE_OPENCL=1>
)

# ---------------------------------------------------------------------------
# Android shared library + JNI bridge
# ---------------------------------------------------------------------------
if(ANDROID)
    # arm64-v8a flags for Cortex-A77 (SD865+):
    # ARMv8.2-A + fp16 + dotprod. Explicitly NO i8mm, bf16, or sve!
    set(NOTEDREAM_ANDROID_ARM_FLAGS
        -march=armv8.2-a+fp16+dotprod
        -O3
        -ffast-math
        -fno-finite-math-only
        -flto=thin
    )
    target_compile_options(notedream_core PRIVATE ${NOTEDREAM_ANDROID_ARM_FLAGS})

    # llama.cpp backend (optional, attached to notedream_core so
    # notedream_engine.cpp compiles with NOTEDREAM_ENABLE_LLAMA_CPP=1).
    if(NOTEDREAM_ENABLE_LLAMA_CPP AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
        option(NOTEDREAM_LLAMA_VULKAN "Enable ggml-vulkan backend (requires vulkan.hpp + host toolchain)" ON)
        option(NOTEDREAM_LLAMA_OPENCL "Enable ggml-opencl backend (requires OpenCL headers + link stub)" ON)
        set(NOTEDREAM_OPENCL_INCLUDE_DIR "F:/Android/OpenCL-Headers" CACHE PATH "Path to Khronos OpenCL headers")
        set(NOTEDREAM_OPENCL_LIBRARY "F:/Android/opencl-stub/libOpenCL.so" CACHE FILEPATH "Link-time libOpenCL.so stub (not bundled)")
        set(NOTEDREAM_SHADERC_SOURCE_DIR "F:/Android/shaderc" CACHE PATH "Local Shaderc checkout for ggml-vulkan")
        set(NOTEDREAM_VK_HEADERS_DIR "F:/Android/Vulkan-Headers/include" CACHE PATH "Khronos Vulkan-Headers include dir")

        # Strictly ARMv8.2-A + fp16 + dotprod for Snapdragon 865+ (Cortex-A77).
        # Force -O3 in directory scope so llama.cpp/ggml kernels run optimized
        # even during Debug APK benchmarking.
        set(GGML_CPU_ARM_ARCH "armv8.2-a+fp16+dotprod" CACHE STRING "" FORCE)
        set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} -O3")
        set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O3")

        set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
        set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
        set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
        set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
        # Cortex-A77 (SD865+) is dotprod-only without i8mm/SME; GGML_CPU_REPACK (Q4_0_4_4)
        # outperforms KleidiAI's dotprod fallback on SD865+.
        set(NOTEDREAM_LLAMA_KLEIDIAI OFF CACHE BOOL "Enable Arm KleidiAI NEON+dotprod microkernels" FORCE)
        set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
        set(NOTEDREAM_USE_VULKAN OFF)
        if(EXISTS "${NOTEDREAM_VK_HEADERS_DIR}/vulkan/vulkan.hpp")
            set(NOTEDREAM_VK_INCLUDE_DIR "${NOTEDREAM_VK_HEADERS_DIR}")
        else()
            set(NOTEDREAM_VK_INCLUDE_DIR "${ANDROID_NDK}/sources/third_party/vulkan/src/include")
        endif()
        if(NOTEDREAM_LLAMA_VULKAN AND EXISTS "${NOTEDREAM_VK_INCLUDE_DIR}/vulkan/vulkan.hpp")
            set(NOTEDREAM_USE_VULKAN ON)
            if(EXISTS "${NOTEDREAM_SHADERC_SOURCE_DIR}/CMakeLists.txt")
                set(GGML_VULKAN_SHADERC_SOURCE_DIR "${NOTEDREAM_SHADERC_SOURCE_DIR}" CACHE PATH "" FORCE)
            endif()
            message(STATUS "NoteDream: enabling ggml-vulkan (Adreno 650, vulkan.hpp=${NOTEDREAM_VK_INCLUDE_DIR})")
        else()
            message(STATUS "NoteDream: vulkan.hpp not found; building without ggml-vulkan")
        endif()
        set(GGML_VULKAN ${NOTEDREAM_USE_VULKAN} CACHE BOOL "" FORCE)

        set(NOTEDREAM_USE_OPENCL OFF)
        if(NOTEDREAM_LLAMA_OPENCL AND EXISTS "${NOTEDREAM_OPENCL_INCLUDE_DIR}/CL/cl.h" AND EXISTS "${NOTEDREAM_OPENCL_LIBRARY}")
            set(NOTEDREAM_USE_OPENCL ON)
            set(OpenCL_INCLUDE_DIR "${NOTEDREAM_OPENCL_INCLUDE_DIR}" CACHE PATH "" FORCE)
            set(OpenCL_LIBRARY "${NOTEDREAM_OPENCL_LIBRARY}" CACHE FILEPATH "" FORCE)
            set(GGML_OPENCL_TARGET_VERSION "200" CACHE STRING "" FORCE)
            set(GGML_OPENCL_USE_ADRENO_KERNELS ON CACHE BOOL "" FORCE)
            set(GGML_OPENCL_EMBED_KERNELS ON CACHE BOOL "" FORCE)
            set(GGML_OPENCL_USE_ADRENO_BIN_KERNELS OFF CACHE BOOL "" FORCE)
            set(GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH OFF CACHE BOOL "" FORCE)
            message(STATUS "NoteDream: enabling ggml-opencl (Adreno 650, OpenCL 2.0)")
        else()
            message(STATUS "NoteDream: OpenCL headers/stub not found; building llama.cpp CPU-only")
        endif()
        set(GGML_OPENCL ${NOTEDREAM_USE_OPENCL} CACHE BOOL "" FORCE)
        add_subdirectory(third_party/llama.cpp)

        target_compile_definitions(notedream_core PUBLIC NOTEDREAM_ENABLE_LLAMA_CPP=1)
        target_link_libraries(notedream_core PUBLIC llama ggml)
        if(TARGET mtmd)
            target_compile_definitions(notedream_core PUBLIC NOTEDREAM_ENABLE_MTMD=1)
            target_link_libraries(notedream_core PUBLIC mtmd)
        endif()
        if(NOTEDREAM_USE_VULKAN AND TARGET ggml-vulkan)
            target_include_directories(ggml-vulkan BEFORE PRIVATE "${NOTEDREAM_VK_INCLUDE_DIR}")
            target_link_libraries(notedream_core PUBLIC ggml-vulkan)
        endif()
        if(NOTEDREAM_USE_OPENCL AND TARGET ggml-opencl)
            target_link_libraries(notedream_core PUBLIC ggml-opencl)
        endif()
    endif()

    add_library(notedream_engine SHARED
        src/jni_bridge.cpp
    )

    target_link_libraries(notedream_engine PRIVATE
        notedream_core
        android
        log
        dl
    )

    target_compile_definitions(notedream_engine PRIVATE
        NOTEDREAM_BUILD_JNI=1
    )

    target_compile_options(notedream_engine PRIVATE ${NOTEDREAM_ANDROID_ARM_FLAGS})
endif()

# ---------------------------------------------------------------------------
# Host tests
# ---------------------------------------------------------------------------
if(NOTEDREAM_HOST_TESTS)
    add_executable(notedream_tests
        tests/test_notedream.cpp
    )

    target_link_libraries(notedream_tests PRIVATE
        notedream_core
    )

    if(MSVC)
        target_compile_options(notedream_tests PRIVATE
            /W3 /permissive- /EHsc
        )
    else()
        target_compile_options(notedream_tests PRIVATE
            -Wall -Wextra
        )
    endif()
endif()