# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

cmake_minimum_required(VERSION 2.8.7)
project(centerpoint)
set(arch ${CMAKE_HOST_SYSTEM_PROCESSOR})

if(${arch}     STREQUAL  "aarch64")
  # set(TENSORRT_ROOT         /root/.kiwi/lib/TensorRT-8.5.3.1-cuda11x)
  # set(CUDA_TOOLKIT_ROOT_DIR /root/.kiwi/lib/cuda-11.8)
elseif(${arch} STREQUAL "x86_64")
  # set(TENSORRT_ROOT         /usr/include/x86_64-linux-gnu)
  set(CUDA_TOOLKIT_ROOT_DIR /usr/local/cuda-11.8)
endif()

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS_RELEASE "-std=c++17 -Wextra -Wall -Wno-deprecated-declarations -O3")
set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} -gencode arch=compute_80,code=compute_80)
#set(TENSORRT_INCLUDE ${TENSORRT_ROOT}/include)
set(TENSORRT_INCLUDE /usr/include/x86_64-linux-gnu)
#set(TENSORRT_LIB     ${TENSORRT_ROOT}/lib)
set(TENSORRT_LIB     /usr/lib/x86_64-linux-gnu)

find_package(CUDA REQUIRED)
if(${CMAKE_BUILD_TYPE} STREQUAL "Debug")
  message("Using Debug Mode")
  set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} -g -G --ptxas-options=-v)
endif()

include_directories(
  ${CUDA_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE}
  3rdparty/libspconv/include
  include
)

link_directories(
  /opt/protobuf-3.6.1/lib
  ${TENSORRT_LIB}
  3rdparty/libspconv/lib/${arch}
)

set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--disable-new-dtags,-rpath,/opt/protobuf-3.6.1/lib")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,--disable-new-dtags,-rpath,/opt/protobuf-3.6.1/lib")

file(GLOB_RECURSE SOURCE_FILES 
  src/*.cu 
  src/*.cpp
)

# Keep CLI executable sources separate from Python API wrapper
set(CLI_SOURCE_FILES ${SOURCE_FILES})
list(REMOVE_ITEM CLI_SOURCE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src/python_api.cpp")

cuda_add_executable(${PROJECT_NAME} main.cpp ${CLI_SOURCE_FILES})

target_link_libraries(${PROJECT_NAME}
    ${TENSORRT_LIB}/libnvinfer.so
    ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/libspconv/lib/${arch}/libspconv.so
    -Wl,--no-as-needed
    /opt/protobuf-3.6.1/lib/libprotobuf.so
    -Wl,--as-needed
)

# Shared library for Python ctypes integration
cuda_add_library(centerpoint_api SHARED ${SOURCE_FILES})

set_target_properties(centerpoint_api PROPERTIES
    OUTPUT_NAME "centerpoint_api"
    BUILD_RPATH "${TENSORRT_LIB};/opt/protobuf-3.6.1/lib;${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/libspconv/lib/${arch}"
    INSTALL_RPATH "${TENSORRT_LIB};/opt/protobuf-3.6.1/lib;${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/libspconv/lib/${arch}"
)

target_link_libraries(centerpoint_api
    ${TENSORRT_LIB}/libnvinfer.so
    ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/libspconv/lib/${arch}/libspconv.so
    -Wl,--no-as-needed
    /opt/protobuf-3.6.1/lib/libprotobuf.so
    -Wl,--as-needed
    ${CUDA_LIBRARIES}
)
