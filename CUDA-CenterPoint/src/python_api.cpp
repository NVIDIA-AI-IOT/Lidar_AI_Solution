// src/python_api.cpp
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <string>

#include "common.h"
#include "centerpoint.h"
#include "postprocess.h"

namespace {
std::unique_ptr<CenterPoint> global_centerpoint = nullptr;
Params global_params;
cudaStream_t global_stream = nullptr;
float* d_points = nullptr;
int global_device_id = 0;
} // namespace

extern "C" {

void init_engine(const char* plan_file_path) {
    cudaSetDevice(global_device_id);
    std::cout << "Initializing CenterPoint Engine from: " << plan_file_path
              << " on GPU " << global_device_id << std::endl;

    if (global_stream == nullptr) {
        checkCudaErrors(cudaStreamCreateWithFlags(&global_stream, cudaStreamNonBlocking));
    }

    if (d_points == nullptr) {
        const size_t max_bytes = static_cast<size_t>(MAX_POINTS_NUM) *
                                 static_cast<size_t>(global_params.feature_num) *
                                 sizeof(float);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void**>(&d_points), max_bytes));
    }

    global_centerpoint = std::make_unique<CenterPoint>(std::string(plan_file_path), false);
    global_centerpoint->prepare();
}

int run_inference(float* points_array, int num_points, float* out_boxes) {
    if (!global_centerpoint || points_array == nullptr || out_boxes == nullptr || num_points <= 0) {
        return 0;
    }

    cudaSetDevice(global_device_id);

    unsigned int clamped_points = static_cast<unsigned int>(num_points);
    if (clamped_points > MAX_POINTS_NUM) {
        clamped_points = MAX_POINTS_NUM;
    }

    const size_t copy_bytes = static_cast<size_t>(clamped_points) *
                              static_cast<size_t>(global_params.feature_num) *
                              sizeof(float);

    checkCudaErrors(cudaMemcpyAsync(
        d_points,
        points_array,
        copy_bytes,
        cudaMemcpyHostToDevice,
        global_stream));

    global_centerpoint->doinfer(
        static_cast<void*>(d_points),
        clamped_points,
        global_stream);

    checkCudaErrors(cudaStreamSynchronize(global_stream));

    const auto& boxes = global_centerpoint->nms_pred_;
    const int num_detected = static_cast<int>(boxes.size());

    // Layout matches [x, y, z, w, l, h, rt, id, score] (9 floats per box)
    for (int i = 0; i < num_detected; ++i) {
        out_boxes[i * 9 + 0] = boxes[i].x;
        out_boxes[i * 9 + 1] = boxes[i].y;
        out_boxes[i * 9 + 2] = boxes[i].z;
        out_boxes[i * 9 + 3] = boxes[i].w;
        out_boxes[i * 9 + 4] = boxes[i].l;
        out_boxes[i * 9 + 5] = boxes[i].h;
        out_boxes[i * 9 + 6] = boxes[i].rt;
        out_boxes[i * 9 + 7] = static_cast<float>(boxes[i].id);
        out_boxes[i * 9 + 8] = boxes[i].score;
    }

    return num_detected;
}

void destroy_engine() {
    cudaSetDevice(global_device_id);
    if (global_stream != nullptr) {
        cudaStreamSynchronize(global_stream);
        cudaStreamDestroy(global_stream);
        global_stream = nullptr;
    }
    if (d_points != nullptr) {
        cudaFree(d_points);
        d_points = nullptr;
    }
    global_centerpoint.reset();
}

} // extern "C"
