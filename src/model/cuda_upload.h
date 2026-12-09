#pragma once

#include "cpu/gemm.h"
#include "cuda/cuda.h"

#include <string>
#include <vector>

// host weights to the GPU (the CUDA backend and its tests)
namespace cohear
{
    // floats as they are; ok turns false on a failure
    [[nodiscard]] cuda::buffer to_device(const std::vector<float> &values, bool &ok);
    // the CPU's 16-row panels back to rows of k: bfloat16 values, or int8 values and their group scales
    [[nodiscard]] cuda::matrix to_device(const packed_matrix &w, bool &ok, std::string &error);
}
