#include "model/backend.h"

// make_cuda_backend in builds without the CUDA backend
namespace cohear
{
    std::unique_ptr<backend> make_cuda_backend(const model_config &, const model_weights &, std::string &error)
    {
        error = "this build has no CUDA backend (configure with -DCOHEAR_CUDA=ON)";
        return nullptr;
    }
}
