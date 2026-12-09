#include "model/cuda_upload.h"

#include <cstdint>
#include <format>

namespace cohear
{
    // a vector of floats on the device
    cuda::buffer to_device(const std::vector<float> &values, bool &ok)
    {
        cuda::buffer out;
        ok = ok && cuda::upload(out, values.data(), values.size() * sizeof(float));
        return out;
    }

    // the CPU's packed panels back to rows of k (bfloat16), or rows of int8 and their group scales
    cuda::matrix to_device(const packed_matrix &w, bool &ok, std::string &error)
    {
        cuda::matrix out;
        out.n = w.n();
        out.k = w.k();
        out.int8 = w.format() == weight_format::int8;
        const int n = w.n();
        const int k = w.k();
        constexpr int pr = packed_matrix::panel_rows;
        if (out.int8)
        {
            if (k % cuda::matrix::group != 0)
            {
                ok = false;
                error = std::format("int8 layer of width {} is not a whole number of groups", k);
                return out;
            }
            const int groups = k / cuda::matrix::group;
            std::vector<std::int8_t> values(static_cast<std::size_t>(n) * k);
            std::vector<float> scales(static_cast<std::size_t>(n) * groups);
            for (int i = 0; i < n; ++i)
            {
                const std::int8_t *panel = w.panel_q(i / pr);
                const float *panel_scales = w.scales(i / pr);
                for (int j = 0; j < k; ++j)
                    values[static_cast<std::size_t>(i) * k + j] = panel[static_cast<std::size_t>(j) * pr + i % pr];
                for (int g = 0; g < groups; ++g)
                    scales[static_cast<std::size_t>(i) * groups + g] = panel_scales[static_cast<std::size_t>(g) * pr + i % pr];
            }
            ok = ok && cuda::upload(out.values, values.data(), values.size());
            ok = ok && cuda::upload(out.scales, scales.data(), scales.size() * sizeof(float));
        }
        else
        {
            std::vector<std::uint16_t> values(static_cast<std::size_t>(n) * k);
            for (int i = 0; i < n; ++i)
            {
                const std::uint16_t *panel = w.panel(i / pr);
                for (int j = 0; j < k; ++j)
                    values[static_cast<std::size_t>(i) * k + j] = panel[static_cast<std::size_t>(j) * pr + i % pr];
            }
            ok = ok && cuda::upload(out.values, values.data(), values.size() * sizeof(std::uint16_t));
        }
        if (w.bias() != nullptr)
            ok = ok && cuda::upload(out.bias, w.bias(), static_cast<std::size_t>(n) * sizeof(float));
        return out;
    }
}
