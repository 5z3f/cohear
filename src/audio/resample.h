#pragma once

#include <span>
#include <vector>

namespace cohear
{
    // band-limited sample-rate conversion: polyphase windowed sinc (Kaiser window) at the exact rational ratio;
    // ceil(size * to_rate / from_rate) samples out
    [[nodiscard]] std::vector<float> resample(std::span<const float> input, int from_rate, int to_rate);
}
