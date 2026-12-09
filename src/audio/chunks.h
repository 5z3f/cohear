#pragma once

#include <cstddef>
#include <span>
#include <vector>

// where long audio is cut into the chunks the model transcribes one at a time
namespace cohear
{
    struct chunk_span
    {
        std::size_t begin = 0;
        std::size_t end = 0;
    };

    struct chunking
    {
        int sample_rate = 16000;
        // chunks are at most this long
        double max_clip_seconds = 35.0;
        // each cut is searched for in the last this many seconds before a max_clip mark
        double boundary_search_seconds = 5.0;
        // in windows of this many samples
        int min_energy_window_samples = 1600;
    };

    // where transformers' feature extractor splits audio longer than max_clip - boundary_search seconds: at the
    // quietest window of the last boundary_search seconds before each max_clip mark
    [[nodiscard]] std::vector<chunk_span> split_chunks(std::span<const float> samples, const chunking &options);
}
