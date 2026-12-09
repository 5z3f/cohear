#include "audio/chunks.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cohear
{
    std::vector<chunk_span> split_chunks(std::span<const float> samples, const chunking &options)
    {
        const int rate = options.sample_rate;
        const std::size_t total = samples.size();
        const double fast_path = std::max(0.0, options.max_clip_seconds - options.boundary_search_seconds);
        if (static_cast<double>(total) / rate <= fast_path)
            return {{0, total}};

        const auto chunk_size = static_cast<std::size_t>(std::max(1.0, std::round(options.max_clip_seconds * rate)));
        const auto context = static_cast<std::size_t>(std::max(1.0, std::round(options.boundary_search_seconds * rate)));
        const auto window = static_cast<std::size_t>(options.min_energy_window_samples);
        if (total <= chunk_size)
            return {{0, total}};

        std::vector<chunk_span> chunks;
        for (std::size_t start = 0; start < total;)
        {
            if (start + chunk_size >= total)
            {
                chunks.push_back({start, total});
                break;
            }
            const std::size_t search_start = std::max(start, start + chunk_size - context);
            const std::size_t search_end = std::min(start + chunk_size, total);
            std::size_t split = start + chunk_size;
            if (search_end > search_start)
            {
                // the window of least RMS energy, stepping a window at a time; a short segment splits in its middle
                if (search_end - search_start <= window)
                {
                    split = (search_start + search_end) / 2;
                }
                else
                {
                    double least = std::numeric_limits<double>::infinity();
                    split = search_start;
                    for (std::size_t i = 0; i < search_end - search_start - window; i += window)
                    {
                        double squares = 0.0;
                        for (std::size_t j = 0; j < window; ++j)
                        {
                            const float s = samples[search_start + i + j];
                            squares += static_cast<double>(s * s);
                        }
                        const double energy = std::sqrt(squares / static_cast<double>(window));
                        if (energy < least)
                        {
                            least = energy;
                            split = search_start + i;
                        }
                    }
                }
            }
            split = std::max(start + 1, std::min(split, total));
            chunks.push_back({start, split});
            start = split;
        }
        return chunks;
    }
}
