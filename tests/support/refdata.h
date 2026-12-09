#pragma once

#include "support/npy.h"
#include "support/paths.h"
#include "util/json.h"

#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

// what the reference tests read out of the dumps, and which backend they run
namespace cohear::test
{
    // COHEAR_TEST_DEVICE=cuda and COHEAR_TEST_PRECISION=int8 run the checks on the other paths
    [[nodiscard]] inline bool on_cuda()
    {
        const char *device = std::getenv("COHEAR_TEST_DEVICE");
        return device != nullptr && std::string_view(device) == "cuda";
    }

    [[nodiscard]] inline bool with_int8()
    {
        const char *precision = std::getenv("COHEAR_TEST_PRECISION");
        return precision != nullptr && std::string_view(precision) == "int8";
    }

    // a member's string, or empty when it is missing or something else (a language of null: detected)
    [[nodiscard]] inline std::string text_of(const json::value *value)
    {
        return value != nullptr && value->is_string() ? value->as_string() : std::string();
    }

    // the spectrogram frames a feature mask marks valid
    [[nodiscard]] inline int valid_frames(const array &mask)
    {
        int frames = 0;
        for (const double v : mask.values)
            frames += v != 0.0 ? 1 : 0;
        return frames;
    }

    // the clips of the timestamp reference data, then those of its language-detected twin (<dir>-auto)
    [[nodiscard]] inline std::vector<std::filesystem::path> timestamp_clips()
    {
        std::vector<std::filesystem::path> out;
        const std::filesystem::path root = timestamp_refdata_dir();
        for (const std::filesystem::path &dir : {root, std::filesystem::path(root.string() + "-auto")})
        {
            if (!std::filesystem::is_directory(dir))
                continue;
            for (const auto &entry : std::filesystem::directory_iterator(dir))
                out.push_back(entry.path());
        }
        return out;
    }
}
