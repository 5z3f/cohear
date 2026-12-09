#pragma once

#include <cstdlib>
#include <filesystem>

namespace cohear::test
{
    // the model and its reference dumps: the build's defaults, or COHEAR_TEST_MODEL and COHEAR_TEST_REFDATA
    // (e.g. models/cohere-transcribe-2.0 and refdata-2b for the 2B model)
    [[nodiscard]] inline std::filesystem::path path_from_env(const char *name, const char *fallback)
    {
        const char *value = std::getenv(name);
        return value != nullptr && value[0] != 0 ? std::filesystem::path(value) : std::filesystem::path(fallback);
    }

    [[nodiscard]] inline std::filesystem::path refdata_dir()
    {
        return path_from_env("COHEAR_TEST_REFDATA", COHEAR_REFDATA_DIR);
    }

    // word timestamp references (tools/reference/dump_reference.py --timestamps, dump_alignment_cases.py); with
    // detected languages in the same path with "-auto" appended
    [[nodiscard]] inline std::filesystem::path timestamp_refdata_dir()
    {
        return path_from_env("COHEAR_TEST_TIMESTAMP_REFDATA", COHEAR_TIMESTAMP_REFDATA_DIR);
    }

    [[nodiscard]] inline std::filesystem::path model_dir()
    {
        return path_from_env("COHEAR_TEST_MODEL", COHEAR_MODEL_DIR);
    }
}
