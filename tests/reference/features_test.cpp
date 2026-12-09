#include "audio/features.h"
#include "io/wav.h"
#include "support/npy.h"
#include "support/paths.h"
#include "util/json.h"

#include <doctest.h>

#include <algorithm>
#include <filesystem>
#include <format>

namespace fs = std::filesystem;
namespace test = cohear::test;

namespace
{
    const fs::path refdata = test::refdata_dir();
    const fs::path model_dir = test::model_dir();

    std::vector<fs::path> clip_dirs()
    {
        std::vector<fs::path> out;
        if (fs::is_directory(refdata))
        {
            for (const auto &entry : fs::directory_iterator(refdata))
            {
                if (fs::exists(entry.path() / "meta.json"))
                    out.push_back(entry.path());
            }
        }
        std::ranges::sort(out);
        return out;
    }
}

TEST_SUITE("cohear.reference.features")
{
    TEST_CASE("the dither noise is torch.randn seeded with the sample count")
    {
        int checked = 0;
        for (const fs::path &dir : clip_dirs())
        {
            const auto noise = test::read_npy(dir / "dither_noise.npy");
            if (!noise)
                continue;
            CAPTURE(dir.filename().string());
            std::vector<float> ours(noise->values.size());
            cohear::torch_randn(ours.size(), ours);
            const test::difference d = test::compare(ours.data(), *noise, ours.size());
            // Sleef's float log and sincos against correctly rounded ones: a few ulp
            CHECK(d.max_abs < 1e-5);
            ++checked;
        }
        CHECK(checked > 0);
    }

    TEST_CASE("WAV samples read as soundfile reads them")
    {
        int checked = 0;
        for (const fs::path &dir : clip_dirs())
        {
            const auto meta = cohear::json::parse_file(dir / "meta.json");
            REQUIRE(meta);
            const fs::path wav = model_dir / "tests" / "audio" / meta->find("clip")->as_string();
            if (!fs::exists(wav))
                continue;
            CAPTURE(wav.string());
            const auto audio = cohear::read_wav(wav);
            REQUIRE(audio);
            const auto expected = test::read_npy(dir / "waveform.npy");
            REQUIRE(expected);
            REQUIRE(audio->samples.size() == expected->values.size());
            CHECK(test::compare(audio->samples.data(), *expected, audio->samples.size()).max_abs == 0.0);
            ++checked;
        }
        CHECK(checked > 0);
    }

    TEST_CASE("log-mel features match the transformers feature extractor")
    {
        const cohear::feature_extractor extractor({});
        int checked = 0;
        double worst_norm = 0.0;
        double worst_abs = 0.0;
        for (const fs::path &dir : clip_dirs())
        {
            CAPTURE(dir.filename().string());
            // chunked audio's features are per chunk, padded into one batch
            const auto meta = cohear::json::parse_file(dir / "meta.json");
            REQUIRE(meta);
            if (meta->find("chunks")->as_array().size() > 1)
                continue;
            const auto wave = test::read_npy(dir / "waveform.npy");
            const auto expected = test::read_npy(dir / "features.npy");
            REQUIRE(wave);
            REQUIRE(expected);
            const std::vector<float> samples = wave->floats();
            const cohear::features f = extractor.compute(samples, true);
            REQUIRE(f.frames == expected->dim(0));
            REQUIRE(f.n_mels == expected->dim(1));
            const test::difference d = test::compare(f.data.data(), *expected, f.data.size());
            worst_norm = std::max(worst_norm, d.norm_rel);
            worst_abs = std::max(worst_abs, d.max_abs);
            CHECK(d.norm_rel < 1e-5);
            CHECK(d.max_abs < 1e-3);
            ++checked;
        }
        MESSAGE(std::format("{} clips, worst relative norm {:.3g}, worst absolute {:.3g}", checked, worst_norm, worst_abs));
        CHECK(checked > 0);
    }
}
