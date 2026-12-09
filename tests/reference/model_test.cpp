#include "model/model_impl.h"
#include "support/refdata.h"
#include "util/json.h"

#include <doctest.h>

#include <cstdlib>
#include <filesystem>
#include <format>
#include <map>

namespace fs = std::filesystem;
namespace test = cohear::test;

namespace
{
    const fs::path refdata = test::refdata_dir();
    const fs::path model_dir = test::model_dir();

    cohear::model &shared_model()
    {
        static std::unique_ptr<cohear::model> model = [] {
            // COHEAR_TEST_DEVICE=cuda runs the same checks on the GPU backend
            const bool cuda = test::on_cuda();
            auto loaded = cohear::model::load(model_dir,
                {.device = cuda ? cohear::device::cuda : cohear::device::cpu});
            if (!loaded)
            {
                FAIL(loaded.error().message);
                return std::unique_ptr<cohear::model>{};
            }
            return std::move(*loaded);
        }();
        return *model;
    }

    struct clip
    {
        fs::path dir;
        cohear::json::value meta;
    };

    std::vector<clip> clips()
    {
        std::vector<clip> out;
        if (!fs::is_directory(refdata))
            return out;
        for (const auto &entry : fs::directory_iterator(refdata))
        {
            if (auto meta = cohear::json::parse_file(entry.path() / "meta.json"))
                out.push_back({entry.path(), std::move(*meta)});
        }
        std::ranges::sort(out, {}, &clip::dir);
        return out;
    }

    std::vector<std::int32_t> ids(const cohear::json::value &array)
    {
        std::vector<std::int32_t> out;
        for (const auto &v : array.as_array())
            out.push_back(static_cast<std::int32_t>(v.as_int()));
        return out;
    }

    std::vector<float> samples_of(const fs::path &dir)
    {
        const auto wave = test::read_npy(dir / "waveform.npy");
        REQUIRE(wave);
        return wave->floats();
    }
}

TEST_SUITE("cohear.reference.model")
{
    TEST_CASE("the prompt is the one transformers builds")
    {
        auto &state = shared_model().internals();
        for (const clip &c : clips())
        {
            const cohear::json::value *language = c.meta.find("language");
            const std::string code = test::text_of(language);
            const auto prompt = state.prompt(code, cohear::transcript_mode::verbatim);
            REQUIRE(prompt);
            CHECK(*prompt == ids(*c.meta.find("prompt_ids")));
        }
    }

    TEST_CASE("every stage matches the reference's tensors")
    {
        auto &state = shared_model().internals();
        int checked = 0;
        for (const clip &c : clips())
        {
            if (!fs::exists(c.dir / "layer_00.npy"))
                continue;
            CAPTURE(c.dir.filename().string());
            std::map<std::string, test::difference> worst;
            int step = 0;
            std::optional<test::array> logits;
            const cohear::tensor_probe probe = [&](std::string_view name, const float *data, int rows, int cols) {
                std::string file(name);
                if (name == "logits")
                {
                    if (!logits)
                        logits = test::read_npy(c.dir / "logits.npy");
                    if (!logits || step >= logits->dim(0))
                        return;
                    test::array row;
                    row.values.assign(logits->values.begin() + static_cast<std::ptrdiff_t>(step) * cols,
                        logits->values.begin() + static_cast<std::ptrdiff_t>(step + 1) * cols);
                    const test::difference d = test::compare(data, row, static_cast<std::size_t>(cols));
                    test::difference &w = worst["logits"];
                    w.max_abs = std::max(w.max_abs, d.max_abs);
                    w.norm_rel = std::max(w.norm_rel, d.norm_rel);
                    ++step;
                    return;
                }
                const auto expected = test::read_npy(c.dir / (file + ".npy"));
                if (!expected)
                    return;
                // the reference keeps the padding frame of the features; ours has the same row count
                const auto count = static_cast<std::size_t>(std::min<std::int64_t>(rows, expected->dim(0))) * cols;
                REQUIRE(expected->dim(1) == cols);
                worst[file] = test::compare(data, *expected, count);
            };
            const auto prompt = ids(*c.meta.find("prompt_ids"));
            const auto generated = state.transcribe_chunk(samples_of(c.dir), prompt, true, &probe);

            std::string table;
            for (const auto &[name, d] : worst)
                table += std::format("\n  {:<12} max abs {:9.3g}   rel norm {:9.3g}", name, d.max_abs, d.norm_rel);
            MESSAGE(c.dir.filename().string() << table);
            for (const auto &[name, d] : worst)
            {
                CAPTURE(name);
                CHECK(d.norm_rel < 1e-3);
            }
            std::vector<std::int32_t> expected = ids(*c.meta.find("generated_ids"));
            if (!expected.empty() && expected.back() == 3)
                expected.pop_back();
            CHECK(generated == expected);
            ++checked;
        }
        CHECK(checked > 0);
    }

    TEST_CASE("every clip's tokens and text are the reference's")
    {
        auto &model = shared_model();
        int checked = 0;
        int matched = 0;
        for (const clip &c : clips())
        {
            CAPTURE(c.dir.filename().string());
            const cohear::json::value *language = c.meta.find("language");
            cohear::transcribe_options options;
            options.language = test::text_of(language);
            const auto transcript = model.transcribe(samples_of(c.dir), options);
            REQUIRE(transcript);
            std::vector<std::int32_t> expected = ids(*c.meta.find("generated_ids"));
            if (!expected.empty() && expected.back() == 3)
                expected.pop_back();
            CHECK(transcript->tokens == expected);
            CHECK(transcript->text == c.meta.find("text")->as_string());
            matched += transcript->tokens == expected ? 1 : 0;
            ++checked;
        }
        MESSAGE(std::format("{} of {} clips token-identical", matched, checked));
        CHECK(checked > 0);
    }
}
