#include "io/safetensors.h"
#include "model/alignment.h"
#include "model/backend.h"
#include "model/model_impl.h"
#include "support/refdata.h"
#include "text/script.h"
#include "text/tokenizer.h"
#include "text/unicode.h"
#include "util/json.h"
#include "util/thread_pool.h"

#include <doctest.h>

#include <cstdlib>
#include <filesystem>
#include <format>
#include <map>
#include <tuple>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace test = cohear::test;

namespace
{
    const fs::path timestamps = test::timestamp_refdata_dir();
    const fs::path model_dir = test::model_dir();

    struct tokenizers
    {
        cohear::tokenizer text;
        cohear::tokenizer labels;
        std::int32_t blank = -1;
    };

    const tokenizers &shared_tokenizers()
    {
        static const tokenizers loaded = [] {
            tokenizers out;
            auto text = cohear::tokenizer::load(model_dir / "tokenizer.json");
            auto labels = cohear::tokenizer::load(model_dir / "alignment_tokenizer" / "tokenizer.json");
            REQUIRE(text);
            REQUIRE(labels);
            REQUIRE(text->encode_error() == "");
            REQUIRE(labels->encode_error() == "");
            out.text = std::move(*text);
            out.labels = std::move(*labels);
            out.blank = out.labels.find("\xE2\x96\x81").value_or(-1);
            return out;
        }();
        return loaded;
    }

    struct heads
    {
        cohear::model_config config;
        cohear::alignment_weights weights;
    };

    // the model's config and its word timestamp and word boundary heads
    const heads &shared_heads()
    {
        static const heads loaded = [] {
            auto config = cohear::load_config(model_dir);
            REQUIRE(config);
            auto file = cohear::safetensors::open(model_dir / "model.safetensors");
            REQUIRE(file);
            auto weights = cohear::load_alignment_weights(*file, *config);
            REQUIRE(weights);
            return heads{std::move(*config), std::move(*weights)};
        }();
        return loaded;
    }

    cohear::thread_pool &shared_pool()
    {
        static cohear::thread_pool pool(cohear::thread_pool::default_threads());
        return pool;
    }

    std::optional<cohear::json::value> load_json(const fs::path &path)
    {
        std::string why;
        auto value = cohear::json::parse_file(path, &why);
        if (!value)
            MESSAGE(std::format("{} not read ({}): run tools/reference/dump_alignment_cases.py", path.string(), why));
        return value;
    }

    std::vector<std::int32_t> ints(const cohear::json::value &array)
    {
        std::vector<std::int32_t> out;
        for (const auto &v : array.as_array())
            out.push_back(static_cast<std::int32_t>(v.as_int()));
        return out;
    }

    // a code point list, for failure messages about invisible characters
    std::string code_points(std::string_view text)
    {
        std::string out;
        for (const char32_t c : cohear::unicode::decode(text))
            out += std::format("{}U+{:04X}", out.empty() ? "" : " ", static_cast<std::uint32_t>(c));
        return out;
    }
}

TEST_SUITE("cohear.reference.alignment")
{
    TEST_CASE("normalizers, NFKC and case folding match the reference on every code point and random text")
    {
        const auto cases = load_json(timestamps / "normalizers.json");
        if (!cases)
            return;
        const tokenizers &t = shared_tokenizers();
        std::map<std::string, int> failures;
        int checked = 0;
        const auto check = [&](const cohear::json::value &entry) {
            const std::string &text = entry.find("text")->as_string();
            const std::u32string points = cohear::unicode::decode(text);
            const std::pair<const char *, std::string> results[] = {
                {"model", t.text.normalize(text)},
                {"alignment", t.labels.normalize(text)},
                {"nfkc", cohear::unicode::encode(cohear::unicode::nfkc(points))},
                {"casefold", cohear::unicode::encode(cohear::unicode::casefold(points))},
            };
            for (const auto &[name, got] : results)
            {
                const std::string &expected = entry.find(name)->as_string();
                if (got != expected && ++failures[name] <= 5)
                {
                    MESSAGE(std::format("{} of [{}]: [{}], expected [{}]", name, code_points(text), code_points(got),
                        code_points(expected)));
                }
            }
            ++checked;
        };
        for (const auto &entry : cases->find("code_points")->as_array())
            check(entry);
        for (const auto &entry : cases->find("strings")->as_array())
            check(entry);
        MESSAGE(std::format("{} texts checked", checked));
        for (const auto &[name, count] : failures)
            MESSAGE(std::format("{}: {} differ", name, count));
        CHECK(failures.empty());
    }

    TEST_CASE("words and their CTC labels match the processor's")
    {
        const auto texts = load_json(timestamps / "alignment_words.json");
        if (!texts)
            return;
        const tokenizers &t = shared_tokenizers();
        int failures = 0;
        for (const auto &entry : texts->as_array())
        {
            const std::string &text = entry.find("text")->as_string();
            const std::string code = test::text_of(entry.find("language"));
            const auto got = cohear::words_with_labels(t.text, t.labels, text, cohear::written_without_spaces(code, text),
                t.blank);
            const auto &expected = entry.find("words")->as_array();
            bool same = got.size() == expected.size();
            for (std::size_t i = 0; same && i < got.size(); ++i)
            {
                same = got[i].text == expected[i].as_array()[0].as_string() &&
                    got[i].labels == ints(expected[i].as_array()[1]);
            }
            if (!same && ++failures <= 10)
            {
                std::string words;
                for (const auto &w : got)
                    words += std::format("[{}]{} ", w.text, w.labels.size());
                std::string want;
                for (const auto &w : expected)
                    want += std::format("[{}]{} ", w.as_array()[0].as_string(), w.as_array()[1].as_array().size());
                MESSAGE(std::format("({}) [{}] {}\n  got  {}\n  want {}", code, text, code_points(text), words, want));
            }
        }
        MESSAGE(std::format("{} texts, {} differ", texts->as_array().size(), failures));
        CHECK(failures == 0);
    }

    TEST_CASE("forced alignment takes torchaudio's path")
    {
        const auto cases = load_json(timestamps / "aligner_cases.json");
        if (!cases)
            return;
        int failures = 0;
        for (const auto &c : cases->as_array())
        {
            const int frames = static_cast<int>(c.find("frames")->as_int());
            const int repeat = static_cast<int>(c.find("repeat")->as_int());
            const int classes = static_cast<int>(c.find("classes")->as_int());
            const auto blank = static_cast<std::int32_t>(c.find("blank")->as_int());
            std::vector<float> log_probs;
            for (const auto &v : c.find("log_probs")->as_array())
                log_probs.push_back(static_cast<float>(v.as_number()));
            const auto path = cohear::forced_align(log_probs.data(), frames, repeat, classes,
                ints(*c.find("labels")), blank);
            if (path != ints(*c.find("path")) && ++failures <= 5)
                MESSAGE(std::format("case of {} frames x{}, {} labels differs", frames, repeat,
                    c.find("labels")->as_array().size()));
        }
        CHECK(failures == 0);
    }

    TEST_CASE("too few frames leave the words untimed, with the processor's error")
    {
        const tokenizers &t = shared_tokenizers();
        const std::string text = "Appropriate use of blogs can empower students";
        const auto labelled =
            cohear::words_with_labels(t.text, t.labels, text, cohear::written_without_spaces("en", text), t.blank);
        std::vector<float> log_probs(2 * 14965, -9.6f);
        std::string error;
        const auto timed = cohear::time_words(labelled, log_probs.data(), 2, 14965, t.blank, 16, nullptr, {},
            error);
        CHECK(timed.empty());
        CHECK(error.starts_with("2 frames are too few for "));
        CHECK(error.ends_with(" adjacent repeats, even with each frame split in two."));
    }

    TEST_CASE("boundary placement matches _place_word_boundaries")
    {
        const auto cases = load_json(timestamps / "boundary_cases.json");
        if (!cases)
            return;
        int failures = 0;
        for (const auto &c : cases->as_array())
        {
            std::vector<double> starts;
            std::vector<double> ends;
            for (const auto &v : c.find("starts")->as_array())
                starts.push_back(v.as_number());
            for (const auto &v : c.find("ends")->as_array())
                ends.push_back(v.as_number());
            std::vector<std::pair<int, int>> anchors;
            for (const auto &pair : c.find("anchors")->as_array())
                anchors.emplace_back(static_cast<int>(pair.as_array()[0].as_int()),
                    static_cast<int>(pair.as_array()[1].as_int()));
            const cohear::boundary_placement placement{c.find("window")->as_number(), 0.05,
                static_cast<int>(c.find("min_duration")->as_int())};
            const auto placed = cohear::place_word_boundaries(starts, ends, anchors, placement);
            const cohear::json::value *expected = c.find("placed");
            bool same = placed.has_value() == !expected->is_null();
            for (std::size_t i = 0; same && placed && i < placed->size(); ++i)
            {
                const auto &want = expected->as_array()[i].as_array();
                same = (*placed)[i].first == want[0].as_int() && (*placed)[i].second == want[1].as_int();
            }
            if (!same && ++failures <= 5)
                MESSAGE(std::format("placement of {} words in {} frames differs", anchors.size(), starts.size()));
        }
        MESSAGE(std::format("{} placements, {} differ", cases->as_array().size(), failures));
        CHECK(failures == 0);
    }

    TEST_CASE("word times from the reference head logits match align_word_timestamps")
    {
        const tokenizers &t = shared_tokenizers();
        // the boundary head, to run on the encoder blocks of the full reference dumps
        const auto &[config, weights] = shared_heads();
        cohear::thread_pool &pool = shared_pool();
        const cohear::alignment_config &a = config.alignment;
        const cohear::alignment_timing timing{a.subsampling, 0.01,
            {static_cast<double>(a.window_frames), a.penalty, a.min_duration_frames}};

        int clips = 0;
        int own_clips = 0;
        std::map<std::string, std::pair<int, int>> results;  // variant -> words, differing
        double worst_logit = 0.0;
        for (const fs::path &clip : test::timestamp_clips())
        {
            const auto meta = cohear::json::parse_file(clip / "meta.json");
            // clips of one chunk have their heads' logits saved
            if (!meta || meta->find("alignment") == nullptr || !fs::exists(clip / "ctc_logits.npy"))
                continue;
            const cohear::json::value &alignment = *meta->find("alignment");
            const auto logits = test::read_npy(clip / "ctc_logits.npy");
            const auto boundary = test::read_npy(clip / "boundary_logits.npy");
            const auto mask = test::read_npy(clip / "feature_mask.npy");
            REQUIRE(logits);
            REQUIRE(boundary);
            REQUIRE(mask);
            const int feature_frames = test::valid_frames(*mask);
            const int head_frames = (feature_frames + 7) / 8;
            const int classes = static_cast<int>(logits->dim(1));
            std::vector<float> log_probs = logits->floats();
            log_probs.resize(static_cast<std::size_t>(head_frames) * static_cast<std::size_t>(classes));
            cohear::log_softmax_rows(pool, log_probs.data(), head_frames, classes);

            const std::string code = test::text_of(meta->find("language"));
            const std::string &text = alignment.find("text")->as_string();
            const auto labelled = cohear::words_with_labels(t.text, t.labels, text,
                cohear::written_without_spaces(code, text), t.blank);

            // the boundary head on the reference's encoder block and features, where the full dump has them
            std::vector<float> own;
            const fs::path full = test::refdata_dir() / clip.filename();
            const auto block = test::read_npy(full / std::format("layer_{:02}.npy", a.boundary_layer));
            const auto features = test::read_npy(full / "features.npy");
            if (clip.parent_path() == timestamps && block && features)
            {
                own = cohear::boundary_logits(pool, a, weights, block->floats().data(), config.encoder.hidden,
                    features->floats().data(), feature_frames, config.encoder.mels);
                const std::vector<float> reference = boundary->floats();
                for (std::size_t i = 0; i < own.size(); ++i)
                    worst_logit = std::max(worst_logit, static_cast<double>(std::abs(own[i] - reference[i])));
                ++own_clips;
            }

            const std::vector<float> reference_boundaries = boundary->floats();
            const std::tuple<const char *, const char *, const float *> variants[] = {
                {"80 ms", "ctc", nullptr},
                {"10 ms, reference boundary logits", "refined", reference_boundaries.data()},
                {"10 ms, own boundary head", "refined", own.empty() ? nullptr : own.data()},
            };
            ++clips;
            for (const auto &[name, key, boundaries] : variants)
            {
                if (std::string_view(name).ends_with("head") && boundaries == nullptr)
                    continue;
                std::string error;
                const auto timed = cohear::time_words(labelled, log_probs.data(), head_frames, classes,
                    t.blank, feature_frames, boundaries, timing, error);
                const auto &expected = alignment.find(key)->as_array();
                auto &[words, differ] = results[name];
                CHECK_MESSAGE(timed.size() == expected.size(), clip.filename().string());
                for (std::size_t i = 0; i < std::min(timed.size(), expected.size()); ++i)
                {
                    const auto &want = expected[i].as_array();
                    ++words;
                    const bool same = timed[i].text == want[0].as_string() &&
                        std::abs(timed[i].start - want[1].as_number()) < 1e-6 &&
                        std::abs(timed[i].end - want[2].as_number()) < 1e-6;
                    if (!same && ++differ <= 5)
                    {
                        MESSAGE(std::format("{}, {}: [{}] {:.2f}-{:.2f}, expected [{}] {:.2f}-{:.2f}", name,
                            clip.filename().string(), timed[i].text, timed[i].start, timed[i].end,
                            want[0].as_string(), want[1].as_number(), want[2].as_number()));
                    }
                }
            }
        }
        MESSAGE(std::format("{} clips; boundary head run on {}, largest logit difference {:.2e}", clips, own_clips,
            worst_logit));
        for (const auto &[name, counts] : results)
        {
            MESSAGE(std::format("{}: {} words, {} differ", name, counts.first, counts.second));
            CHECK(counts.second == 0);
        }
    }
}

TEST_SUITE("cohear.reference.alignment.model")
{
    TEST_CASE("the word boundary head on the backend matches PyTorch's logits")
    {
        // through the backend's own encoder, so the differences include the encoder's
        const bool cuda = test::on_cuda();
        const auto &[config, heads] = shared_heads();
        cohear::thread_pool &pool = shared_pool();
        auto file = cohear::safetensors::open(model_dir / "model.safetensors");
        REQUIRE(file);
        auto weights = cohear::load_weights(*file, config, cohear::weight_format::bf16);
        REQUIRE(weights);
        std::string error;
        auto engine = cuda ? cohear::make_cuda_backend(config, *weights, error)
                           : cohear::make_cpu_backend(config, *weights, pool);
        REQUIRE_MESSAGE(engine, error);
        const bool on_device = engine->load_alignment_heads(config.alignment, heads);
        CHECK(on_device == cuda);
        double worst = 0.0;
        int clips = 0;
        for (const auto &entry : fs::directory_iterator(timestamps))
        {
            const auto reference = test::read_npy(entry.path() / "boundary_logits.npy");
            const auto features = test::read_npy(entry.path() / "features.npy");
            const auto mask = test::read_npy(entry.path() / "feature_mask.npy");
            if (!reference || !features || !mask)
                continue;
            const int frames = test::valid_frames(*mask);
            const std::vector<float> f = features->floats();
            std::vector<float> rows;
            std::vector<float> logits;
            const cohear::layer_copy keep{config.alignment.boundary_layer, &rows};
            engine->encode(0, f.data(), frames, nullptr, on_device ? std::span<const cohear::layer_copy>{}
                : std::span(&keep, 1), on_device ? &logits : nullptr);
            if (!on_device)
            {
                logits = cohear::boundary_logits(pool, config.alignment, heads, rows.data(), config.encoder.hidden,
                    f.data(), frames, config.encoder.mels);
            }
            const std::vector<float> want = reference->floats();
            REQUIRE(logits.size() == want.size());
            for (std::size_t i = 0; i < want.size(); ++i)
                worst = std::max(worst, static_cast<double>(std::abs(logits[i] - want[i])));
            ++clips;
        }
        MESSAGE(std::format("{}: {} clips, largest boundary logit difference {:.2e}", cuda ? "cuda" : "cpu", clips,
            worst));
        CHECK(worst < 0.05);
    }

    TEST_CASE("word times from transcription match align_word_timestamps")
    {
        // COHEAR_TEST_DEVICE=cuda and COHEAR_TEST_PRECISION=int8 run the same comparison on the other paths
        const bool cuda = test::on_cuda();
        const bool int8 = test::with_int8();
        auto model = cohear::model::load(model_dir, {.device = cuda ? cohear::device::cuda : cohear::device::cpu,
            .precision = int8 ? cohear::precision::int8 : cohear::precision::bf16});
        REQUIRE(model);
        REQUIRE((*model)->info().word_timestamps_error == "");
        int clips = 0;
        int words = 0;
        int texts_differ = 0;
        int times_differ = 0;
        for (const fs::path &clip : test::timestamp_clips())
        {
            const auto meta = cohear::json::parse_file(clip / "meta.json");
            if (!meta || meta->find("alignment") == nullptr)
                continue;
            const auto wave = test::read_npy(clip / "waveform.npy");
            REQUIRE(wave);
            cohear::transcribe_options options;
            options.language = test::text_of(meta->find("language"));
            options.word_timestamps = true;
            const auto transcript = (*model)->transcribe(wave->floats(), options);
            REQUIRE(transcript);
            const auto &expected = meta->find("alignment")->find("refined")->as_array();
            const std::string name = clip.parent_path().filename().string() + "/" + clip.filename().string();
            ++clips;
            const std::string expected_error = test::text_of(meta->find("alignment")->find("refined_error"));
            CHECK_MESSAGE(transcript->alignment_error == expected_error, name);
            CHECK_MESSAGE(transcript->unaligned_words.empty(), name);
            if (transcript->words.size() != expected.size())
            {
                ++texts_differ;
                MESSAGE(std::format("{}: {} words, expected {}", name, transcript->words.size(), expected.size()));
                continue;
            }
            for (std::size_t i = 0; i < expected.size(); ++i)
            {
                const auto &want = expected[i].as_array();
                const cohear::word &got = transcript->words[i];
                ++words;
                if (got.text != want[0].as_string())
                {
                    ++texts_differ;
                    MESSAGE(std::format("{}: word [{}], expected [{}]", name, got.text, want[0].as_string()));
                }
                else if (std::abs(got.start - want[1].as_number()) > 1e-6 ||
                    std::abs(got.end - want[2].as_number()) > 1e-6)
                {
                    ++times_differ;
                    MESSAGE(std::format("{}: [{}] {:.2f}-{:.2f}, expected {:.2f}-{:.2f}", name, got.text, got.start,
                        got.end, want[1].as_number(), want[2].as_number()));
                }
            }
        }
        MESSAGE(std::format("{} clips, {} words: {} differ in text, {} in time", clips, words, texts_differ,
            times_differ));
        if (!cuda && !int8)
        {
            CHECK(texts_differ == 0);
            CHECK(times_differ == 0);
        }
    }
}
