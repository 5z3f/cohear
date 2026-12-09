#include "api.h"

#include "util/json.h"
#include "util/strings.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <charconv>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <system_error>

namespace cohear::server
{
    namespace
    {
        // a flat JSON object's fields as text: strings unescaped, numbers and true/false/null as text. nullopt when
        // the body is not such an object; an empty body is an empty object
        [[nodiscard]] std::optional<std::map<std::string, std::string>> flat_object(std::string_view body)
        {
            std::map<std::string, std::string> out;
            if (body.find_first_not_of(" \t\r\n") == std::string_view::npos)
                return out;
            const std::optional<json::value> parsed = json::parse(body);
            if (!parsed || !parsed->is_object())
                return std::nullopt;
            for (const auto &[key, v] : parsed->as_object())
            {
                switch (v.type())
                {
                case json::kind::string: out[key] = v.as_string(); break;
                case json::kind::boolean: out[key] = v.as_bool() ? "true" : "false"; break;
                case json::kind::null: out[key] = "null"; break;
                case json::kind::number:
                {
                    const double n = v.as_number();
                    const bool whole = n == std::floor(n) && std::abs(n) < 1e15;
                    out[key] = whole ? std::to_string(static_cast<long long>(n)) : std::format("{}", n);
                    break;
                }
                default: return std::nullopt;
                }
            }
            return out;
        }

        [[nodiscard]] const char *error_type(int status) noexcept
        {
            switch (status)
            {
            case 400: return "invalid_request";
            case 404: return "not_found";
            case 409: return "conflict";
            case 413: return "too_large";
            case 415: return "unsupported_media_type";
            case 503: return "unavailable";
            default: return "server_error";
            }
        }

        [[nodiscard]] response error_response(int status, std::string_view message)
        {
            response r;
            r.status = status;
            json::writer j;
            j.begin_object().begin_object("error").string("message", message).string("type", error_type(status))
                .end_object().end_object();
            r.body = j.str();
            return r;
        }

        [[nodiscard]] response error_response(const failure &f)
        {
            return error_response(f.status, f.message);
        }

        [[nodiscard]] response json_response(std::string body, int status = 200)
        {
            response r;
            r.status = status;
            r.body = std::move(body);
            return r;
        }

        [[nodiscard]] std::string lower(std::string_view text)
        {
            std::string out(text);
            std::ranges::transform(out, out.begin(), [](char c) {
                return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            });
            return out;
        }

        // "audio/wav; codecs=1" -> "audio/wav"
        [[nodiscard]] std::string media_type(std::string_view content_type)
        {
            const std::string_view type = content_type.substr(0, content_type.find(';'));
            std::string_view t = type;
            while (!t.empty() && t.back() == ' ')
                t.remove_suffix(1);
            return lower(t);
        }

        [[nodiscard]] bool is_wav_type(std::string_view type)
        {
            return type == "audio/wav" || type == "audio/x-wav" || type == "audio/wave" || type == "audio/vnd.wave";
        }

        [[nodiscard]] std::span<const std::uint8_t> as_bytes(std::string_view text)
        {
            return {reinterpret_cast<const std::uint8_t *>(text.data()), text.size()};
        }

        // little-endian float32, as every browser writes them
        [[nodiscard]] std::vector<float> floats_of(std::string_view body)
        {
            std::vector<float> samples(body.size() / sizeof(float));
            std::memcpy(samples.data(), body.data(), samples.size() * sizeof(float));
            return samples;
        }

        [[nodiscard]] outcome<std::vector<float>> decode_wav(std::string_view bytes)
        {
            auto clip = cohear::parse_wav(as_bytes(bytes));
            if (!clip)
                return std::unexpected(failure{400, "not a readable WAV file: " + clip.error().message});
            if (clip->sample_rate != cohear::sample_rate)
                return cohear::resample(clip->samples, clip->sample_rate, cohear::sample_rate);
            return std::move(clip->samples);
        }

        [[nodiscard]] outcome<transcript_mode> parse_mode(std::string_view text)
        {
            if (text.empty() || text == "verbatim")
                return transcript_mode::verbatim;
            if (text == "clean")
                return transcript_mode::clean;
            return std::unexpected(failure{400, "mode is \"verbatim\" or \"clean\""});
        }

        // empty (detect) or one of the model's languages
        [[nodiscard]] outcome<std::string> check_language(const engine &e, std::string language)
        {
            if (language.empty() || language == "auto")
                return std::string();
            const engine_status status = e.status();
            if (status.model && !std::ranges::contains(status.model->languages, language))
            {
                std::string supported;
                for (const std::string &l : status.model->languages)
                    supported += (supported.empty() ? "" : " ") + l;
                return std::unexpected(failure{400, "unsupported language \"" + language + "\" (supported: " +
                                                        supported + ")"});
            }
            return language;
        }

        void write_model_info(json::writer &j, std::string_view key, const model_info &m)
        {
            j.begin_object(key)
                .string("name", m.name)
                .string("device", device_name(m.device))
                .string("precision", precision_name(m.precision))
                .string("backend", m.backend)
                .integer("encoder_layers", m.encoder_layers)
                .integer("encoder_hidden", m.encoder_hidden)
                .integer("decoder_layers", m.decoder_layers)
                .number("load_seconds", m.load_seconds, 2)
                .integer("gpu_memory_bytes", static_cast<long long>(m.device_memory))
                .integer("gpu_memory_peak_bytes", static_cast<long long>(m.device_memory_peak));
            j.begin_array("languages");
            for (const std::string &l : m.languages)
                j.string({}, l);
            j.end_array().end_object();
        }

        void write_load_request(json::writer &j, std::string_view key, const load_request &l)
        {
            j.begin_object(key)
                .string("name", l.name)
                .string("device", device_name(l.device))
                .string("precision", precision_name(l.precision))
                .end_object();
        }

        void write_status(json::writer &j, const engine_status &s)
        {
            j.string("status", state_name(s.state));
            if (s.model)
                write_model_info(j, "model", *s.model);
            else
                j.null("model");
            if (s.loading)
                write_load_request(j, "loading", *s.loading);
            else
                j.null("loading");
            j.string_or_null("load_error", s.load_error);
        }

        [[nodiscard]] std::string transcription_json(const transcription &t, std::string_view language,
            transcript_mode mode, bool tokens, bool timestamps)
        {
            json::writer j;
            j.begin_object()
                .string("text", t.transcript.text)
                .string_or_null("language", language)
                .string("mode", mode == transcript_mode::clean ? "clean" : "verbatim")
                .number("duration", t.audio_seconds)
                .integer("chunks", t.transcript.chunks);
            if (tokens)
            {
                j.begin_array("tokens");
                for (const std::int32_t id : t.transcript.tokens)
                    j.integer({}, id);
                j.end_array();
            }
            if (timestamps)
            {
                j.begin_array("words");
                for (const cohear::word &w : t.transcript.words)
                    j.begin_object().string("text", w.text).number("start", w.start, 2).number("end", w.end, 2).end_object();
                j.end_array();
                j.begin_array("unaligned_words");
                for (const cohear::unaligned_word &w : t.transcript.unaligned_words)
                    j.begin_object().string("text", w.text).integer("index", w.index).end_object();
                j.end_array();
                j.string_or_null("alignment_error", t.transcript.alignment_error);
            }
            j.begin_object("timing")
                .number("queue_seconds", t.wait_seconds, 4)
                .number("processing_seconds", t.processing_seconds, 4)
                .number("speed", t.processing_seconds > 0.0 ? t.audio_seconds / t.processing_seconds : 0.0, 2)
                .end_object();
            j.begin_object("model")
                .string("name", t.model)
                .string("device", device_name(t.device))
                .string("precision", precision_name(t.precision))
                .end_object();
            j.end_object();
            return j.str();
        }

        [[nodiscard]] std::string stream_json(const stream_view &v)
        {
            json::writer j;
            j.begin_object()
                .string("id", v.id)
                .string("text", v.text)
                .string("final", v.final_text)
                .string("stable", v.stable)
                .string("tentative", v.tentative)
                .boolean("done", v.done)
                .boolean("closed", v.closed)
                .string_or_null("error", v.error)
                .number("received_seconds", v.received_seconds, 2)
                .number("lag_seconds", v.lag_seconds, 2)
                .integer("passes", v.passes)
                .number("last_pass_seconds", v.last_pass_seconds, 4)
                .end_object();
            return j.str();
        }

        // the WAV files in a directory, sorted
        [[nodiscard]] std::vector<std::pair<std::string, std::uintmax_t>> list_wavs(const std::filesystem::path &dir)
        {
            std::vector<std::pair<std::string, std::uintmax_t>> out;
            if (dir.empty())
                return out;
            std::error_code error;
            for (const auto &entry : std::filesystem::directory_iterator(dir, error))
            {
                if (entry.is_regular_file(error) && lower(entry.path().extension().string()) == ".wav")
                    out.emplace_back(entry.path().filename().string(), entry.file_size(error));
            }
            std::ranges::sort(out);
            return out;
        }

        [[nodiscard]] const char *content_type_of(const std::filesystem::path &file)
        {
            const std::string extension = lower(file.extension().string());
            if (extension == ".html")
                return "text/html; charset=utf-8";
            if (extension == ".css")
                return "text/css; charset=utf-8";
            if (extension == ".js")
                return "text/javascript; charset=utf-8";
            if (extension == ".svg")
                return "image/svg+xml";
            if (extension == ".png")
                return "image/png";
            if (extension == ".ico")
                return "image/x-icon";
            return "application/octet-stream";
        }

        // "/v1/streams/abc/audio" against "/v1/streams/" + id + "/audio"
        [[nodiscard]] std::optional<std::string> match_id(std::string_view path, std::string_view prefix,
            std::string_view suffix)
        {
            if (!path.starts_with(prefix) || !path.ends_with(suffix) || path.size() <= prefix.size() + suffix.size())
                return std::nullopt;
            const std::string_view id = path.substr(prefix.size(), path.size() - prefix.size() - suffix.size());
            if (id.find('/') != std::string_view::npos)
                return std::nullopt;
            return std::string(id);
        }
    }

    api::api(engine &e, metrics &m, api_options options) : engine_(e), metrics_(m), options_(std::move(options)) {}

    response api::handle(const request &r)
    {
        const std::string &path = r.path;
        const bool get = r.method == "GET";
        const bool post = r.method == "POST";

        // the web page: files directly in the web directory, matched against its listing so no path from the
        // request reaches the file system
        if (get && !path.starts_with("/v1/") && !options_.web_dir.empty())
        {
            const std::string name = path == "/" ? "index.html" : percent_decode(std::string_view(path).substr(1));
            std::error_code error;
            for (const auto &entry : std::filesystem::directory_iterator(options_.web_dir, error))
            {
                if (!entry.is_regular_file(error) || entry.path().filename().string() != name)
                    continue;
                std::ifstream file(entry.path(), std::ios::binary);
                if (!file)
                    break;
                response out;
                out.type = content_type_of(entry.path());
                out.body.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
                return out;
            }
            if (path == "/")
            {
                return error_response(404, "no index.html in " + options_.web_dir.string() + " (see --web)");
            }
        }

        if (get && path == "/v1/health")
        {
            json::writer j;
            j.begin_object();
            write_status(j, engine_.status());
            j.end_object();
            return json_response(j.str());
        }

        if (get && path == "/v1/models")
        {
            const engine_status status = engine_.status();
            json::writer j;
            j.begin_object();
            j.begin_array("models");
            for (const model_entry &m : engine_.models())
            {
                j.begin_object()
                    .string("name", m.name)
                    .integer("bytes", static_cast<long long>(m.bytes))
                    .boolean("loaded", status.model && status.model->name == m.name)
                    .end_object();
            }
            j.end_array();
            write_status(j, status);
            j.end_object();
            return json_response(j.str());
        }

        if (post && path == "/v1/models/load")
        {
            const auto body = flat_object(r.body);
            if (!body)
                return error_response(400, "the body is a JSON object: {\"model\": ..., \"device\": ..., \"precision\": ...}");
            const auto field = [&](const char *name) {
                const auto it = body->find(name);
                return it == body->end() ? std::string() : it->second;
            };
            load_request request;
            request.name = field("model");
            if (request.name.empty())
                return error_response(400, "\"model\" names a model from GET /v1/models");
            const std::string device = field("device");
            if (device == "cuda")
                request.device = device::cuda;
            else if (!device.empty() && device != "cpu")
                return error_response(400, "device is \"cpu\" or \"cuda\"");
            const std::string precision = field("precision");
            if (precision == "int8")
                request.precision = precision::int8;
            else if (!precision.empty() && precision != "bf16")
                return error_response(400, "precision is \"bf16\" or \"int8\"");
            if (auto started = engine_.load(request); !started)
                return error_response(started.error());
            json::writer j;
            j.begin_object();
            write_status(j, engine_.status());
            j.end_object();
            return json_response(j.str(), 202);
        }

        if (post && path == "/v1/transcriptions")
        {
            auto language = check_language(engine_, r.param("language"));
            if (!language)
                return error_response(language.error());
            const auto mode = parse_mode(r.param("mode"));
            if (!mode)
                return error_response(mode.error());
            const std::string format = r.param("format");
            if (!format.empty() && format != "json" && format != "srt" && format != "vtt")
                return error_response(400, "format is \"json\", \"srt\" or \"vtt\"");
            const bool subtitles = format == "srt" || format == "vtt";
            const std::string timestamps = r.param("timestamps");
            if (!timestamps.empty() && timestamps != "0" && timestamps != "1")
                return error_response(400, "timestamps is 0 or 1");
            const std::string type = media_type(r.header("content-type"));
            outcome<std::vector<float>> samples = std::vector<float>{};
            if (type == "application/octet-stream")
            {
                const std::string rate_text = r.param("sample_rate");
                const std::optional<int> in_rate = rate_text.empty() ? cohear::sample_rate : parse_int(rate_text);
                if (!in_rate || *in_rate < 8000 || *in_rate > 192000)
                    return error_response(400, "sample_rate is between 8000 and 192000");
                if (r.body.size() % sizeof(float) != 0)
                    return error_response(400, "raw audio is little-endian float32: the body length is a multiple of 4");
                std::vector<float> raw = floats_of(r.body);
                samples = *in_rate == cohear::sample_rate ? std::move(raw)
                                                              : cohear::resample(raw, *in_rate, cohear::sample_rate);
            }
            else if (is_wav_type(type) || type.empty())
                samples = decode_wav(r.body);
            else
                return error_response(415, "send audio/wav, or application/octet-stream with float32 samples");
            if (!samples)
                return error_response(samples.error());
            const bool words = subtitles || timestamps == "1";
            auto result = engine_.transcribe(std::move(*samples),
                {.language = *language, .mode = *mode, .word_timestamps = words});
            if (!result)
                return error_response(result.error());
            if (subtitles)
            {
                response out;
                out.type = format == "srt" ? "application/x-subrip; charset=utf-8" : "text/vtt; charset=utf-8";
                out.body = cohear::subtitles(result->transcript,
                    format == "srt" ? cohear::subtitle_format::srt : cohear::subtitle_format::vtt);
                return out;
            }
            return json_response(transcription_json(*result, *language, *mode, r.param("tokens") == "1", words));
        }

        if (post && path == "/v1/streams")
        {
            const auto body = flat_object(r.body);
            if (!body)
                return error_response(400, "the body is a JSON object: {\"language\": ..., \"mode\": ..., \"sample_rate\": ...}");
            const auto field = [&](const char *name) {
                const auto it = body->find(name);
                return it == body->end() || it->second == "null" ? std::string() : it->second;
            };
            stream_options options;
            auto language = check_language(engine_, field("language"));
            if (!language)
                return error_response(language.error());
            options.language = *language;
            const auto mode = parse_mode(field("mode"));
            if (!mode)
                return error_response(mode.error());
            options.mode = *mode;
            if (const std::string rate = field("sample_rate"); !rate.empty())
            {
                const std::optional<int> value = parse_int(rate);
                if (!value || *value < 8000 || *value > 192000)
                    return error_response(400, "sample_rate is between 8000 and 192000");
                options.sample_rate = *value;
            }
            auto opened = engine_.open_stream(options);
            if (!opened)
                return error_response(opened.error());
            response out = json_response(stream_json(*opened), 201);
            out.headers.emplace_back("Location", "/v1/streams/" + opened->id);
            return out;
        }

        if (const auto id = match_id(path, "/v1/streams/", "/audio"))
        {
            if (!post)
                return error_response(405, "POST float32 samples here");
            if (r.body.size() % sizeof(float) != 0)
                return error_response(400, "audio is little-endian float32: the body length is a multiple of 4");
            const std::vector<float> samples = floats_of(r.body);
            auto view = engine_.push(*id, samples, r.param("end") == "1");
            if (!view)
                return error_response(view.error());
            return json_response(stream_json(*view));
        }

        if (const auto id = match_id(path, "/v1/streams/", ""))
        {
            if (get)
            {
                auto view = engine_.stream(*id);
                if (!view)
                    return error_response(view.error());
                return json_response(stream_json(*view));
            }
            if (r.method == "DELETE")
            {
                if (!engine_.close_stream(*id))
                    return error_response(404, "no stream " + *id);
                response out;
                out.status = 204;
                return out;
            }
            return error_response(405, "GET or DELETE a stream");
        }

        if (get && path == "/v1/metrics")
        {
            return json_response(metrics_.json(engine_.read_gauges()));
        }

        if (get && path == "/v1/samples")
        {
            json::writer j;
            j.begin_object().begin_array("samples");
            for (const auto &[name, bytes] : list_wavs(options_.samples_dir))
                j.begin_object().string("name", name).integer("bytes", static_cast<long long>(bytes)).end_object();
            j.end_array().end_object();
            return json_response(j.str());
        }

        if (const auto name = match_id(path, "/v1/samples/", ""); get && name)
        {
            // only names from the listing, so no path reaches outside the directory
            const std::string decoded = percent_decode(*name);
            const auto wavs = list_wavs(options_.samples_dir);
            if (!std::ranges::contains(wavs, decoded, &std::pair<std::string, std::uintmax_t>::first))
                return error_response(404, "no sample " + decoded);
            std::ifstream file(options_.samples_dir / decoded, std::ios::binary);
            if (!file)
                return error_response(404, "no sample " + decoded);
            response out;
            out.type = "audio/wav";
            out.body.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
            return out;
        }

        return error_response(404, "no route " + r.method + " " + path);
    }
}
