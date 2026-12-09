// cohear_server: an HTTP API for transcription with a small web page on top. See README.md next to this file
//
//     cohear_server [--models models] [--model cohere-transcribe-2.0-nano] [--cuda] [--int8] [--port 8080]

#include "api.h"
#include "engine.h"
#include "http.h"
#include "metrics.h"
#include "util/strings.h"

#include <cstdint>
#include <cstdio>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>

#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace
{
    constexpr const char *usage =
        "usage: cohear_server [options]\n"
        "  --models <dir>     directory of model directories (default: models)\n"
        "  --model <name>     model to load at start: a directory name under --models, or a path\n"
        "                     (default: cohere-transcribe-2.0-nano if present, else the first one)\n"
        "  --cuda             load it on the GPU\n"
        "  --int8             load it with 8-bit weights\n"
        "  --threads <n>      CPU threads (default: one per physical core)\n"
        "  --host <address>   IPv4 or IPv6 address to listen on (default: 127.0.0.1 and ::1, this machine only)\n"
        "  --port <n>         port (default: 8080)\n"
        "  --samples <dir>    WAV files the page offers (default: the model's tests/audio)\n"
        "  --web <dir>        the web page's files (default: web/ next to the executable)\n"
        "  --max-streams <n>  open streams at most (default: 16)\n";

    // the directory of this executable, empty when unknown
    [[nodiscard]] std::filesystem::path executable_dir()
    {
#ifdef _WIN32
        wchar_t path[MAX_PATH * 4];
        const DWORD n = GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)));
        if (n == 0 || n >= std::size(path))
            return {};
        return std::filesystem::path(path).parent_path();
#elif defined(__APPLE__)
        char path[4096];
        std::uint32_t size = sizeof path;
        if (_NSGetExecutablePath(path, &size) != 0)
            return {};
        std::error_code error;
        return std::filesystem::weakly_canonical(path, error).parent_path();
#else
        std::error_code error;
        return std::filesystem::read_symlink("/proc/self/exe", error).parent_path();
#endif
    }
}

int main(int argc, char **argv)
{
    namespace srv = cohear::server;
    srv::engine_options engine_options;
    srv::listen_options listen;
    srv::load_request initial;
    std::filesystem::path samples;
    std::filesystem::path web;
    bool cuda = false;
    bool int8 = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        const bool has_value = i + 1 < argc;
        // the next argument as a number, when it is one
        // (a plain int and flag: GCC's -Wmaybe-uninitialized misreads *optional at -O3)
        const std::optional<int> parsed = has_value ? cohear::parse_int(argv[i + 1]) : std::nullopt;
        const bool is_number = parsed.has_value();
        const int number = parsed.value_or(0);
        if (arg == "--cuda")
            cuda = true;
        else if (arg == "--int8")
            int8 = true;
        else if (arg == "--models" && has_value)
            engine_options.models_dir = argv[++i];
        else if (arg == "--model" && has_value)
            initial.name = argv[++i];
        else if (arg == "--samples" && has_value)
            samples = argv[++i];
        else if (arg == "--web" && has_value)
            web = argv[++i];
        else if (arg == "--host" && has_value)
            listen.host = argv[++i];
        else if (arg == "--port" && is_number)
        {
            listen.port = number;
            ++i;
        }
        else if (arg == "--threads" && is_number)
        {
            engine_options.threads = number;
            ++i;
        }
        else if (arg == "--max-streams" && is_number && number > 0)
        {
            engine_options.max_streams = static_cast<std::size_t>(number);
            ++i;
        }
        else
        {
            std::fputs(usage, stderr);
            return arg == "--help" || arg == "-h" ? 0 : 2;
        }
    }

    // --model as a path: its parent is the models directory
    if (initial.name.find_first_of("/\\") != std::string::npos)
    {
        const std::filesystem::path path = std::filesystem::path(initial.name).lexically_normal();
        const std::filesystem::path dir = path.has_filename() ? path : path.parent_path();
        engine_options.models_dir = dir.parent_path().empty() ? "." : dir.parent_path();
        initial.name = dir.filename().string();
    }
    initial.device = cuda ? cohear::device::cuda : cohear::device::cpu;
    initial.precision = int8 ? cohear::precision::int8 : cohear::precision::bf16;

    srv::metrics metrics;
    srv::engine engine(engine_options, metrics);
    const std::vector<srv::model_entry> models = engine.models();
    if (models.empty())
        std::fprintf(stderr, "no models in %s: the server runs, but has nothing to load\n",
            engine_options.models_dir.string().c_str());
    if (initial.name.empty() && !models.empty())
    {
        initial.name = models.front().name;
        for (const srv::model_entry &m : models)
        {
            if (m.name == "cohere-transcribe-2.0-nano")
                initial.name = m.name;
        }
    }
    if (samples.empty() && !initial.name.empty())
        samples = engine_options.models_dir / initial.name / "tests" / "audio";
    if (!initial.name.empty())
    {
        if (auto started = engine.load(initial); !started)
        {
            std::fprintf(stderr, "%s\n", started.error().message.c_str());
            return 1;
        }
        std::printf("loading %s (%s, %s)\n", initial.name.c_str(), srv::device_name(initial.device),
            srv::precision_name(initial.precision));
    }

    if (web.empty())
        web = executable_dir() / "web";
    if (!std::filesystem::exists(web / "index.html"))
        std::fprintf(stderr, "no index.html in %s: the API works, the page does not (see --web)\n", web.string().c_str());

    srv::api api(engine, metrics, {.web_dir = web, .samples_dir = samples});
    std::printf("listening on http://%s:%d\n", listen.host.c_str(), listen.port);
    std::fflush(stdout);
    std::string error;
    if (!srv::serve(listen, [&](const srv::request &r) { return api.handle(r); }, error))
    {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    return 0;
}
