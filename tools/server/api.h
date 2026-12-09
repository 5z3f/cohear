#pragma once

#include "engine.h"
#include "http.h"
#include "metrics.h"

#include <filesystem>

// the HTTP API over the engine; README.md next to this file documents it
namespace cohear::server
{
    struct api_options
    {
        // the web page's files (index.html, style.css, app.js), read from disk on every request; empty for none
        std::filesystem::path web_dir;
        // WAV files offered by /v1/samples (the bundled test clips); empty for none
        std::filesystem::path samples_dir;
    };

    class api
    {
    public:
        api(engine &e, metrics &m, api_options options);

        [[nodiscard]] response handle(const request &r);

    private:
        engine &engine_;
        metrics &metrics_;
        api_options options_;
    };
}
