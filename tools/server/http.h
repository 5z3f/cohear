#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// a small HTTP/1.1 server: one thread per connection, one request per connection (Connection: close), the whole
// body read before the handler runs
namespace cohear::server
{
    struct request
    {
        std::string method;
        // without the query: "/v1/streams/3/audio"
        std::string path;
        std::string query;
        // names in lower case
        std::vector<std::pair<std::string, std::string>> headers;
        std::string body;

        // the first header of that name (lower case), empty when absent
        [[nodiscard]] std::string_view header(std::string_view name) const;
        // the percent-decoded value of a query parameter, empty when absent
        [[nodiscard]] std::string param(std::string_view key) const;
    };

    struct response
    {
        int status = 200;
        std::string type = "application/json";
        std::string body;
        std::vector<std::pair<std::string, std::string>> headers;
    };

    struct listen_options
    {
        std::string host = "127.0.0.1";
        int port = 8080;
        // connections served at once; more are answered 503 straight away
        int max_connections = 64;
        // larger request bodies are answered 413
        std::size_t max_body = 256u << 20;
    };

    using handler = std::function<response(const request &)>;

    // serves until the process ends; false with `error` set when it cannot listen
    [[nodiscard]] bool serve(const listen_options &options, const handler &handle, std::string &error);

    [[nodiscard]] std::string percent_decode(std::string_view text);
    [[nodiscard]] std::string_view status_text(int status) noexcept;
}
