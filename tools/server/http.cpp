#include "http.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <csignal>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace cohear::server
{
    namespace
    {
#ifdef _WIN32
        using socket_handle = SOCKET;
        constexpr socket_handle no_socket = INVALID_SOCKET;
        void close_socket(socket_handle s)
        {
            closesocket(s);
        }
#else
        using socket_handle = int;
        constexpr socket_handle no_socket = -1;
        void close_socket(socket_handle s)
        {
            close(s);
        }
#endif

        // headers larger than this end the connection
        constexpr std::size_t max_header = 64u << 10;
        // a client that sends nothing for this long is dropped
        constexpr int receive_timeout_ms = 30000;

        void set_timeout(socket_handle s)
        {
#ifdef _WIN32
            const DWORD ms = receive_timeout_ms;
            setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&ms), sizeof ms);
#else
            timeval tv{};
            tv.tv_sec = receive_timeout_ms / 1000;
            setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
#endif
        }

        [[nodiscard]] int receive(socket_handle s, char *buffer, std::size_t size)
        {
            return static_cast<int>(recv(s, buffer, static_cast<int>(size), 0));
        }

        void send_all(socket_handle s, std::string_view data)
        {
            for (std::size_t sent = 0; sent < data.size();)
            {
                const int n = static_cast<int>(send(s, data.data() + sent, static_cast<int>(data.size() - sent), 0));
                if (n <= 0)
                    return;
                sent += static_cast<std::size_t>(n);
            }
        }

        void write_response(socket_handle s, const response &r)
        {
            std::string out = "HTTP/1.1 " + std::to_string(r.status) + " " + std::string(status_text(r.status));
            out += "\r\nContent-Type: " + r.type;
            out += "\r\nContent-Length: " + std::to_string(r.body.size());
            out += "\r\nConnection: close\r\nCache-Control: no-store";
            for (const auto &[name, value] : r.headers)
                out += "\r\n" + name + ": " + value;
            out += "\r\n\r\n";
            send_all(s, out);
            send_all(s, r.body);
        }

        [[nodiscard]] response plain_error(int status, std::string_view message)
        {
            response r;
            r.status = status;
            r.body = "{\"error\":{\"message\":\"" + std::string(message) + "\",\"type\":\"http\"}}";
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

        [[nodiscard]] std::string_view trim(std::string_view text)
        {
            while (!text.empty() && (text.front() == ' ' || text.front() == '\t'))
                text.remove_prefix(1);
            while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r'))
                text.remove_suffix(1);
            return text;
        }

        // one request off the connection and the handler's reply to it
        void serve_connection(socket_handle client, const listen_options &options, const handler &handle)
        {
            set_timeout(client);
            std::string data;
            char buffer[1 << 16];
            std::size_t header_end = std::string::npos;
            while ((header_end = data.find("\r\n\r\n")) == std::string::npos)
            {
                if (data.size() > max_header)
                {
                    write_response(client, plain_error(431, "request headers too large"));
                    return;
                }
                const int n = receive(client, buffer, sizeof buffer);
                if (n <= 0)
                    return;
                data.append(buffer, static_cast<std::size_t>(n));
            }

            request r;
            const std::string_view head = std::string_view(data).substr(0, header_end);
            const std::size_t line_end = std::min(head.find("\r\n"), head.size());
            const std::string_view line = head.substr(0, line_end);
            const std::size_t space = line.find(' ');
            const std::size_t space2 = space == std::string_view::npos ? space : line.find(' ', space + 1);
            if (space2 == std::string_view::npos)
            {
                write_response(client, plain_error(400, "malformed request line"));
                return;
            }
            r.method = line.substr(0, space);
            const std::string_view target = line.substr(space + 1, space2 - space - 1);
            const std::size_t question = target.find('?');
            r.path = target.substr(0, question);
            if (question != std::string_view::npos)
                r.query = target.substr(question + 1);

            for (std::size_t at = line_end; at < head.size();)
            {
                const std::size_t start = at + 2;
                const std::size_t end = std::min(head.find("\r\n", start), head.size());
                const std::string_view field = head.substr(start, end - start);
                if (const std::size_t colon = field.find(':'); colon != std::string_view::npos)
                    r.headers.emplace_back(lower(trim(field.substr(0, colon))), std::string(trim(field.substr(colon + 1))));
                at = end;
            }

            if (lower(r.header("transfer-encoding")).find("chunked") != std::string::npos)
            {
                write_response(client, plain_error(411, "chunked bodies are not supported: send Content-Length"));
                return;
            }
            std::size_t length = 0;
            if (const std::string_view value = r.header("content-length"); !value.empty())
            {
                const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), length);
                if (ec != std::errc{} || end != value.data() + value.size())
                {
                    write_response(client, plain_error(400, "bad Content-Length"));
                    return;
                }
            }
            if (length > options.max_body)
            {
                write_response(client, plain_error(413, "request body too large"));
                return;
            }
            r.body = data.substr(header_end + 4);
            r.body.reserve(length);
            while (r.body.size() < length)
            {
                const int n = receive(client, buffer, sizeof buffer);
                if (n <= 0)
                    return;
                r.body.append(buffer, static_cast<std::size_t>(n));
            }
            r.body.resize(std::min(r.body.size(), length));
            write_response(client, handle(r));
        }
    }

    std::string_view request::header(std::string_view name) const
    {
        for (const auto &[key, value] : headers)
        {
            if (key == name)
                return value;
        }
        return {};
    }

    std::string request::param(std::string_view key) const
    {
        std::string_view rest = query;
        while (!rest.empty())
        {
            const std::size_t amp = rest.find('&');
            const std::string_view pair = rest.substr(0, amp);
            const std::size_t eq = pair.find('=');
            if (pair.substr(0, eq) == key)
                return eq == std::string_view::npos ? std::string() : percent_decode(pair.substr(eq + 1));
            if (amp == std::string_view::npos)
                break;
            rest.remove_prefix(amp + 1);
        }
        return {};
    }

    std::string percent_decode(std::string_view text)
    {
        std::string out;
        out.reserve(text.size());
        for (std::size_t i = 0; i < text.size(); ++i)
        {
            unsigned value = 0;
            if (text[i] == '%' && i + 2 < text.size() &&
                std::from_chars(text.data() + i + 1, text.data() + i + 3, value, 16).ptr == text.data() + i + 3)
            {
                out += static_cast<char>(value);
                i += 2;
            }
            else
                out += text[i] == '+' ? ' ' : text[i];
        }
        return out;
    }

    std::string_view status_text(int status) noexcept
    {
        switch (status)
        {
        case 200: return "OK";
        case 201: return "Created";
        case 202: return "Accepted";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 422: return "Unprocessable Content";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Unknown";
        }
    }

    namespace
    {
        struct listener
        {
            socket_handle socket = no_socket;
        };

        // a socket listening on host:port of `family`; no_socket, with `error` set, when it cannot
        [[nodiscard]] listener open_listener(int family, const std::string &host, int port, std::string &error)
        {
            sockaddr_storage address{};
            socklen_t size = 0;
            const auto net_port = htons(static_cast<std::uint16_t>(port));
            bool parsed = false;
            if (family == AF_INET)
            {
                auto *v4 = reinterpret_cast<sockaddr_in *>(&address);
                v4->sin_family = AF_INET;
                v4->sin_port = net_port;
                parsed = inet_pton(AF_INET, host.c_str(), &v4->sin_addr) == 1;
                size = sizeof(sockaddr_in);
            }
            else
            {
                auto *v6 = reinterpret_cast<sockaddr_in6 *>(&address);
                v6->sin6_family = AF_INET6;
                v6->sin6_port = net_port;
                parsed = inet_pton(AF_INET6, host.c_str(), &v6->sin6_addr) == 1;
                size = sizeof(sockaddr_in6);
            }
            if (!parsed)
            {
                error = "not an IP address: " + host;
                return {};
            }
            const socket_handle s = socket(family, SOCK_STREAM, IPPROTO_TCP);
            if (s == no_socket)
            {
                error = "cannot create a socket";
                return {};
            }
            const int yes = 1;
            setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&yes), sizeof yes);
            // an IPv6 socket takes IPv6 only, so it can sit beside the IPv4 one on the same port
            if (family == AF_INET6)
                setsockopt(s, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char *>(&yes), sizeof yes);
            if (bind(s, reinterpret_cast<const sockaddr *>(&address), size) != 0 || listen(s, SOMAXCONN) != 0)
            {
                error = "cannot listen on " + host + ":" + std::to_string(port);
                close_socket(s);
                return {};
            }
            return {s};
        }

        // connections in flight, over all listeners; the threads are detached, so this outlives none of them
        std::atomic<int> open_connections{0};

        [[noreturn]] void accept_loop(socket_handle listener_socket, const listen_options &options,
            const handler &handle)
        {
            while (true)
            {
                const socket_handle client = accept(listener_socket, nullptr, nullptr);
                if (client == no_socket)
                    continue;
                if (open_connections.load() >= options.max_connections)
                {
                    write_response(client, plain_error(503, "too many connections"));
                    close_socket(client);
                    continue;
                }
                ++open_connections;
                std::thread([client, &options, &handle] {
                    serve_connection(client, options, handle);
                    close_socket(client);
                    --open_connections;
                }).detach();
            }
        }
    }

    bool serve(const listen_options &options, const handler &handle, std::string &error)
    {
#ifdef _WIN32
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
        {
            error = "WSAStartup failed";
            return false;
        }
#else
        // a client closing its connection mid-reply must not end the server (MSG_NOSIGNAL is missing on macOS)
        std::signal(SIGPIPE, SIG_IGN);
#endif
        // the addresses to listen on: the one asked for, and its IPv6 twin where there is one, best effort. Clients
        // resolve "localhost" to ::1 first, and on Windows a refused ::1 costs two seconds before they try 127.0.0.1
        const bool loopback = options.host == "127.0.0.1" || options.host == "localhost";
        std::vector<listener> listeners;
        if (options.host.find(':') != std::string::npos)
        {
            listeners.push_back(open_listener(AF_INET6, options.host, options.port, error));
        }
        else
        {
            listeners.push_back(open_listener(AF_INET, loopback ? "127.0.0.1" : options.host, options.port, error));
            if (listeners.back().socket != no_socket && (loopback || options.host == "0.0.0.0"))
            {
                std::string ignored;
                listeners.push_back(open_listener(AF_INET6, loopback ? "::1" : "::", options.port, ignored));
            }
        }
        if (listeners.front().socket == no_socket)
            return false;
        std::erase_if(listeners, [](const listener &l) { return l.socket == no_socket; });

        // every listener but the last accepts on a thread of its own; the threads live as long as the process
        for (std::size_t i = 0; i + 1 < listeners.size(); ++i)
        {
            const socket_handle socket = listeners[i].socket;
            std::thread([socket, &options, &handle] { accept_loop(socket, options, handle); }).detach();
        }
        accept_loop(listeners.back().socket, options, handle);
    }
}
