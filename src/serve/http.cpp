#include "serve/http.h"

#include "core/log.h"
#include "serve/auth.h"
#include "serve/protocol.h"
#include "serve/web_ui.h"

#include <httplib.h>

#if defined(__linux__)
#include <netinet/tcp.h>
#include <sys/socket.h>
#endif

#include <algorithm>
#include <exception>
#include <locale>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace seppia::serve {
namespace {

#if defined(__linux__)
constexpr int k_keepalive_idle_s = 10;
constexpr int k_keepalive_interval_s = 3;
constexpr int k_keepalive_probes = 3;
constexpr unsigned int k_tcp_user_timeout_ms = 15000;

template <class T>
void set_sockopt(socket_t sock, int level, int opt, const T& val) noexcept {
    (void)::setsockopt(sock, level, opt, &val, sizeof(val));
}
#endif

void configure_socket(socket_t sock) noexcept {
    httplib::default_socket_options(sock);
#if defined(__linux__)
    const int enabled = 1;
    set_sockopt(sock, SOL_SOCKET, SO_KEEPALIVE, enabled);
    set_sockopt(sock, IPPROTO_TCP, TCP_KEEPIDLE, k_keepalive_idle_s);
    set_sockopt(sock, IPPROTO_TCP, TCP_KEEPINTVL, k_keepalive_interval_s);
    set_sockopt(sock, IPPROTO_TCP, TCP_KEEPCNT, k_keepalive_probes);
    set_sockopt(sock, IPPROTO_TCP, TCP_USER_TIMEOUT, k_tcp_user_timeout_ms);
#endif
}

void warm_ctype_cache() {
    static std::once_flag once;
    std::call_once(once, [] {
        const auto warm = [](const std::locale& loc) {
            const auto& ct = std::use_facet<std::ctype<char>>(loc);
            for (int c = 0; c < 256; ++c) {
                (void)ct.narrow(static_cast<char>(c), '\0');
                (void)ct.widen(static_cast<char>(c));
            }
        };
        warm(std::locale::classic());
        warm(std::locale());
    });
}

std::string route_path(const httplib::Request& req) {
    std::string path = req.target.substr(0, req.target.find('?'));
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    return path;
}

}  // namespace

struct Server::Impl {
    Impl(Engine& engine, const text::ChatFormat& fmt, ServerOptions options)
        : Impl(ModelSource{}, options) {
        chat = std::make_unique<ChatService>(engine, fmt, std::move(options));
    }

    Impl(ModelSource source_in, ServerOptions options)
        : api_key(std::move(options.api_key)),
          cors_origin(std::move(options.cors_origin)),
          source(std::move(source_in)) {
        if (source.select && (!source.model_list || !source.active)) {
            throw std::invalid_argument("multi-mode requires model list, select, and active callbacks");
        }
        if (cors_origin.find_first_of(std::string_view("\r\n\0", 3)) != std::string::npos) {
            throw std::invalid_argument("cors_origin must not contain CR, LF, or NUL");
        }
        warm_ctype_cache();
        http.new_task_queue = [] { return new httplib::ThreadPool(8, 1024); };
        http.set_socket_options(configure_socket);
        http.set_exception_handler([this](const httplib::Request&, httplib::Response& res,
                                          std::exception_ptr ep) {
            std::string msg = "internal server error";
            try {
                if (ep) std::rethrow_exception(ep);
            } catch (const std::exception& e) {
                msg = std::string("internal error: ") + e.what();
            } catch (...) {
            }
            log::error(msg);
            apply_cors(res);
            send_json(res, 500, error_body(500, msg));
        });
        register_routes();
    }

    ~Impl() { stop(); }

    void apply_cors(httplib::Response& res) const {
        if (!cors_origin.empty()) {
            res.set_header("Access-Control-Allow-Origin", cors_origin);
        }
    }

    void handle_options(const httplib::Request&, httplib::Response& res) const {
        if (cors_origin.empty()) {
            res.status = 405;
            return;
        }
        res.status = 204;
        res.set_header("Access-Control-Allow-Origin", cors_origin);
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers",
                       "Authorization, Content-Type, X-API-Key, anthropic-version");
        res.set_header("Access-Control-Max-Age", "86400");
    }

    void register_routes() {
        http.Options(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
            handle_options(req, res);
        });
        http.Get(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
            apply_cors(res);
            handle_get(req, res);
        });
        http.Post(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
            apply_cors(res);
            handle_post(req, res);
        });
    }

    bool authorize(const httplib::Request& req, httplib::Response& res,
                   std::string_view path) const {
        if (!route_needs_key(path)) return true;
        const std::string x_api_key = req.get_header_value("x-api-key");
        const std::string authorization = req.get_header_value("Authorization");
        const std::string_view key = presented_key(x_api_key, authorization);
        if (source.authenticate && source.authenticate(key)) return true;
        if (api_key.empty() && !source.authenticate) return true;
        if (!api_key.empty() && keys_match(key, api_key)) return true;

        const ApiProtocol protocol = (path == "/v1/messages" || path == "/v1/messages/count_tokens")
                                         ? ApiProtocol::anthropic_messages
                                         : ApiProtocol::chat_completions;
        res.set_header("WWW-Authenticate", "Bearer");
        send_json(res, 401, protocol_error_body(protocol, 401, "missing or invalid API key"));
        return false;
    }

    void handle_get(const httplib::Request& req, httplib::Response& res) {
        const std::string path = route_path(req);
        if (!authorize(req, res, path)) return;
        const std::string x_api_key = req.get_header_value("x-api-key");
        const std::string authorization = req.get_header_value("Authorization");
        const std::string_view key = presented_key(x_api_key, authorization);
        if (path == "/" || path == "/index.html") {
            res.status = 200;
            res.set_header("Cache-Control", "no-cache");
            res.set_content(k_web_ui_html.data(), k_web_ui_html.size(), "text/html; charset=utf-8");
        } else if (path == "/health") {
            std::lock_guard lock(model_mu);
            ChatService* current = active_chat();
            send_json(res, 200, current ? current->health_json()
                                        : Json{{"status", "ok"}, {"model", nullptr}});
        } else if (path == "/v1/models") {
            send_json(res, 200, source.model_list ? source.model_list(key)
                                                  : Json{{"object", "list"}, {"data", Json::array({chat->model_card()})}});
        } else if (path.starts_with("/v1/models/")) {
            const std::string id = path.substr(std::string("/v1/models/").size());
            if (source.model_list) {
                const Json list = source.model_list(key);
                const auto& data = list.at("data");
                const auto found = std::find_if(data.begin(), data.end(), [&id](const Json& card) {
                    return card.value("id", std::string{}) == id;
                });
                if (found != data.end()) send_json(res, 200, *found);
                else send_json(res, 404, error_body(404, "model not found: " + id));
            } else if (id == chat->model_id()) {
                send_json(res, 200, chat->model_card());
            } else {
                send_json(res, 404, error_body(404, "model not found: " + id));
            }
        } else if (path == "/v1/stats") {
            std::lock_guard lock(model_mu);
            ChatService* current = active_chat();
            send_json(res, 200, current ? current->live_stats_json()
                                        : Json{{"model", nullptr}, {"status", "idle"}});
        } else if (path == "/v1/logs") {
            Json arr = Json::array();
            for (const log::Entry& e : log::recent(200)) {
                arr.push_back(Json{
                    {"seq", e.seq},
                    {"time", e.time},
                    {"level", e.level},
                    {"msg", e.message},
                });
            }
            send_json(res, 200, Json{{"logs", std::move(arr)}});
        } else {
            send_json(res, 404, error_body(404, "no route for GET " + path));
        }
    }

    void handle_post(const httplib::Request& req, httplib::Response& res) {
        const std::string path = route_path(req);
        if (!authorize(req, res, path)) return;
        const std::string x_api_key = req.get_header_value("x-api-key");
        const std::string authorization = req.get_header_value("Authorization");
        const std::string_view key = presented_key(x_api_key, authorization);
        const bool known_path = path == "/v1/chat/completions" || path == "/v1/messages" ||
                                path == "/v1/messages/count_tokens" || path == "/v1/responses";
        if (!known_path) {
            send_json(res, 404, error_body(404, "no route for POST " + path));
            return;
        }
        std::unique_lock lock(model_mu, std::defer_lock);
        ChatService* target = chat.get();
        if (source.select) {
            lock.lock();
            const ApiProtocol protocol = path == "/v1/messages" || path == "/v1/messages/count_tokens"
                                             ? ApiProtocol::anthropic_messages
                                         : path == "/v1/responses" ? ApiProtocol::openai_responses
                                                                    : ApiProtocol::chat_completions;
            Json body;
            try {
                body = Json::parse(req.body);
            } catch (const std::exception&) {
                send_json(res, 400, protocol_error_body(protocol, 400, "request body must be valid JSON"));
                return;
            }
            if (!body.is_object() || !body.contains("model") || !body["model"].is_string() ||
                body["model"].get_ref<const std::string&>().empty()) {
                send_json(res, 400, protocol_error_body(protocol, 400,
                                                        "multi-mode requests require a non-empty model id",
                                                        "model"));
                return;
            }
            try {
                target = source.select(body["model"].get_ref<const std::string&>(), key);
            } catch (const std::exception& e) {
                log::error(std::string("model load failed: ") + e.what());
                send_json(res, 503, protocol_error_body(protocol, 503,
                                                        std::string("model failed to load: ") + e.what(),
                                                        "model"));
                return;
            }
            if (target == nullptr) {
                send_json(res, 404, protocol_error_body(protocol, 404, "unknown model id", "model"));
                return;
            }
        }
        if (path == "/v1/chat/completions") {
            target->handle_completions(req, res);
        } else if (path == "/v1/messages") {
            target->handle_messages(req, res);
        } else if (path == "/v1/messages/count_tokens") {
            target->handle_count_tokens(req, res);
        } else {
            target->handle_responses(req, res);
        }
    }

    void stop() {
        std::lock_guard lock(stop_mu);
        {
            std::lock_guard model_lock(model_mu);
            ChatService* current = active_chat();
            if (current != nullptr) current->close();
        }
        http.stop();
        if (thread.joinable()) thread.join();
    }

    ChatService* active_chat() const {
        if (source.active) return source.active();
        return chat.get();
    }

    const std::string api_key;
    const std::string cors_origin;
    ModelSource source;
    std::unique_ptr<ChatService> chat;
    httplib::Server http;
    int port = 0;
    std::mutex stop_mu;
    std::mutex model_mu;
    std::thread thread;
};

Server::Server(Engine& engine, const text::ChatFormat& fmt, ServerOptions options)
    : impl_(std::make_unique<Impl>(engine, fmt, std::move(options))) {}

Server::Server(ModelSource source, ServerOptions options)
    : impl_(std::make_unique<Impl>(std::move(source), std::move(options))) {}

Server::~Server() = default;

bool Server::bind(const std::string& host, int port) {
    if (port == 0) {
        impl_->port = impl_->http.bind_to_any_port(host);
        return impl_->port > 0;
    }
    impl_->port = port;
    return impl_->http.bind_to_port(host, port);
}

int Server::port() const noexcept { return impl_->port; }

bool Server::listen() { return impl_->http.listen_after_bind(); }

void Server::start() {
    impl_->thread = std::thread([this] { impl_->http.listen_after_bind(); });
    impl_->http.wait_until_ready();
}

void Server::stop() { impl_->stop(); }

std::string Server::model_id() const {
    std::lock_guard lock(impl_->model_mu);
    ChatService* current = impl_->active_chat();
    return current == nullptr ? std::string{} : current->model_id();
}

int Server::max_model_len() const noexcept {
    std::lock_guard lock(impl_->model_mu);
    ChatService* current = impl_->active_chat();
    return current == nullptr ? 0 : current->max_model_len();
}

}  // namespace seppia::serve
