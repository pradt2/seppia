#pragma once

#include "serve/chat.h"

#include <functional>
#include <memory>
#include <string_view>
#include <string>

namespace seppia::serve {

struct ModelSource {
    std::function<bool(std::string_view)> authenticate;
    std::function<Json(std::string_view)> model_list;
    std::function<ChatService*(std::string_view, std::string_view)> select;
    std::function<ChatService*()> active;
};

class Server {
  public:
    Server(Engine& engine, const text::ChatFormat& fmt, ServerOptions options = {});
    Server(ModelSource source, ServerOptions options = {});
    ~Server();

    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    bool bind(const std::string& host, int port);
    int port() const noexcept;
    bool listen();
    void start();
    void stop();

    std::string model_id() const;
    int max_model_len() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::serve
