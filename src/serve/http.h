#pragma once

#include "serve/chat.h"

#include <functional>
#include <memory>
#include <string_view>
#include <string>

namespace seppia::serve {

struct ModelSource {
    std::function<Json()> model_list;
    std::function<ChatService*(std::string_view)> select;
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
