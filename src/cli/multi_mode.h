#pragma once

#include "serve/http.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace seppia::cli {

class MultiMode {
  public:
    MultiMode(const std::filesystem::path& config, int max_single_image_tokens,
              int max_queue, bool structured_outputs);
    ~MultiMode();

    MultiMode(const MultiMode&) = delete;
    MultiMode& operator=(const MultiMode&) = delete;

    serve::ModelSource source();
    std::size_t model_count() const noexcept;
    bool has_provider_keys() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
