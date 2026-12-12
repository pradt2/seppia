#include "cli/multi_mode.h"

#include "cli/args.h"
#include "cli/sampling_defaults.h"
#include "core/os.h"
#include "core/parse.h"
#include "models/common/registry.h"
#include "serve/chat.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <ctime>
#include <utility>
#include <vector>

namespace seppia::cli {
namespace {

using Json = nlohmann::ordered_json;
constexpr std::size_t k_max_models = 4096;

struct ModelSpec {
    std::string id;
    std::string display_name;
    std::string model_path;
    Options engine_options;
    serve::ServerOptions server_options;
    Json card;
};

struct ConfigAxis {
    std::string key;
    std::vector<Json> values;
    bool is_matrix_axis = false;
};

struct MatrixEntry {
    std::string name;
    std::string model;
    std::vector<std::pair<std::string, Json>> values;
    std::vector<std::pair<std::string, Json>> matrix_values;
    std::vector<std::pair<std::string, std::string>> arguments;
};

std::string value_string(const Json& value, std::string_view key) {
    if (value.is_string()) return value.get<std::string>();
    if (value.is_boolean()) return value.get<bool>() ? "true" : "false";
    if (value.is_number()) return value.dump();
    throw std::invalid_argument("multi-mode: config value '" + std::string(key) +
                                "' must be a string, number, boolean, or array of those");
}

std::string flag_name(std::string_view key) {
    if (key.starts_with("--")) return std::string(key);
    return "--" + std::string(key);
}

bool forbidden_key(std::string_view key) {
    constexpr std::array<std::string_view, 12> names{
        "--host", "--port", "--api-key", "--api-key-file", "--cors-origin", "--log-level",
        "--max-queue", "--model-id", "--hud", "--no-banner", "--multi-mode", "--multi-config"};
    return std::find(names.begin(), names.end(), flag_name(key)) != names.end();
}

std::string slug(std::string_view value) {
    std::string out;
    bool dash = false;
    for (const unsigned char c : value) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            out.push_back(static_cast<char>(c));
            dash = false;
        } else if (c >= 'A' && c <= 'Z') {
            out.push_back(static_cast<char>(c - 'A' + 'a'));
            dash = false;
        } else if (!dash && !out.empty()) {
            out.push_back('-');
            dash = true;
        }
    }
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out.empty() ? "model" : out;
}

uint64_t fingerprint(std::string_view text) noexcept {
    uint64_t value = 14695981039346656037ull;
    for (const unsigned char c : text) {
        value ^= c;
        value *= 1099511628211ull;
    }
    return value;
}

std::string fingerprint_hex(std::string_view text) {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << fingerprint(text);
    return out.str();
}

std::vector<Json> root_models(const Json& root) {
    if (root.is_array()) return root.get<std::vector<Json>>();
    if (!root.is_object() || !root.contains("models") || !root.at("models").is_array()) {
        throw std::invalid_argument("multi-mode: config must be an array or an object with a 'models' array");
    }
    return root.at("models").get<std::vector<Json>>();
}

std::vector<MatrixEntry> expand_entry(const Json& entry) {
    if (!entry.is_object()) throw std::invalid_argument("multi-mode: every models entry must be an object");
    if (!entry.contains("name") || !entry.at("name").is_string() ||
        entry.at("name").get_ref<const std::string&>().empty()) {
        throw std::invalid_argument("multi-mode: every model entry needs a non-empty 'name'");
    }
    if (!entry.contains("model") || !entry.at("model").is_string() ||
        entry.at("model").get_ref<const std::string&>().empty()) {
        throw std::invalid_argument("multi-mode: every model entry needs a model file or directory in 'model'");
    }
    const std::string name = entry.at("name").get<std::string>();
    const std::string model = entry.at("model").get<std::string>();
    std::vector<ConfigAxis> axes;
    std::size_t count = 1;
    for (auto it = entry.begin(); it != entry.end(); ++it) {
        const std::string key = it.key();
        if (key == "name" || key == "model") continue;
        if (key == "model-id" || key == "--model-id") {
            throw std::invalid_argument("multi-mode: model ids are generated; omit 'model-id'");
        }
        if (forbidden_key(key)) {
            throw std::invalid_argument("multi-mode: '" + key + "' is a server-wide option, not a model option");
        }
        ConfigAxis axis;
        axis.key = key;
        if (it->is_array()) {
            if (it->empty()) throw std::invalid_argument("multi-mode: config array '" + key + "' must not be empty");
            axis.is_matrix_axis = true;
            axis.values = it->get<std::vector<Json>>();
            if (axis.values.size() > k_max_models / count) {
                throw std::invalid_argument("multi-mode: config matrix exceeds 4096 variants");
            }
            count *= axis.values.size();
        } else {
            axis.values.push_back(*it);
        }
        for (const Json& value : axis.values) (void)value_string(value, key);
        axes.push_back(std::move(axis));
    }
    if (count > k_max_models) throw std::invalid_argument("multi-mode: config matrix exceeds 4096 variants");

    std::vector<MatrixEntry> entries(1);
    entries.front().name = name;
    entries.front().model = model;
    for (const ConfigAxis& axis : axes) {
        std::vector<MatrixEntry> expanded;
        expanded.reserve(entries.size() * axis.values.size());
        for (const MatrixEntry& base : entries) {
            for (const Json& value : axis.values) {
                MatrixEntry next = base;
                next.values.emplace_back(axis.key, value);
                if (axis.is_matrix_axis) next.matrix_values.emplace_back(axis.key, value);
                next.arguments.emplace_back(flag_name(axis.key), value_string(value, axis.key));
                expanded.push_back(std::move(next));
            }
        }
        entries = std::move(expanded);
    }
    return entries;
}

std::string context_label(const Json& value) {
    if (!value.is_number_integer() || value.get<int64_t>() <= 0) return value.dump();
    const uint64_t tokens = static_cast<uint64_t>(value.get<int64_t>());
    if (tokens >= 1'000'000) {
        const uint64_t tenths = (tokens + 50'000) / 100'000;
        if (tenths % 10 == 0) return std::to_string(tenths / 10) + "M";
        return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + "M";
    }
    if (tokens >= 1'000) return std::to_string((tokens + 500) / 1'000) + "K";
    return std::to_string(tokens);
}

std::string display_name(const MatrixEntry& entry) {
    std::vector<std::string> details;
    for (const auto& [key, value] : entry.matrix_values) {
        if (flag_name(key) == "--ctx") details.push_back(context_label(value));
        else details.push_back(flag_name(key).substr(2) + "=" + value_string(value, key));
    }
    std::string out = entry.name;
    for (const std::string& detail : details) out += " · " + detail;
    return out;
}

std::string model_id(const MatrixEntry& entry, std::string_view canonical) {
    std::string visible = slug(entry.name);
    for (const auto& [key, value] : entry.values) {
        const std::string flag = flag_name(key);
        if (flag == "--ctx" || flag == "--drafter") {
            visible += "-" + slug(value_string(value, key));
        }
    }
    return "seppia-" + visible + "-" + fingerprint_hex(canonical);
}

std::vector<std::string> cli_arguments(const MatrixEntry& entry) {
    std::vector<std::string> args{"seppia", entry.model};
    for (const auto& [flag, value] : entry.arguments) {
        if (value == "true") {
            args.push_back(flag);
        } else if (value == "false") {
            if (flag == "--vision" || flag == "--embed-host" ||
                flag == "--kv-grow" || flag == "--structured-outputs") {
                args.push_back(flag);
                args.push_back("off");
            }
        } else {
            args.push_back(flag);
            args.push_back(value);
        }
    }
    return args;
}

std::vector<char*> argv_for(std::vector<std::string>& args) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (std::string& arg : args) argv.push_back(arg.data());
    return argv;
}

ModelSpec resolve_model(const MatrixEntry& entry, int max_single_image_tokens,
                        int max_queue, bool structured_outputs) {
    std::vector<std::string> args = cli_arguments(entry);
    std::vector<char*> argv = argv_for(args);
    ServeFlags flags;
    ArgParser parser("seppia model config", "Model configuration entry.");
    add_flags(parser, flags);
    parser.parse_or_throw(static_cast<int>(argv.size()), argv.data());
    check_flags(parser, flags, max_single_image_tokens);
    Options engine_options = build_engine_options(parser, flags.engine);
    if (engine_options.model_path.empty()) {
        throw std::invalid_argument("multi-mode: model path is empty in entry '" + entry.name + "'");
    }
    serve::ServerOptions service;
    service.max_queue = max_queue;
    service.structured_outputs = parser.given("--structured-outputs")
                                     ? parse::ascii_lower(parse::trim_ascii(flags.structured_outputs_opt)) == "on"
                                     : structured_outputs;
    service.max_model_len = flags.max_model_len;
    service.model_id = {};
    const sampling::Defaults model_sampling = sampling::load(engine_options.model_path);
    service.sampling = model_sampling.values;
    if (parser.given("--temperature")) service.sampling.temperature = static_cast<float>(flags.temperature);
    if (parser.given("--top-p")) service.sampling.top_p = static_cast<float>(flags.top_p);
    if (parser.given("--top-k")) service.sampling.top_k = flags.top_k > 0 ? std::optional<int>(flags.top_k) : std::nullopt;
    if (parser.given("--min-p")) service.sampling.min_p = static_cast<float>(flags.min_p);
    if (parser.given("--presence-penalty")) service.sampling.presence_penalty = static_cast<float>(flags.presence_penalty);
    if (parser.given("--frequency-penalty")) service.sampling.frequency_penalty = static_cast<float>(flags.frequency_penalty);
    if (parser.given("--repeat-penalty")) service.sampling.repeat_penalty = static_cast<float>(flags.repeat_penalty);
    if (parser.given("--repeat-last-n")) service.sampling.repeat_last_n = flags.repeat_last_n;
    service.images.limits.max_tokens = flags.image_max_tokens;
    service.images.max_images = flags.max_images;
    service.images.max_total_tokens = flags.max_image_tokens;

    std::string canonical = entry.name + "\n" + engine_options.model_path.generic_string();
    for (const auto& [key, value] : entry.values) canonical += "\n" + key + "=" + value.dump();
    const std::string id = model_id(entry, canonical);
    const std::string display = display_name(entry);
    int advertised_ctx = service.max_model_len;
    if (advertised_ctx <= 0 && engine_options.overrides.ctx.has_value()) {
        advertised_ctx = engine_options.overrides.ctx->tokens;
    }
    const bool images = flags.engine.vision == "on" ||
                        (!flags.engine.vision.empty() && flags.engine.vision != "off" &&
                         flags.engine.vision != "auto");
    Json reasoning = Json::object();
    reasoning["supported"] = true;
    reasoning["efforts"] = Json::array({"low", "medium", "high", "xhigh"});
    reasoning["default"] = "xhigh";
    Json llamaswap = Json::object();
    llamaswap["reasoning"] = std::move(reasoning);
    llamaswap["max_output_tokens"] = 65536;

    Json card{{"id", id},
              {"object", "model"},
              {"created", static_cast<int64_t>(0)},
              {"owned_by", "seppia"},
              {"name", display},
              {"max_model_len", advertised_ctx > 0 ? Json(advertised_ctx) : Json(nullptr)},
              {"context_length", advertised_ctx > 0 ? Json(advertised_ctx) : Json(nullptr)},
              {"input_modalities", images ? Json::array({"text", "image"}) : Json::array({"text"})},
              {"output_modalities", Json::array({"text"})},
              {"supported_parameters", Json::array({"tools", "tool_choice", "temperature", "top_p", "top_k", "min_p", "stop", "response_format"})},
              {"capabilities", Json{{"function_calling", true}, {"reasoning", true}}},
              {"meta", Json::object({{"llamaswap", std::move(llamaswap)}})}};
    return ModelSpec{id, display, engine_options.model_path.string(), std::move(engine_options),
                     std::move(service), std::move(card)};
}

}

struct MultiMode::Impl {
    struct Loaded {
        Loaded(const ModelSpec& spec)
            : format(models::load_chat_format(spec.engine_options.model_path)),
              engine(open_engine(spec.engine_options)) {
            serve::ServerOptions options = spec.server_options;
            options.model_id = spec.id;
            options.images.enabled = engine->has_vision();
            options.images.limits.tile_px = engine->vision_tile_px();
            chat = std::make_unique<serve::ChatService>(*engine, format, std::move(options));
        }

        text::ChatFormat format;
        std::unique_ptr<Engine> engine;
        std::unique_ptr<serve::ChatService> chat;
    };

    std::vector<ModelSpec> models;
    Json model_list_json{{"object", "list"}, {"data", Json::array()}};
    std::unique_ptr<Loaded> loaded;
    std::string loaded_id;

    serve::ChatService* select(std::string_view id) {
        const auto it = std::find_if(models.begin(), models.end(), [id](const ModelSpec& model) {
            return model.id == id;
        });
        if (it == models.end()) return nullptr;
        if (loaded && loaded_id == id) return loaded->chat.get();
        loaded.reset();
        loaded = std::make_unique<Loaded>(*it);
        loaded_id = it->id;
        return loaded->chat.get();
    }

    serve::ChatService* active() const noexcept {
        return loaded ? loaded->chat.get() : nullptr;
    }
};

MultiMode::MultiMode(const std::filesystem::path& config, int max_single_image_tokens,
                     int max_queue, bool structured_outputs)
    : impl_(std::make_unique<Impl>()) {
    const Json root = Json::parse(os::read_text(config));
    const std::vector<Json> entries = root_models(root);
    if (entries.empty()) throw std::invalid_argument("multi-mode: config has no model entries");
    std::map<std::string, bool> ids;
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    for (const Json& entry : entries) {
        for (const MatrixEntry& expanded : expand_entry(entry)) {
            if (impl_->models.size() >= k_max_models) {
                throw std::invalid_argument("multi-mode: total config matrix exceeds 4096 models");
            }
            ModelSpec spec = resolve_model(expanded, max_single_image_tokens, max_queue,
                                           structured_outputs);
            spec.card["created"] = created;
            if (!ids.emplace(spec.id, true).second) {
                throw std::invalid_argument("multi-mode: generated model id collision: " + spec.id);
            }
            impl_->model_list_json["data"].push_back(spec.card);
            impl_->models.push_back(std::move(spec));
        }
    }
}

MultiMode::~MultiMode() = default;

serve::ModelSource MultiMode::source() {
    return serve::ModelSource{
        [this] { return impl_->model_list_json; },
        [this](std::string_view id) { return impl_->select(id); },
        [this] { return impl_->active(); },
    };
}

std::size_t MultiMode::model_count() const noexcept { return impl_->models.size(); }

}
