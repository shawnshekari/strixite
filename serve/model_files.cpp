#include "serve/model_files.hpp"

#include "common/check.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace strix {

void check_model_files(const ServerSettings &settings) {
    for (const char *name : {"weights", "ngram", "tokenizer", "generation-config"}) {
        const std::string &path = settings.text(name);
        std::error_code ec;  // an unreadable parent directory reads as "not there"
        const bool found = std::filesystem::is_regular_file(path, ec) ||
                           (std::string(name) == "ngram" && std::filesystem::is_directory(path, ec));
        STRIX_CHECK(found, "strix_server: the ", name, " file '", path, "' (", settings.setting(name).source,
                    ") is missing or can't be read. The default model is Qwen4-35B-A3B: download its weights, or, to "
                    "keep serving Qwen3.8-Flash-Next with the files you have, start with --config "
                    "deploy/strix-server-flash-next.conf (in the container image: /opt/strixite/"
                    "strix-server-flash-next.conf). If the files are somewhere else, set STRIX_MODELS_DIR. Both ways, "
                    "step by step: the Upgrading page of https://github.com/shawnshekari/strixite");
    }
}

}  // namespace strix
