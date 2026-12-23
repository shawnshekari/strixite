#pragma once

// The startup check that the model's files are there, before the ~30 s weight load. A missing file is almost always a
// setup step (the default model's weights not downloaded yet), so the message names the file, the setting that asked
// for it, and the ways forward.

#include "serve/server_config.hpp"

namespace strix {

// Checks the paths of `weights`, `ngram`, `tokenizer` and `generation-config`: each must be an existing regular file
// (`ngram` may also be a checkpoint directory, which the model accepts). Throws on the first that isn't.
void check_model_files(const ServerSettings &settings);

}  // namespace strix
