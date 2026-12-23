# Model modules

One directory per architecture family, not one per model: models of the same family share a module, and each
model is described by its own `config.json`. A new model of a known family is a new config, not new code.

| Directory | Family | Models |
|---|---|---|
| `qwen4/` | Qwen4 MoE (`qwen4_exp`, `qwen4_moe`): gated delta net, Qwen sparse attention, a mixture of experts with a shared expert, a 4-branch gated residual, n-gram embeddings, an MTP head | Qwen4-35B-A3B (the default); Qwen3.8-Flash-Next |
| `qwen3_5/` | Qwen3.5 dense (`qwen3_5`) | Qwen3.5-0.8B (the bring-up model) |

## What a module owns

- **Sizes:** every size a model needs. The qwen4 module reads them from the checkpoint's `config.json`
  (`qwen4/qwen4_dims.hpp`): the converter records them in the weights file, so one module serves every model of the
  family. A size the kernels cannot handle is refused at load with an error
  that names the size, the value found and the values supported. There is no fallback path.
- **Converter and loader:** checkpoint to weights file, and weights file to GPU buffers.
- **Forward pass and MTP head**, and the **backend**: the `LmBackend` implementation (`serve/engine.hpp`) the
  engine drives.

## What a module does not own

- **Kernels** live in `kernels/`. A module calls them with sizes; it does not carry its own copies.
- **Serving:** HTTP, the engine loop, the prompt cache, sampling and structured output are the core (`serve/`).
  The chat protocol is a core part; the vision tower is a module part today (`qwen4/vision_tower.*`).

## Dependency rule

Nothing in `common/`, `formats/`, `kernels/`, `runtime/` or `serve/` includes a header from `models/`. Modules
depend on the core, never the other way round. Tools and the test harness may include module headers.

## CMake

- `strix_qwen4_formats`: the qwen4 module's host-only parts (the converter, its merge plan, the n-gram table
  file format, the n-gram hash). No HIP, so the converters build without the GPU runtime.
- `strix_model`: the qwen4 module's GPU parts (forward passes, vision tower, n-gram rows).
- `strix_model_qwen3_5`: the Qwen3.5 module's GPU parts.
- `strix_serve_model`: the qwen4 backend on top of the serving core.

## How the server picks a module

The server names no module class. The checkpoint's `config.json` `model_type` says which family it is:
`qwen4exp_dims_from_config` serves the family's known types (`kQwen4FamilyModelTypes` in
`models/qwen4/qwen4_dims.hpp`) and refuses any other by name when the model loads; the server builds the
backend through the module's factory (`create_qwen4_backend`) and logs a loaded model's type at startup.
A new model of a known family is a new config; a new family adds a module directory, its own table of types
and its own factory call in the server.
