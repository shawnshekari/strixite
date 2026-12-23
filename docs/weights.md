# What quant is this?

strixite serves two models, and each has its own published weights. This page covers both:
[Qwen4-35B-A3B](#qwen4-35b-a3b), the default from v0.8.0 on, and [Qwen3.8-Flash-Next](#qwen38-flash-next).

## Qwen4-35B-A3B

The short answer:

> **8-bit throughout, 8.37 bits per weight on average, 35 GiB**, plus a 4-bit n-gram table of 10.7 GiB. The token
> embedding and the router stay 16-bit. No calibration: plain round-to-nearest.

These are Qwen's official weights. I changed only the number format, with no fine-tuning or merging, and the
[model card](https://huggingface.co/wemoh/Qwen4-35B-A3B-strixw) names the exact revision of Qwen's repository that
they were made from.

The numbers below are read from the published `weights.strixw` itself (`inspect_strixw` prints every tensor).

| part of the model | parameters | share | format | bits per weight | size |
|---|---|---|---|---|---|
| routed and shared experts | 32.3 B | 90.1% | 8-bit, groups of 128 | 8.25 | 31.1 GiB |
| linear attention (GDN) | 1.01 B | 2.8% | 8-bit, groups of 128 | 8.25 | 0.97 GiB |
| MTP head (its own expert layer included) | 0.86 B | 2.4% | 8-bit, groups of 128 | 8.25 | 0.82 GiB |
| LM head | 0.51 B | 1.4% | 8-bit, groups of 128 | 8.25 | 0.49 GiB |
| hyper-connection mixes | 0.34 B | 1.0% | 8-bit, groups of 128 | 8.25 | 0.33 GiB |
| full attention q / k / v and output | 0.29 B | 0.8% | 8-bit, groups of 128 | 8.25 | 0.27 GiB |
| n-gram layer's key / value projection | 0.02 B | 0.1% | 8-bit, groups of 128 | 8.25 | 0.02 GiB |
| token embedding | 0.51 B | 1.4% | BF16 | 16 | 0.95 GiB |
| router | 0.02 B | 0.1% | BF16 | 16 | 0.04 GiB |
| norms, convolution, small vectors | - | - | FP32 | 32 | 0.01 GiB |
| **the weights file** | **35.9 B** | | | **8.37** | **35.0 GiB** |
| n-gram table (separate file) | 20.5 B | | 4-bit rows, one BF16 scale per 32 values | 4.5 | 10.7 GiB |

The vision tower is a separate file, `vision.strixw` (0.83 GiB, BF16), used for image input ([images](images.md)).

```mermaid
flowchart LR
    subgraph file["weights.strixw - 35.0 GiB"]
        E["routed experts<br/>8-bit<br/>8 of 256 read per token"]
        D["shared expert and dense path<br/>8-bit<br/>all read every token"]
        X["embedding + router<br/>BF16"]
    end
    T["n-gram table - 10.7 GiB<br/>20.5 B params, 4-bit rows<br/>on SSD, a few rows per token"]
```

### Why 8-bit this time, when Flash-Next's experts are 4-bit

Because it fits. Flash-Next has 123 B parameters of experts, and at 8 bits they alone would fill the machine. Qwen4's
experts are about a quarter of that, so all of them at 8 bits still leave room for two conversations of 512k tokens.

Fewer bits would save memory, but they cost accuracy. I compared three versions of the experts, with everything else at
8 bits, against the 16-bit original on 24 passages of 512 tokens (code, manual pages and the model's own answers):

| routed experts | weights in memory | same top token as the original | mean KL divergence |
|---|---|---|---|
| **8-bit (published)** | **35.0 GiB** | **95.8%** | **0.017** |
| 5-bit | 23.4 GiB | 94.6% | 0.031 |
| 4-bit | 19.6 GiB | 92.3% | 0.057 |

For scale, running the 16-bit weights themselves through the engine gives 0.013, because the engine rounds in other
places too. So 8 bits is close to the best this engine can do. I haven't measured how fast the 4- and 5-bit versions
run on a Strix Halo.

- **The token embedding and the router** stay 16-bit for the same reasons as in Flash-Next: the embedding is a lookup
  of a few rows per token, and the router is tiny and decides which experts run.
- **The n-gram table** is 4-bit here. At 10.7 GiB it's small enough to keep in RAM if you want to
  (`ngram-resident = on`); by default it stays on the SSD and the rows in use are cached.

### How much accuracy the published weights lose

Very little. In a second test, I scored 22 passages of source code, C++ headers and documentation, 512
tokens each, with the original model in full precision and again with its weights rounded exactly as the converter does
it. Both picked the same most-likely next token at 95.6% of the positions, and the mean KL divergence was 0.029
([what that means](#how-much-accuracy-it-costs)). The average loss on the text itself rose from 1.119 to 1.131, about
1%. The passages and the reference differ from the table above, and from the Flash-Next table below, so compare numbers
only within one test.

The formats themselves are [explained below](#the-formats-in-plain-words).

### Qwen4 in GGUF names

The closest is `Q8_0`: also 8-bit, also plain round-to-nearest with no importance matrix. The layout is different,
though. `Q8_0` keeps one scale per 32 weights and centres each group on zero (8.5 bits per weight); this keeps a scale
and a minimum per 128 weights (8.25). If someone needs one line: *"8-bit, like Q8_0 but in its own format, 16-bit
embedding and router, no imatrix."*

## Qwen3.8-Flash-Next

The short answer people usually want:

> **Mixed 4- and 8-bit, 4.41 bits per weight on average, 66 GiB** (plus an 8-bit n-gram table that stays on SSD).
> The routed experts - 96% of the file's parameters, but only 10 of 512 read per token - are 4-bit. Everything the model
> reads on every token is 8-bit. The token embedding and the router stay 16-bit. No calibration: plain
> round-to-nearest.

There's no single name for it, because different parts of the model get different formats on purpose. The sections
below are the long answer: what each part gets and why, what the formats are, and how much accuracy it costs.

### Where the bits go

The numbers below are read from the published `weights.strixw` itself (`inspect_strixw` prints every tensor).

| part of the model | parameters | share | format | bits per weight | size |
|---|---|---|---|---|---|
| routed experts, gate / up | 82.2 B | 64.0% | 4-bit, groups of 128 | 4.25 | 40.7 GiB |
| routed experts, down | 41.1 B | 32.0% | 4-bit, groups of 128 | 4.25 | 20.3 GiB |
| linear-attention (GDN) input projection | 1.52 B | 1.2% | 4-bit, groups of 128 | 4.25 | 0.75 GiB |
| linear-attention (GDN) output projection | 0.57 B | 0.4% | 8-bit, groups of 64 | 8.5 | 0.56 GiB |
| full attention q / k / v and output | 0.67 B | 0.5% | 8-bit, groups of 64 | 8.5 | 0.66 GiB |
| hyper-connection mixes | 0.66 B | 0.5% | 8-bit, groups of 64 | 8.5 | 0.65 GiB |
| shared expert | 0.24 B | 0.2% | 8-bit, groups of 64 | 8.5 | 0.24 GiB |
| LM head | 0.64 B | 0.5% | 8-bit, groups of 64 | 8.5 | 0.63 GiB |
| token embedding | 0.64 B | 0.5% | BF16 | 16 | 1.18 GiB |
| router | 0.06 B | 0.05% | BF16 | 16 | 0.12 GiB |
| MTP head's input projections | 0.01 B | - | 4-bit, groups of 64 | 4.5 | 0.01 GiB |
| norms, convolution, small vectors | - | - | FP32 | 32 | 0.02 GiB |
| **the weights file** | **128.4 B** | | | **4.41** | **65.9 GiB** |
| n-gram table (separate file, on SSD) | 51.2 B | | 8-bit rows, one BF16 scale per row of 160 | 8.1 | 48.3 GiB |

The vision tower is a separate file, `vision.strixw` (~0.9 GB, BF16), used for image input (on by default)
([images](images.md)).

```mermaid
flowchart LR
    subgraph file["weights.strixw - 65.9 GiB"]
        E["routed experts<br/>123 B params, 4-bit<br/>10 of 512 read per token"]
        D["dense path<br/>~3.6 B params, mostly 8-bit<br/>all read every token"]
        X["embedding + router<br/>BF16"]
    end
    T["n-gram table<br/>51 B params, 8-bit rows<br/>on SSD, a few rows per token"]
```

### Why it's split this way

Generating a token on this machine is limited by how many bytes of weights the GPU has to read, so bits cost speed
only where they're read often:

- **The routed experts** are almost the whole model, but each token uses only 10 of the 512 (plus the shared one).
  Extra bits there cost a lot of memory and little time - and they buy little: in my quantization study, putting
  the experts at 8 bits barely moved accuracy for 19-38 GiB more.
- **The dense path** - attention, the linear-attention projections, the hyper-connection mixes, the shared expert,
  the LM head - is a few GiB, and every token reads all of it. That's also where 4 bits hurt accuracy most: an
  all-4-bit layout agreed with the full model at only 194 of 242 positions, against 224 with every dense part at 8
  bits. So those get 8 bits.
- **The one exception, the linear-attention input projection,** stays at 4 bits: it's the biggest dense part (1.5 B
  parameters), and moving it to 8 bits gained only 2 positions out of 242 for about 4 ms more per token.
- **The token embedding** is a lookup - a few rows per token - so 16 bits costs memory, not speed. **The router**
  (which decides which experts run) is tiny, so it stays 16-bit.
- **The n-gram table** (51 B parameters, a hashed bigram / trigram embedding unique to this model) is also a lookup.
  It lives on SSD and is read a few rows at a time, so its bit depth costs disk, not memory or speed. At 8 bits its
  error is below the rest of the model's own noise; it's half the size of the 16-bit original.

### The formats, in plain words

- **4-bit, groups of 128 (`q4g128`)**: each weight is a whole number from 0 to 15. Every run of 128 weights along a
  row shares two 16-bit numbers, a scale and a minimum, and a weight is `code x scale + minimum`. The two shared
  numbers add 32 bits per 128 weights, so it's 4 + 0.25 = **4.25 bits per weight**. This is *asymmetric*
  quantization (the minimum lets a group's range sit anywhere, not centred on zero) - in my studies it was the most
  accurate per bit; a symmetric 4-bit format lost accuracy at every group size.
- **8-bit (`q8g64`, `q8g128`)**: the same scheme with codes 0 to 255. Groups of 64, in Flash-Next, make 8 + 0.5 =
  **8.5 bits per weight**. Groups of 128, in Qwen4, make 8 + 0.25 = **8.25**.
- **The n-gram tables** have a scale but no minimum: one per row of 160 values at 8 bits for Flash-Next (`q8`), one per
  32 values at 4 bits for Qwen4 (`s4`).
- **No calibration.** Each group's scale and minimum come from its own smallest and largest weight, and every
  weight is rounded to the nearest code - nothing is tuned on sample text. I tried calibrated 4-bit (fitting the
  rounding to activation statistics): it helped an all-4-bit layout, but stayed well below 8-bit dense parts, so the
  layout went the 8-bit route instead. Calibration may come back in a later layout.

At run time, the math is done in 32-bit floats and activations are stored in BF16. The KV cache is
8-bit by default (`kv-cache = q8`).

### How much accuracy it costs

This is Flash-Next's. From my quantization study: the original model's own forward pass in full precision, with each
weight class rounded exactly as the converter does it, compared with the full-precision outputs on three prompts
(short, long, chat):

| layout | agrees with full precision (top token, of 242 positions) | mean KL divergence |
|---|---|---|
| **this layout** | **226** | **0.028** |
| every dense part 8-bit (GDN input projection too) | 224 | 0.021 |
| all 4-bit (an earlier layout) | 194 | 0.124 |
| everything 8-bit (a ceiling - 124 GiB, doesn't fit) | 238 | - |

KL divergence measures how far the predicted next-token probabilities moved from the full-precision model's (0 =
identical). Top-1 agreement counts positions where both pick the same most-likely token. Differences of a few
positions are within the noise of three prompts.

Those numbers picked the candidates; the final choice was made by using them. I ran the candidates in real agentic
coding work, where a layout that's slightly slower but noticeably smarter wins.

### Flash-Next in GGUF names

The closest comparison is a 4-bit build that keeps every dense projection at 8 bits - Unsloth's GGUF builds of this
model split it much the same way (experts at roughly 4.5 to 6 bits, every dense projection at 8). It isn't the same format, though: GGUF's
4-bit types use their own block layouts and, in Unsloth's case, an importance matrix, so file sizes and accuracy
don't translate one to one. If someone needs one line: *"4-bit experts, 8-bit everything else, ~4.4 bits per weight
on average, no imatrix."*

### Making a different mix

The layout is a converter option, one entry per part of the model - more bits for accuracy, fewer for speed. How to
build one, and the formats it accepts: [the tools](tools.md#convert_qwen4exp---make-the-weights-file).
