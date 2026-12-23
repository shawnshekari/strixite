# The tools

Besides the server, strixite comes with four small command-line tools. You don't need any of them to run strixite -
the [Quick start](../README.md#quick-start) downloads ready-made weights. They're here for two reasons: to let you
**make the weights yourself** from the original model (no need to trust my files, or to wait for a ~47 GiB download
if you already have the original), and to let you **check** a weights file.

| tool | in one line |
|---|---|
| `inspect_strixw` | look inside a weights file and check it isn't damaged |
| `convert_qwen4exp` | turn the original model into strixite's weights file |
| `convert_ngram_table` | pull the model's big n-gram table out into its own file |
| `transcode_ngram_table` | shrink that table (8-bit or 4-bit rows) |

All four are built along with the server (`cmake --build --preset strix`) and end up in `build/strix/`.

## Already have the original model? Make the weights yourself

If you've already downloaded [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) - the original
~106 GiB checkpoint - you can build exactly the files strixite runs, instead of downloading them again. The same
binaries build [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)'s files too - see
[The same steps for Qwen3.8-Flash-Next](#the-same-steps-for-qwen38-flash-next) below.

**What happens, in plain words:** the original model stores every number in 16 bits. strixite's weights store most
of them in 4 or 8 bits, already arranged the way its GPU code reads them. The tools read the original once, shrink
and rearrange it, and write the result where the server looks for it.

```mermaid
flowchart LR
    Q["original model<br/>~106 GiB, 16-bit"] --> C1["convert_qwen4exp<br/>--vision"] --> W["weights.strixw<br/>35.0 GiB"]
    C1 --> VI["vision.strixw (image input)<br/>0.83 GiB"]
    Q --> C2["convert_ngram_table"] --> T16["n-gram table, 16-bit<br/>~38 GiB (temporary)"]
    T16 --> C3["transcode_ngram_table<br/>--dtype s4"] --> T4["ngram.table, 4-bit rows<br/>10.7 GiB"]
    W --> V["inspect_strixw --verify"]
```

**How long it takes:** under 4 minutes in all for Qwen4 on my Strix Halo with a fast NVMe drive: 70 seconds for the
weights and the vision tower, 93 for the full n-gram table and 56 to shrink it. Checking the finished weights file with
`inspect_strixw --verify` takes another 20. A slower drive takes longer, since most of the work is reading and writing.

**Disk space:** you need room for the original (~106 GiB), the results (~47 GiB) and, for a few minutes, the temporary
16-bit table (~38 GiB, deleted at the end).

The server looks for its files under `~/models/strix-infer`, so the steps below put everything there. Run them from
your strixite folder:

```sh
M=~/models/strix-infer
GIT=$(git rev-parse --short HEAD)    # recorded inside the files, so you can tell later what made them

# 0. The original model, if it isn't there yet (skip if you have it - or point --src at where yours is)
hf download Qwen/Qwen4-35B-A3B --local-dir $M/Qwen4-35B-A3B

# 1. The weights (the layout I publish and serve), and the vision file for image input
build/strix/convert_qwen4exp --src $M/Qwen4-35B-A3B --out $M/converted/Qwen4-35B-A3B.q8 --git $GIT --layout default=q8g128 --vision

# 2. The n-gram table, first at full precision ...
build/strix/convert_ngram_table --src $M/Qwen4-35B-A3B --out $M/converted/Qwen4-35B-A3B.ngram --git $GIT

# 3. ... then shrunk to 4-bit rows, and the temporary full-precision copy removed
build/strix/transcode_ngram_table --in $M/converted/Qwen4-35B-A3B.ngram/ngram.table --out $M/converted/Qwen4-35B-A3B.ngram-s4 --dtype s4 --git $GIT
rm -r $M/converted/Qwen4-35B-A3B.ngram

# 4. Check the weights file
build/strix/inspect_strixw $M/converted/Qwen4-35B-A3B.q8/weights.strixw --verify
```

The tokenizer and the two config files the server needs are already in your copy of the original model. If that
copy is in `~/models/strix-infer/Qwen4-35B-A3B`, the server finds them on its own; if it lives somewhere else, set
`tokenizer` and `generation-config` to its `tokenizer-compat/tokenizer.json` and `generation_config.json` in
`deploy/strix-server.conf`. Then start the server as in the Quick start.

Each tool prints what it's doing as it goes and checks its own output before it finishes - the converter re-reads
the whole file it wrote, the table tools re-read a sample of rows and compare them with the original.

### The same steps for Qwen3.8-Flash-Next

If you've already downloaded [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) - the
original ~360 GB checkpoint - you can build exactly the files strixite runs in about a quarter of an hour, instead of
downloading them again.

```mermaid
flowchart LR
    Q["original model<br/>~360 GB, 16-bit"] --> C1["convert_qwen4exp<br/>~5 min"] --> W["weights.strixw<br/>66 GiB"]
    Q --> C2["convert_ngram_table<br/>~3 min"] --> T16["n-gram table, 16-bit<br/>95 GiB (temporary)"]
    T16 --> C3["transcode_ngram_table<br/>~3 min"] --> T8["ngram.table, 8-bit<br/>48 GiB"]
    W --> V["inspect_strixw --verify"]
```

Times are from my machine (Strix Halo, fast NVMe); a slower drive takes longer, since most of the work is reading and
writing. You need room for the original, the results (~114 GiB) and, for a few minutes, the temporary 16-bit table
(95 GiB, deleted at the end).

The server reads the number of experts per layer from the converted weights rather than assuming the 512 this model
ships with, so a checkpoint of the same architecture with fewer experts per layer (an expert subset made by a
slicing tool) converts and loads as it is. Whether such a checkpoint is any good is another question: that depends
entirely on how the subset was chosen, and nothing here measures it for you. Thanks to @ajaxdude (#35).

The server looks for its files under `~/models/strix-infer`, so the steps below put everything there. Run them from
your strixite folder:

```sh
M=~/models/strix-infer
GIT=$(git rev-parse --short HEAD)    # recorded inside the files, so you can tell later what made them

# 0. The original model, if it isn't there yet (skip if you have it - or point --src at where yours is)
hf download Qwen/Qwen3.8-Flash-Next --local-dir $M/Qwen3.8-Flash-Next

# 1. The weights (the same layout I publish and serve)
build/strix/convert_qwen4exp --src $M/Qwen3.8-Flash-Next --out $M/converted/Qwen3.8-Flash-Next.U-gdn_in-g128 --git $GIT \
  --layout exp_gu=q4g128,exp_down=q4g128,sh_gu=q8g64,sh_down=q8g64,gdn_in=q4g128,gdn_out=q8g64,attn_qkv=q8g64,attn_o=q8g64,hc_down=q8g64,hc_up=q8g64,ple_kv=q8g64,lm_head=q8g64,mtp_fc=q4g64,embed=bf16

# 2. The n-gram table, first at full precision ...
build/strix/convert_ngram_table --src $M/Qwen3.8-Flash-Next --out $M/converted/Qwen3.8-Flash-Next.ngram --git $GIT

# 3. ... then shrunk to 8 bits, and the temporary full-precision copy removed
build/strix/transcode_ngram_table --in $M/converted/Qwen3.8-Flash-Next.ngram/ngram.table \
  --out $M/converted/Qwen3.8-Flash-Next.ngram-q8 --dtype q8 --git $GIT
rm -r $M/converted/Qwen3.8-Flash-Next.ngram

# 4. Check the weights file
build/strix/inspect_strixw $M/converted/Qwen3.8-Flash-Next.U-gdn_in-g128/weights.strixw --verify
```

The tokenizer and the two config files the server needs are already in your copy of the original model. If that
copy is in `~/models/strix-infer/Qwen3.8-Flash-Next`, the server finds them on its own; if it lives somewhere else,
set `tokenizer` and `generation-config` to its `tokenizer.json` and `generation_config.json` in
`deploy/strix-server.conf`. Then start the server as in the Quick start.

## inspect_strixw - look inside a weights file

**In plain words:** a weights file is one big file full of numbers. This tool shows you what's in it - which model,
how it was made, every piece inside - and, if you ask, checks every piece against the fingerprint stored with it, so
you know nothing got damaged in a download or on disk.

```sh
build/strix/inspect_strixw ~/models/strix-infer/converted/Qwen4-35B-A3B.q8/weights.strixw
build/strix/inspect_strixw ~/models/strix-infer/converted/Qwen4-35B-A3B.q8/weights.strixw --verify
```

The first prints the header - format version, model, the layout of every weight class, which converter made it and
when - and then one line per tensor. `--verify` re-reads the whole file and re-computes every piece's hash
(`--threads N` to use more cores; it reads at several GB/s on a fast drive). Flash-Next's file is
`~/models/strix-infer/converted/Qwen3.8-Flash-Next.U-gdn_in-g128/weights.strixw`, and the same commands work on it.

## convert_qwen4exp - make the weights file

**In plain words:** this is the main converter. It reads the original model - Qwen4-35B-A3B or Qwen3.8-Flash-Next,
the same binary for both - and writes one file, `weights.strixw`, with every number already shrunk to the size
strixite uses and arranged the way its GPU code reads it - so when the server starts, it just loads the file into
memory and goes. With `--vision` it writes a second file, `vision.strixw`, next to it.

```sh
build/strix/convert_qwen4exp --src ORIGINAL_MODEL_DIR --out OUTPUT_DIR --git HASH --layout LAYOUT
```

- `--src` - the folder of the original model (its `.safetensors` files and `config.json`).
- `--out` - where to write `weights.strixw` (and a `convert.log` of everything it did). `--vision` puts
  `vision.strixw` next to it.
- `--git` - any short label; I use the strixite commit, so the file records what made it.
- `--layout` - how many bits each kind of weight gets. The Qwen4 steps use `default=q8g128`: every weight class at
  8 bits in groups of 128, the embedding at 16 bits - the layout I publish and serve for Qwen4. The Flash-Next
  steps use a mix: 4 bits for the 512 experts (most of the model, but each word uses only a few), 8 bits for the
  parts every word reads. Leave it out and you get an older all-4-bit layout that is faster but noticeably less
  accurate. Every part, its format and why: [What quant is this?](weights.md).
- `--vision` - also write `vision.strixw`, the file image input reads (the Qwen4 steps use it).
- `--threads N` - how many cores to use. `--plan` prints what it would write, without writing anything.

## convert_ngram_table - pull out the n-gram table

**In plain words:** one layer of the model has a gigantic lookup table - 51 billion numbers in Flash-Next, about 20
billion in Qwen4 - that is used a few rows at a time. strixite keeps it as its own file on your SSD and reads only
the rows it needs, rather than holding it in memory. This tool copies the table out of the original model into that
file, unchanged.

```sh
build/strix/convert_ngram_table --src ORIGINAL_MODEL_DIR --out OUTPUT_DIR --git HASH
```

It writes `OUTPUT_DIR/ngram.table` at full precision - about 95 GiB for Flash-Next, about 38 GiB for Qwen4
(160,003,584 rows of 128 values) - then reads back a sample of rows and compares them with the original.

## transcode_ngram_table - shrink the table

**In plain words:** the full-precision table is big - 95 GiB for Flash-Next, about 38 GiB for Qwen4 - and its
numbers are all tiny, so storing each row in fewer bits, with one shared scale, loses little. That smaller file is
the one strixite uses: 8-bit rows for Flash-Next, 4-bit rows for Qwen4.

```sh
build/strix/transcode_ngram_table --in FULL_TABLE --out OUTPUT_DIR --dtype s4 --git HASH
```

- `--dtype q8` - 8-bit rows with a scale per row: what strixite uses for Flash-Next. The rows come out within about
  0.7% of the originals, and the file halves (95 GiB to 48 GiB).
- `--dtype s4` - symmetric 4-bit rows with a 16-bit scale per 32 values: what strixite uses for Qwen4. The median
  row's error is about 9.6% of the row's size, and the file shrinks from about 38 GiB to 10.7 GiB.
- `fp8` is also there - one scale for the whole table - but it's less accurate and I don't use it.
- It prints a line of statistics at the end: how far the shrunk rows are from the originals (median, 99th
  percentile, worst).

## Why the converters are included at all

Most people will just download the weights. I ship the converters anyway because:

- **You can check my work.** Anyone with the original model can rebuild the files and compare - nothing hidden
  between Qwen's release and what strixite runs.
- **You can try other layouts.** More bits for more accuracy, fewer for speed - `--layout` decides, per kind of weight.
- **It's the spirit of the license.** strixite is AGPL-3.0: you should be able to rebuild everything you run.
