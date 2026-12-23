# Memory: where it goes, what the server checks, and how to share the machine

strixite is built for one job: a Strix Halo dedicated to serving a coding agent, with long contexts and a prompt
cache that makes switching between conversations cheap. The shipped settings assume exactly that machine - headless,
128 GB, nothing else running - because that's where it's fastest, and it's how I run it.

If your Strix Halo is also your desktop, or runs another model next to strixite, it works too: you change a couple of
settings and give up some caching, or some context length. This page explains where the memory goes, what the server
does to stay out of trouble, and which settings to change for your machine.

**The short version:**

| your machine | what to do |
|---|---|
| dedicated to strixite, headless | nothing - the defaults are for you |
| also your desktop (browser, IDE, ...) | `prompt-cache-ram-margin-gib = 8` in `deploy/strix-server.conf`, and with Qwen3.8-Flash-Next also `capacity = 262144` |
| also runs another model | often nothing with Qwen4; otherwise lower `capacity` until the startup check passes - [worked example below](#another-model-next-to-strixite) |
| 96 GB instead of 128 | nothing in the settings with Qwen4, but use [these kernel parameters](#a-96-gb-machine) |
| you'd rather not think about it | `low-memory = adapt`: the server starts anyway and turns its caches down, telling you what each step costs |

## Why memory needs care on a Strix Halo

A graphics card has its own memory (VRAM). Strix Halo doesn't: the GPU and the CPU share the same 128 GB, and the
GPU's allocations come out of system memory (the kernel parameters in the Quick start's step 1 let it use nearly all
of it). That's what makes models this big fit at all - and it means the model, the operating system, your
desktop and anything else you run all draw from one pool.

The number to watch is **MemAvailable** (in `/proc/meminfo`, or the "available" column of `free -g`): how much
memory the kernel could hand out right now, counting free memory plus caches it can drop. When it gets close to
zero, things fail in ugly ways. A GPU allocation that can't be satisfied doesn't come back as a tidy "out of memory":
it shows up as driver errors, the GPU runtime crashing, or - at about 0.5 GiB - the whole machine hanging until you
power-cycle it. I've had all three. Everything on this page is about never getting there.

## Where the 128 GB goes

With the shipped settings (Qwen4-35B-A3B, `capacity = 524288`, `total-slots = 2`, `chunk = 16384`) on my machine:

| what | size | fixed or growing |
|---|---|---|
| **GPU buffers**: the weights (~36 GiB), the state of each slot, and the work buffers | 51.3 GiB | fixed at startup - nothing on the GPU grows afterwards except the K/V below |
| **one slot's K/V for a full 512k conversation** | 7.0 GiB | held back at startup but not used yet - the slots map K/V pages as conversations fill them ([below](#slots-conversations-at-once)) |
| **n-gram row cache** (`ngram-cache-rows = 8388608`) | 2.5 GiB | fixed at startup |
| **prompt cache, RAM tier** | 0 at startup, grows with use | saved conversations, a few GB each |
| **resume points** (`prompt-cache-points = 16`) | 0 at startup, grows a little | small states at message boundaries ([server.md](server.md#editing-old-messages-resume-points)); the first thing to go when memory is short |
| **the margin** (`prompt-cache-ram-margin-gib = 5`) | 5 GiB | kept free for the kernel and everything else |
| the operating system, services | a few GiB | |

That leaves **about 65 GiB of MemAvailable** right after the server loads. 7 GiB of it is held for one conversation's
K/V and 5 GiB is the margin, so the prompt cache can grow to **about 50 GiB**.

```mermaid
flowchart LR
    total["128 GB"] --> gpu["GPU buffers<br/>51.3 GiB<br/>(weights, two slots' state)"]
    total --> rows["n-gram row cache<br/>2.5 GiB"]
    total --> os["OS + services"]
    total --> avail["MemAvailable after loading<br/>~65 GiB"]
    avail --> kv["one slot's full K/V<br/>7.0 GiB, held, mapped as used"]
    avail --> tier["prompt cache RAM tier<br/>grows with use, gives memory back"]
    avail --> margin["the margin<br/>5 GiB, never used by the cache"]
```

**If you stay on Qwen3.8-Flash-Next**, its weights are about 30 GiB bigger. With the same two slots of 512k it takes
84.7 GiB of GPU buffers and a 3.0 GiB row cache, and holds 8.2 GiB for the K/V. About 32 GiB is available after loading,
which leaves the prompt cache about 19 GiB. The rest of this page works the same way for both models; the numbers are
Qwen4's unless they say otherwise.

What each one is for:

- **The context** (`capacity`): the longest conversation the server will hold. Its K/V memory no longer costs
  anything from the first token - a slot maps K/V pages as a conversation fills them, and startup holds back only
  one slot's worth at full depth (a deeper conversation is served by that slot, not by more reservations). What
  every slot costs from the start is its fixed state and work buffers, about 0.6 GiB each. A 256k context lightens
  both - the [slot recipes](#more-conversations-at-once) show measured configs.
- **The n-gram row cache**: the model has a large n-gram table (10.7 GiB) that stays on the SSD; the rows it actually
  uses are cached in RAM so a prompt reads less from disk. 8M rows (2.5 GiB) is enough for several long agent
  sessions to share. Shrinking it to 262,144 rows frees about 2.4 GiB and only costs some extra SSD reads while reading a
  prompt.
- **The prompt cache**: a coding agent sends the same long conversation again and again, a bit longer each turn,
  and often switches between conversations (the main session, a subagent, another project). Without a cache, every
  switch means reading the whole conversation again - at ~3,000 tokens/s, a 200k-token conversation is more than a
  minute. The prompt cache saves each conversation's state after a turn: a saved state is about 14 KiB per token,
  so ~1.5 GB for a 100k-token conversation and ~3 GB for 200k. Coming back to one from RAM takes
  about a second; from disk, a few seconds. RAM is the fast tier; the disk (capped at 128 GiB) holds the rest and
  survives restarts.

## The margin: what the prompt cache never touches

The prompt cache keeps MemAvailable above `prompt-cache-ram-margin-gib`. When memory gets short, the least recently
used conversations leave RAM: written to disk if they aren't there already (within the write budget), and resumed
from there next time - a slower resume, never a wrong answer. The cache checks the margin:

- **before every allocation** - a save, or a load from disk - so it never takes memory that isn't there, and
- **every second in the background**, so memory another process takes *between* requests is answered too: a build
  or test suite your agent runs, a browser tab, another model warming up. Below the margin it frees down to the
  margin plus 1 GiB, so a process that keeps growing doesn't catch it again a second later.

```mermaid
flowchart TD
    check["MemAvailable below the margin?<br/>(every allocation, and every second)"] -- no --> ok["nothing to do"]
    check -- yes --> spare["drop spare buffers first<br/>(nothing lost)"]
    spare --> still{"still below<br/>margin + 1 GiB?"}
    still -- no --> ok
    still -- yes --> lru["least recently used conversation leaves RAM"]
    lru --> disk{"already on disk,<br/>or room in the write budget?"}
    disk -- yes --> written["kept on disk:<br/>resumes in a few seconds"]
    disk -- no --> dropped["dropped:<br/>its prompt is read again if it comes back"]
    written --> still
    dropped --> still
```

**Why 5 GiB is the default:** on a dedicated machine nothing else grows, so the margin only has to cover the
kernel's own reserves, the moment between a process growing and the cache answering, and one save of a very deep
conversation (300k+ tokens is 5-6 GB) into a full RAM tier - with 4 GiB, a machine running nothing else could
still run out of memory there. Through long sessions at
512k I measured the lowest MemAvailable at 3.8-5.5 GiB, with conversations resuming from RAM in 1.2-1.4 s. In a test
where another process grabbed 0.5 GiB every second, MemAvailable dipped to 2.5 GiB for a moment before the cache
caught up and held it above the margin - that dip is exactly what the margin is there to absorb.

**Why you'd raise it:** a desktop grows in bursts - a browser opening a heavy page, an IDE indexing a project - that
can be bigger than 5 GiB at once. 8 GiB gives those bursts room without the cache having to scramble.

## The startup check

After the weights are loaded, the server measures MemAvailable and checks that it covers **the margin plus one
saved conversation at full capacity** - the biggest save it might ever have to make. The one slot's full K/V held
back for depth is subtracted from the measurement first: the server must be able to lose it to a conversation at
any time and still meet the rule. With the shipped settings the check needs 5 + 7.0 = 12.0 GiB. My dedicated machine
has 64.7 after loading, and 57.7 once the 7.0 GiB hold is set aside. The startup log says so in one line:

```
startup: memory: MemAvailable 64.7 GiB after loading (GPU buffers 51.3 GiB for 2 slots, n-gram row cache 2.5 GiB)
less 7.0 GiB held for one slot's K/V at full capacity (paged: mapped as conversations fill it) = 57.7 GiB; needs the
prompt cache's RAM margin 5.0 GiB + one state at full capacity (524,288 tokens) 7.0 GiB = 12.0 GiB
```

(The numbers here and in the examples are from my machine at these settings; your line has yours. Before v0.8.0 the
line printed the number *after* the hold and still called it MemAvailable, so don't compare the two directly.)

`low-memory` decides what happens when it doesn't fit:

- **`fail`** (the default): the server exits with status 4 and a message that says what it measured, what it needed
  and which settings would fit. With 50 GiB taken by something else it looks like this:

  ```
  fatal: not enough memory for these settings: MemAvailable 14.7 GiB after loading (...) less 7.0 GiB held for one
  slot's K/V at full capacity (...) = 7.7 GiB, short of the prompt cache's RAM margin 5.0 GiB + one state at full
  capacity (524,288 tokens) 7.0 GiB = 12.0 GiB by 4.3 GiB. To fit: free memory (another process?), or change:
  capacity = 262144 (state 3.5 GiB, at least 3.5 GiB less GPU memory), capacity = 131072 (state 1.8 GiB, at least
  5.2 GiB less GPU memory), ngram-cache-rows = 262144 (frees 2.4 GiB), ... Or set low-memory = adapt ...
  ```

  The systemd unit (`deploy/strix-server.service`) and the container's [Quadlet file](container.md) don't restart on
  status 4, so a machine that's short of memory doesn't load the weights over and over only to refuse again.

  `fail` is the default because a server that starts short of memory fails later and worse - driver faults in the
  middle of a request, then a crash - and you'd be debugging the wrong thing.
- **`adapt`**: the server starts anyway and turns its caches down, cheapest first, only as far as needed, with one
  WARNING line per step that says what it costs and how to get it back:
  1. spare export buffers off - each save maps a fresh buffer (~0.2 s instead of ~0.05 at 100-200k tokens);
  2. if you raised the margin above 5 GiB: the RAM tier off - every save goes straight to disk and other
     conversations resume from there (at the default margin the tier stays on and simply holds less);
  3. the n-gram row cache shrunk, down to 262,144 rows - more SSD reads while reading a prompt;
  4. if it's still short: the longest conversation it can still save is logged - longer ones aren't saved, and are
     read again after a switch.

  While anything is turned down, every request's block in the log carries a "performance degraded" row and
  `/health` reports `degraded`, so it doesn't go unnoticed.

## Slots: conversations at once

`total-slots` (2 by default, up to 8) is how many conversations the server runs at the same time. A slot is one
conversation's home: its state at the full context, its K/V, its MTP chain. Slots mean an agent and its subagents, or
you and the agent, without switching. When several conversations write at once, each step of all of them runs as one
batch on the GPU, so the weights are read once for all of them. That makes sharing fair, but not free: two
conversations writing at the same moment get between the same and about a third more tokens per second in total than
one alone, so each runs at roughly half to two thirds of its own speed. What slots save is waiting: neither
conversation has to finish before the other can start. [The recipe table](#more-conversations-at-once) shows how many
fit.

What a slot costs: about 0.6 GiB fixed (state and work buffers) at startup, and K/V memory only as its conversation
grows - the slot's full K/V is reserved as address space and backed page by page. Startup commits RAM for **one**
slot's K/V at full depth (the 7.0 GiB above) and lets the rest be filled in on demand, on the rule that not every
slot runs a deepest-possible conversation at once. When a slot's K/V must grow, the server frees what it can in
order - spare buffers, then the prompt cache's least recently used RAM entries (to disk, not dropped) - and only
if that isn't enough does the request fail cleanly, naming what it needed and what was free.

When another conversation takes the slot, the one that was there leaves with its pages: they go to the prompt cache
as they are - parked, no copy - and come back as the same pages when that conversation resumes. A parked
conversation counts in the RAM tier like any saved one; when the cache needs room it writes the conversation to
disk and gives its pages back, so the RAM a deep conversation used is lent to the cache again without a restart.
(A small state - a short conversation - is simply copied at the switch instead.) A conversation that continues in
its slot keeps its pages and pays nothing. Each switch maps fresh addresses, so a slot has a budget of switches
that the server renews by itself: [Long uptimes](server.md#long-uptimes-the-kv-budget).

## Recipes

Change settings in `deploy/strix-server.conf` (or add the flag, e.g. `--capacity 262144`, to the command line or the
container's arguments). The numbers below are from my machine; your startup line has yours.

### A desktop on the same machine

```
prompt-cache-ram-margin-gib = 8
```

With Qwen4 you can keep the full 512k context. The startup check then needs 8 + 7.0 = 15.0 GiB, and my machine has 57.7
left after the K/V hold. That is about 50 GiB for the desktop and the prompt cache to share, and the cache backs off
from the 8 GiB margin whenever the desktop needs more. If the desktop needs more still, `capacity = 262144` frees
another 7 GiB.

With Qwen3.8-Flash-Next, set `capacity = 262144` too: most agent sessions never go past 256k tokens, and the defaults
leave the desktop too little.

### A 96 GB machine

**With Qwen4, the default settings fit**: two conversations of 512k tokens, with room left for the prompt cache. With
Qwen3.8-Flash-Next they never did.

I don't have a 96 GB machine, so I tested this by holding 32 GiB of mine in another program, which left 87 GiB available
before the start. With the shipped settings:

| | |
|---|---|
| left after loading and the K/V hold | 25.5 GiB (the check needs 12.0) |
| room for the prompt cache, above the margin | about 20 GiB |
| speed at 32k and 120k tokens | the same as with all 128 GB: prefill 3,166 and 2,994 tokens/s, decode about 70 |
| going back to six earlier conversations of ~35k tokens each | all six still in RAM; first token in 0.4 to 0.7 s, instead of 10 to 12 s for reading them again |

The kernel parameters are different, because the ones in the Quick start are for 128 GB. A user with a 96 GB machine
ran strixite with `amdgpu.gttsize=94208` ([#8](https://github.com/shawnshekari/strixite/issues/8)), which lets the GPU
use up to 92 GiB. Use that instead of `amdgpu.gttsize=126976 ttm.pages_limit=32505856`.

If you also run a desktop on it, `capacity = 262144` frees about 7 GiB more. If you stay on Qwen3.8-Flash-Next, the
settings that worked for people are in [#8](https://github.com/shawnshekari/strixite/issues/8) and
[#13](https://github.com/shawnshekari/strixite/issues/13). If you try Qwen4 on a real 96 GB machine, I'd like to hear
how it goes.

### Another model next to strixite

Take [issue #6](https://github.com/shawnshekari/strixite/issues/6)'s setup: a 27B model taking ~23 GiB on the same
machine. "Left" is what my machine has after loading and after the K/V hold, minus those 23 GiB:

| model and settings | left | the check needs |
|---|---|---|
| **Qwen4**, defaults (2 x 512k) | 57.7 - 23 = 34.7 | 5 + 7.0 = 12.0 - **yes**, ~23 GiB to spare |
| Flash-Next, 2 x 512k | 23.8 - 23 = 0.8 | 5 + 8.3 = 13.3 - no |
| Flash-Next, `capacity = 262144` | 31.4 - 23 = 8.4 | 5 + 4.2 = 9.2 - no |
| Flash-Next, `capacity = 131072` | 36.3 - 23 = 13.3 | 5 + 2.1 = 7.1 - **yes**, ~6 GiB to spare |

So with Qwen4 the defaults fit, and what's spare goes to the prompt cache. With Flash-Next it takes a 128k context;
`ngram-cache-rows = 262144` then gives the prompt cache 2.9 GiB more. Keep the margin at 5 GiB either way.

Start the other model first, so strixite's startup check measures the memory that's really left. If the other model
grows while it runs, the background check moves strixite's saved conversations to disk to make room.

### More conversations at once

Up to eight conversations can run at once. What my machine showed at startup with Qwen4 (8-bit K/V, 8M-row cache);
"left" is after the K/V hold:

| `total-slots` x `capacity` | GPU buffers | left |
|---|---|---|
| 1 x 524288 | 50.8 GiB | 58.6 GiB |
| **2 x 524288 (default)** | **51.3** | **57.7** |
| 3 x 524288 | 51.9 | 57.5 |
| 4 x 524288 | 52.5 | 56.5 |
| 1 x 1048576 | 59.8 | 42.0 |
| 2 x 1048576 | 60.3 | 40.8 |
| 2 x 262144 | 46.8 | 65.0 |
| 8 x 262144 | 50.2 | 61.5 |
| 2 x 131072 | 44.6 | 69.2 |

All of them start cleanly; if a setting doesn't fit, startup says what would. Memory isn't what limits the number of
conversations with Qwen4, speed is: they share one forward per step, but a step with more conversations reads more
expert weights, so beyond two or three each one slows down. Eight at 256k is for many *shallow* conversations, such as
a few agents and lots of one-shots.

With Qwen3.8-Flash-Next, one slot of 512k takes 83.8 GiB, two take 84.7, three 85.6 and four 86.4.

### Not sure? Let it adapt

```
low-memory = adapt
```

The server starts with whatever fits and the WARNING lines tell you what it turned down. Once you see what it chose,
setting `capacity` yourself usually gets a better trade - a shorter context costs nothing until a conversation
reaches it, while a smaller cache costs a little on every switch.

## Checking your own machine

- **Before starting:** `free -g` - the "available" column is what's left for strixite. The defaults want about
  75 GiB available before loading, or about 110 GiB with Qwen3.8-Flash-Next.
- **At startup:** the `startup: memory:` line above - what was measured, what's needed. `journalctl --user -u
  strix-server.service` for the systemd unit, `podman logs` for the container.
- **While it runs:**
  - `curl 127.0.0.1:5300/health` - `"status": "ok"`, and a `degraded` field if adapt turned something down;
  - `curl 127.0.0.1:5300/cache` - the prompt cache: entries in RAM and on disk, bytes, hits;
  - `curl 127.0.0.1:5300/metrics` - counters, e.g. `strix_prompt_cache_ram_evicted_total` (conversations that left
    RAM for lack of memory) and `strix_prompt_cache_rejected_total` (ones that couldn't be written and were dropped);
  - the log every ten minutes while the cache is in use: `prompt cache: RAM N entries, X GB ...; MemAvailable Y GiB
    (margin 5)`.

## Disk: the prompt cache's second tier, and its write budget

The prompt cache also uses the drive the models are on. Three settings bound it:

| setting | default | what it does |
|---|---|---|
| `prompt-cache-gib` | 128 | the most saved conversations on disk, in GiB; the least recently used go first. 0 turns the prompt cache off |
| `prompt-cache-disk-free-gib` | 32 | a write never leaves less than this free on that filesystem |
| `prompt-cache-write-gib-per-hour` | 32 | the write budget: how much the cache may write per hour (0 = no limit) |

**When the cache writes.** A conversation is saved to RAM after each turn; it reaches the disk only (1) when it has
to leave RAM for lack of memory, (2) after sitting in RAM unused for `prompt-cache-idle-s` (3600 s - it stays in RAM
too, so a restart can pick it up), or (3) when the server stops cleanly, newest first. Most saves are deltas: a turn
that extends a saved conversation by up to 64k tokens (and at most a quarter of its length) stores only the new
tokens' state - ~14 KiB each - not the whole conversation again. Losing what wasn't written yet (a
power cut) only means reading that prompt again.

**The write budget** exists for SSD wear. Saved states are big (a 200k-token conversation is ~3 GB), and an agent
working through many conversations at once could otherwise keep the drive writing all day for little benefit. The
budget is a bucket: it starts full (one hour's worth), refills continuously at the hourly rate, and rules (1) and
(2) spend from it; the shutdown write is free. When it's empty, an idle write simply waits - but a conversation that
*has* to leave RAM and can't be written is dropped, and the log says so - for example:

```
prompt cache: dropped a turn entry of 95,112 tokens, 1.7 GB (saved by Request 812, last used 4 min ago)
              it had to leave RAM (MemAvailable 4.9 GiB, below the 5 GiB margin) and can't go to disk:
              the write budget is spent (0.4 of 32 GiB left this hour, needs 1.7 GB: enough in 3 min)
```

A dropped conversation isn't lost work, just time: when the agent comes back to it, its prompt is read again
(~3,000 tokens/s).

**Why 32 GiB an hour.** I measured both sides. With 64 and no delta saves, a long session wrote 240 GB in ~3 hours
for 3 conversations ever read back - wear for nothing. With 8, two deep agent sessions at once (~200k and ~95k
tokens) dropped 38 conversations in 2.3 hours, and the smaller one came back to a full re-read three times, ~55 s
each. 32 sits between: enough for two or three busy agents switching back and forth, and at most ~770 GiB a day
even if it's spent every hour - in practice far less, since the bucket only drains under memory pressure and idle
writes are mostly small deltas. Compare that with your drive's rated endurance (TBW) if you want the worst case in
years.

**When to change it:**

- **Raise it** (64, or more) if the log shows "the write budget is spent" drops while you work - typically several
  agents with long conversations, on a machine where RAM is tight (a desktop, another model). You
  trade drive writes for not re-reading prompts.
- **Lower it** (8-16) if drive wear matters more to you than an occasional re-read - one agent at a time, or a
  machine with plenty of RAM where conversations rarely have to leave it.
- **`prompt-cache-idle-s`**: lower (e.g. 600) writes idle conversations sooner - more writes, less lost to a power
  cut or a crash; higher writes less.
- **`prompt-cache-gib`**: lower if the drive is small - the cache evicts its oldest entries to stay under it;
  `prompt-cache-disk-free-gib` keeps it from ever filling the drive regardless.

**Watching it:** the log's ten-minute status lines include `write budget X of 32 GiB left this hour`;
`/metrics` has `strix_prompt_cache_bytes_written_total`, `strix_prompt_cache_writes_by_rule_total` (evict / idle /
shutdown) and `strix_prompt_cache_rejected_total{reason="budget"}` - the conversations the budget dropped. The
entries are the server's own: safe to delete while it's stopped.

## Stopping and restarting

**On a clean stop** - `systemctl --user stop`, Ctrl-C, `podman stop` - the server writes every conversation that's
in RAM but not on disk yet, newest first, then exits. This write doesn't count against the write budget; it gets up
to 40 seconds, which at NVMe speeds is tens of GB (a 1.6 GB conversation takes under a second). Whatever doesn't make
it in time is lost - never half-written: an unfinished file is deleted at the next start - and is read again when
the agent comes back to it.

**Give it the time.** A stop that kills the server before it's done cuts the write short:

- the systemd unit (`deploy/strix-server.service`) and the container's [Quadlet file](container.md) wait 90 s;
- `podman stop` and `docker stop` wait only 10 s before killing it - start the container with `--stop-timeout 90`
  (the [container guide's](container.md) `podman run` line has it), or stop it with `podman stop -t 90 strixite`.

**What isn't written:** a one-shot request - a single message with no tools, the kind a script sends - is kept in
RAM only and never written; it isn't part of a conversation that will come back. A crash or a power cut writes
nothing. (A lost GPU context - the server exiting with status 3 so a supervisor restarts it - still writes what it
has in RAM first; the cache lives in host memory.)

**After a restart** the RAM tier is empty, and each saved conversation comes back from disk the first time the
agent sends it - a few seconds instead of re-reading it - and lives in RAM again from then on. Saved conversations
only fit the model and settings they were made with: entries from other weights, another activation type, MTP
switched on or off, or another `rope-yarn-factor` are deleted at startup. Changing `capacity`, the margin or the
budgets keeps them.

## Symptoms

| you see | it means | try |
|---|---|---|
| the server exits with status 4 right after loading | the startup check failed | the fixes in the message, or stop whatever else is using memory |
| "performance degraded" in every request's log block, `degraded` in `/health` | `low-memory = adapt` turned something down | the startup WARNING lines name each step and how to get it back |
| "below the 5 GiB margin between saves (another process grew)" in the log | something else grew and conversations moved to disk | fine now and then; often means the margin or `capacity` is too tight for this machine |
| "dropped a ... entry" warnings | a conversation had to leave RAM and couldn't be written (write budget or disk space) | it's read again when it comes back; if the reason is the budget and it happens a lot, raise `prompt-cache-write-gib-per-hour` ([Disk](#disk-the-prompt-caches-second-tier-and-its-write-budget)) |
| switching conversations is slow | they're coming back from disk, not RAM | more free memory, or a lower `capacity` to leave the cache more room |
| driver errors, `hipErrorOutOfMemory`, a crash, a hang | the machine ran out of memory | check the kernel parameters (Quick start step 1), then this page - the defaults assume nothing else is running |
| a long conversation suddenly reads its whole prompt again; the log's `resume` line says the prompt differs "in message 1" (the system prompt) | the client changed the start of the prompt - usually its tool list (a tool or MCP server switched on or off) or a date in its system prompt | nothing on the server side; keep the tool set fixed during a long conversation ([why](#when-the-client-changes-the-start-of-the-prompt)) |

### When the client changes the start of the prompt

A saved conversation can only be resumed up to the first token where the new prompt differs from it: every later
token's state was computed from everything before it, so a change near the start makes all of it stale. Chat clients
put the tool definitions (and often the date) in the system prompt, at the very start. Switch a tool or an MCP server on
or off in the middle of a long conversation, and the next request is a different prompt from token ~4,000 on - the
server reads all of it again. From my own testing: a 185k-token conversation went from 21 tools to 26 between two turns,
and that turn's first token took 118 s instead of about one; the turn after it resumed normally.

The log says so in the request's block:

```
resume      none: no saved state is a prefix of this prompt - all 185,338 tokens prefilled
resume      lost 4,178 tokens
            the prompt differs from the prompt cache's system-prefix entry (RAM) (4,412 tokens) at token 4,178, in message 1 of 45 (the system prompt, tokens 0-6,222)
```

No server can avoid that and still give the same answers. What helps is on the client side: pick the tools and MCP
servers before a long conversation starts and leave them, or start a new conversation when you change them.
