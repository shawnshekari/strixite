# Upgrading to v0.8.0

v0.8.0 changes strixite's default model from Qwen3.8-Flash-Next to Qwen4-35B-A3B, Qwen's official weights under the
Apache 2.0 license. Nobody is forced to switch: Flash-Next keeps working with the files you already downloaded - no
new download, no conversion.

Also new in v0.8.0: an OpenAI Responses API endpoint at `/v1/responses`, which works over both HTTP and WebSocket.

## Which one do you want?

Qwen4 needs a download of about 47 GiB. Flash-Next needs nothing new: if you already run strixite, its files are
already on your disk. Either way you get everything else v0.8.0 brings.

- **[Move to Qwen4](#move-to-qwen4)** - take the new default model.
- **[Stay on Flash-Next](#stay-on-flash-next)** - keep running Qwen3.8-Flash-Next on v0.8.0.

## Move to Qwen4

### 1. Download the Qwen4 files

Do this first, while the old server still runs - the download is the slow part, and the server doesn't need to stop
for it. The files come from
[`wemoh/Qwen4-35B-A3B-strixw`](https://huggingface.co/wemoh/Qwen4-35B-A3B-strixw), about 47 GiB, into the same
folder as everything else:

```sh
pip install -U huggingface_hub   # provides the `hf` command, if you don't have it
hf download wemoh/Qwen4-35B-A3B-strixw --local-dir ~/models/strix-infer
(cd ~/models/strix-infer && sha256sum -c sha256-qwen4.txt)
```

The `sha256sum` command checks the download against the published checksums: every line should end in `OK`. The
Qwen4 files sit next to the Flash-Next files in that folder - the two models don't share model files, so both sets
stay whole.

### 2. Update and restart

How you run strixite decides which of these four to follow.

#### Built from source

```sh
git pull
cmake --build --preset strix
```

If git reports a conflict or refuses to update, you edited `deploy/strix-server.conf`;
[Things that may surprise you](#things-that-may-surprise-you) explains what to do.

The updated `deploy/strix-server.conf` is Qwen4's settings file now, so starting the server as usual serves Qwen4:

```sh
build/strix/strix_server --config deploy/strix-server.conf
```

#### systemd user service

The unit (`deploy/strix-server.service`) serves the checkout's `deploy/strix-server.conf` - Qwen4's settings after
the update - so there is nothing extra to point it at:

```sh
git pull
cmake --build --preset strix
systemctl --user daemon-reload
systemctl --user restart strix-server
```

The `daemon-reload` covers the unit file itself changing in the update. It only helps if systemd uses the checkout's
own file, which is what `systemctl --user link` sets up. `systemctl --user cat strix-server` shows the file in use on
its first line. If that is a copy you made, or you edited the checkout's file, take the new
`deploy/strix-server.service` and put your paths back: the old one still names the Flash-Next weights, which don't
work with Qwen4's settings. Logs: `journalctl --user -u strix-server.service`.

#### podman or docker

```sh
podman pull ghcr.io/shawnshekari/strixite:v0.8.0
podman rm -f strixite
podman run -d --name strixite \
  --device /dev/kfd --device /dev/dri \
  --group-add keep-groups \
  --security-opt seccomp=unconfined \
  --security-opt label=disable \
  -p 5300:5300 \
  -v ~/models/strix-infer:/models \
  --stop-timeout 90 \
  ghcr.io/shawnshekari/strixite:v0.8.0
```

This is the [container guide](container.md)'s step 3 command with the `:v0.8.0` tag; the v0.8.0 image serves Qwen4
by default. With docker, use `--group-add render --group-add video` instead of `--group-add keep-groups`.

#### Quadlet

A Quadlet file is podman's way of turning a container into a systemd service (the
[container guide's](container.md#5-start-it-at-boot-optional) step 5). Change its `Image=` line to
`ghcr.io/shawnshekari/strixite:v0.8.0`, then:

```sh
systemctl --user daemon-reload
systemctl --user restart strixite
```

### 3. Change the client's model name

In any OpenAI-compatible client, ask for `qwen4-35b-a3b` (Flash-Next was `qwen3.8-flash-next`). The address and the
API stay the same.

## Stay on Flash-Next

Flash-Next keeps working in v0.8.0 with the files you already downloaded: no new download, no conversion. Its
settings moved into a file of their own - `deploy/strix-server-flash-next.conf` in the source,
`/opt/strixite/strix-server-flash-next.conf` in the image - because the default settings file now belongs to Qwen4.

### 1. Nothing to download

The Flash-Next files are already where they were. (To re-check them:
`(cd ~/models/strix-infer && sha256sum -c sha256.txt)`.)

### 2. Update and restart, pointing at Flash-Next

#### Built from source

```sh
git pull
cmake --build --preset strix
build/strix/strix_server --config deploy/strix-server-flash-next.conf
```

The only difference from the Qwen4 command is the `--config` file.

#### systemd user service

The unit's defaults now serve Qwen4, so point it back at the Flash-Next files with a drop-in - a small file that
overrides part of a unit without editing the unit itself. Open one with `systemctl --user edit strix-server` and
save this in it (these paths assume a checkout at `~/src/strix-infer` - use your own checkout's path):

```ini
[Service]
Environment=STRIX_CONFIG=%h/src/strix-infer/deploy/strix-server-flash-next.conf
Environment=STRIX_WEIGHTS=%h/models/strix-infer/converted/Qwen3.8-Flash-Next.U-gdn_in-g128/weights.strixw
```

The first line picks the Flash-Next settings file; the second names the Flash-Next weights file to serve. If you run
your own copy of the unit file, replace it with the new `deploy/strix-server.service` first and put your paths back,
because the old one doesn't read `STRIX_CONFIG`. Then:

```sh
systemctl --user daemon-reload
systemctl --user restart strix-server
```

#### podman or docker

Add `--entrypoint strix_server` before the image name, and `--config /opt/strixite/strix-server-flash-next.conf`
after it:

```sh
podman pull ghcr.io/shawnshekari/strixite:v0.8.0
podman rm -f strixite
podman run -d --name strixite \
  --device /dev/kfd --device /dev/dri \
  --group-add keep-groups \
  --security-opt seccomp=unconfined \
  --security-opt label=disable \
  -p 5300:5300 \
  -v ~/models/strix-infer:/models \
  --stop-timeout 90 \
  --entrypoint strix_server \
  ghcr.io/shawnshekari/strixite:v0.8.0 \
  --config /opt/strixite/strix-server-flash-next.conf
```

With docker, use `--group-add render --group-add video` instead of `--group-add keep-groups`.

#### Quadlet

Add two lines to the `[Container]` section of the Quadlet file:

```ini
Entrypoint=strix_server
Exec=--config /opt/strixite/strix-server-flash-next.conf
```

`Entrypoint=` needs podman 5.0 or newer; on older ones, use `PodmanArgs=--entrypoint strix_server` instead of the
`Entrypoint=` line. Then:

```sh
systemctl --user daemon-reload
systemctl --user restart strixite
```

### 3. The client's model name is unchanged

Keep asking for `qwen3.8-flash-next`.

## Things that may surprise you

- **The prompt cache belongs to one model.** The prompt cache - the conversations the server saves in RAM and on
  disk so an agent can pick one up without reading it again - holds entries only for the model that made them. After
  a switch the old entries are dropped, so the first message in each old conversation is read again from the start:
  the first return to an old conversation is slower, and after that it's cached again. The chats in your client are
  not affected - nothing is lost, only the saved state.
- **Missing files stop the server at startup.** If the Qwen4 files aren't there, the server stops, names the missing
  file, and points at this page - so it's never a silent failure.
- **`:latest` moved.** `:latest` now pulls v0.8.0 and expects the Qwen4 files. A pinned tag such as `:v0.7.1`
  doesn't change: it keeps serving Flash-Next exactly as it did.
- **You may have edited `deploy/strix-server.conf`.** If so, git reports a conflict or refuses to update when you
  pull. Save your copy, take the new file, and put your changes back. Some values belong to the model rather than to
  you, and must not be carried from Flash-Next to Qwen4: `model-id`, `rope-yarn-factor` (2 for Flash-Next, 1 for
  Qwen4), `mtp-draft` (7 for Flash-Next, 3 for Qwen4), and any weights, n-gram, tokenizer or generation-config
  paths. The file each model ships with already has the right ones.
- **One conversation of up to 1M tokens is possible.** The default shape is unchanged - two conversations at once,
  each up to 512k tokens - but Qwen4 can also run a single conversation of up to 1M tokens: `capacity = 1048576`
  (the longest conversation the server holds) and `total-slots = 1` (how many run at once);
  [Memory](memory.md#slots-conversations-at-once) explains the trade.

## Going back to v0.7.1

Going back means v0.7.1 with the Flash-Next files - which is why they're worth keeping until you're happy with
Qwen4.

**Built from source:**

```sh
git checkout v0.7.1
cmake --build --preset strix
```

If you run the systemd unit and added the Flash-Next drop-in above, take its two lines out again with
`systemctl --user edit strix-server` - v0.7.1 has no Flash-Next settings file to point at, and serves Flash-Next by
default. With or without a drop-in, reload the unit and restart:

```sh
systemctl --user daemon-reload
systemctl --user restart strix-server
```

**podman or docker:** run the `:v0.7.1` image instead:

```sh
podman pull ghcr.io/shawnshekari/strixite:v0.7.1
podman rm -f strixite
podman run -d --name strixite \
  --device /dev/kfd --device /dev/dri \
  --group-add keep-groups \
  --security-opt seccomp=unconfined \
  --security-opt label=disable \
  -p 5300:5300 \
  -v ~/models/strix-infer:/models \
  --stop-timeout 90 \
  ghcr.io/shawnshekari/strixite:v0.7.1
```

**Quadlet:** put the `Image=` line back to `ghcr.io/shawnshekari/strixite:v0.7.1`, remove the lines you
added for Flash-Next (`Entrypoint=` or `PodmanArgs=--entrypoint strix_server`, and `Exec=`), then `systemctl --user daemon-reload && systemctl --user restart strixite`.

## Freeing the space

Once you're sure about Qwen4, the Flash-Next files take about 115 GiB between them. Deleting them frees that space
- and removes the way back, because v0.7.1 needs them:

```sh
rm -rf ~/models/strix-infer/Qwen3.8-Flash-Next \
       ~/models/strix-infer/converted/Qwen3.8-Flash-Next.U-gdn_in-g128 \
       ~/models/strix-infer/converted/Qwen3.8-Flash-Next.ngram-q8
```

The three are the Flash-Next checkpoint, its converted weights file, and its n-gram table.
