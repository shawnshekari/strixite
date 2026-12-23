# Images

strixite takes images in chat requests, the way the OpenAI API sends them: an `image_url` content part in a user
message. The [Responses API](server.md#the-responses-api) takes them too, as `input_image` parts. It's on by default
and costs nothing when no image is sent.

## What it needs

Two files from the weights repo that earlier versions didn't use, one set per model: `vision.strixw` (the vision
encoder) next to the model's `weights.strixw` - `converted/Qwen4-35B-A3B.q8/vision.strixw` (0.83 GiB) for
Qwen4-35B-A3B, `converted/Qwen3.8-Flash-Next.U-gdn_in-g128/vision.strixw` (~0.9 GB) for Flash-Next - and the
checkpoint's `preprocessor_config.json` in the model's own folder (`Qwen4-35B-A3B/` or `Qwen3.8-Flash-Next/`). The
downloads on the [Upgrading](upgrading.md) page have both, and so does any Flash-Next download from v0.3 on. If you
downloaded before v0.3, run the same `hf download` command again - it fetches only the new files.

If either file is missing the server refuses to start and names it - it never quietly serves text only. To run text
only instead, set `vision = off` in `strix-server.conf` (or start with `--vision off`): image parts are then a 400 and
nothing extra is loaded.

## What it accepts

| | |
|---|---|
| formats | PNG, JPEG, WebP, GIF (the first frame), BMP, TGA |
| colors | RGB; grayscale and transparency are converted the way the model's own image processor does it - gray copied to all three channels, transparency dropped (not blended onto a background) |
| how they arrive | `data:` URLs only (`data:image/png;base64,...`). The server never fetches a remote URL |
| where | user messages; several images per message and per conversation are fine. On Flash-Next, images in system or assistant messages are a 400; on Qwen4 every message role renders image parts |
| not supported | video, HEIC / AVIF, TIFF, SVG - each is a 400 that says what it got |

## Size and cost

Each image is resized to a multiple of 32 pixels on each side, keeping its shape, with the same bicubic,
antialiased filter the model's processor uses. Images larger than about 2.1 megapixels are scaled down to fit -
8,192 patches of 16 x 16, so a 1920 x 1080 screenshot is read as 1920 x 1088 and a 4K image is halved - and images
below 65,536 pixels (256 x 256) are scaled up, the processor's own rule. Every 32 x 32 pixels become one token of
the prompt: a 1080p screenshot is about 2,000 tokens, a 448 x 448 image about 200.

The vision encoder runs once per new image (about 0.2 s for a small image, 0.9 s for a full-size screenshot -
measured on Flash-Next's tower; both models use the same tower architecture, so the numbers carry over), then the
image's tokens go through the model like any other prompt. Follow-up turns in the same conversation reuse them from
the prompt cache, so a screenshot is paid for once, not every turn. From v0.4.0 the server also remembers each image
it has already decoded, so an agent that resends 20 screenshots with every step no longer decodes them all again: in
my test (20 known near-full-size screenshots + 1 new, on Flash-Next) image preparation went from 1.76 s to 0.07 s
per request.

With more than one slot, a conversation that has held an image takes its decode steps on its own rather than in the
step the other conversations share (image positions aren't the plain kind a shared step takes); the others still
share. Since v0.6.0 that's what happens - before, such a step failed both requests. And since v0.8.0 an image request
runs on any slot: every slot keeps its own image positions, so the engine picks a slot for an image request by the
same rules as a text one - before, image requests all waited for the first slot, so a second conversation carrying
an image could not start while the first slot was busy.

Decoding and resizing an image takes up to a few hundred MB of RAM while it runs. `vision-preprocess-limit` (default
2) is how many images may do that at once; an image request past the limit gets a 503 that says to retry, instead of
pushing the machine into a low-memory stall.
