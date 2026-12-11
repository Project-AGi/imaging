# Imaging

AIVA's raster painting capability. The `aiva-imagegen` Python package provides
a client for the local MossInfer `moss-server` sidecar and registers the `image`
action with [Canvas](https://github.com/Project-AGi/canvas).

This package is a library and CLI, not a ROS node. The Telepathy receptor imports
it when drawing needs raster painting. Canvas remains usable without Imaging.

## Install and use

Install Canvas first, then install this checkout into the same environment:

```sh
python -m pip install -e ../canvas
python -m pip install -e .
imagegen check
imagegen paint "a foggy harbour at dawn" -o painting.png
```

`imagegen check` verifies the sidecar executable and required weights; it does
not generate an image. The model weights and MossInfer binary are separate
installations and are not included here.

Set `MOSS_PAINT_SERVER_BIN` and `MOSS_PAINT_WEIGHTS_ROOT` for their local paths.
Optional settings include `MOSS_PAINT_DEVICE` (default `1`),
`MOSS_PAINT_VRAM_MIB` (default `4096`), and `MOSS_PAINT_TIMEOUT_SECONDS`
(default `300`). `MOSS_PAINT_RELEASE=1` releases GPU memory after a painting.

The current integration's subprocess tests live with the Telepathy receptor;
they emulate the sidecar protocol without CUDA or model weights. Actual image
quality, VRAM usage and CUDA compatibility require a local generation run.

## MossInfer models

MossInfer needs one model bundle folder (configs/tokenizer) plus component
files. The paths below are the layout this checkout was measured with
(`MOSS_PAINT_WEIGHTS_ROOT=/opt/agi/models/mossimage`); all are from
`Comfy-Org/MOSS-Image` (`24147db`), engine 2.3.0 (ABI 1, protocol 2).

| Component | File (local path under `mossimage/`) | Size | Flag | Role |
|---|---|---|---|---|
| Model bundle | `sft/` (`model_index.json`, `transformer/`, `text_encoder/`, `tokenizer/`, `vae/` configs, scheduler) | ~20 MB | `--model` | architecture + tokenizer + scheduler config |
| DiT | `comfy/diffusion_models/moss_image_sft_int8_convrot.safetensors` | 5,413,698,958 B (5.04 GiB) | `--dit`, `--tier high` | SFT diffusion transformer, INT8 ConvRot |
| Text encoder | `comfy/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors` | 7,343,591,088 B (6.84 GiB) | `--te` | Qwen3.5-9B, W4A8 GPTQ (INT8 ConvRot earlier: 9.75 GB) |
| VAE | `comfy/vae/flux2-vae.safetensors` | 336,211,292 B (313 MiB) | `--vae` | FLUX.2 VAE, decoder **and** encoder (needed for img2img/inpaint) |
| Distill bundle | `distill-8step/lora.safetensors` | 1,189,176,800 B (1.11 GiB) | `--distill` | 8-step DMD LoRA |
| Distill bundle | `distill-8step/time_embedding.safetensors` | 41,017,896 B (39 MiB) | `--distill` | step embedder (fp32) |
| Distill bundle | `distill-8step/dataspace.safetensors` | 65,728 B (64 KiB) | `--distill` | data-space sampler params |
| Edit LoRA | `loras/moss_image_edit_lora_rank_64_bf16.safetensors` | 297,382,216 B (284 MiB) | `--lora` + `--reference` | Moss-Image-Edit reference adapter |
| Turbo LoRA (4-step) | `loras/moss_image_sft_4step_v2.0_rank1.safetensors` | 9,377,240 B (9 MiB, fp32) | `--lora` + `--steps 4` | rank-1 truncation of `akhaliq/MOSS-Image-SFT-4-steps` v2.0 (Euler-native) |
| Turbo LoRA (3-step) | `loras/moss_image_sft_3step_v1.0_rank1.safetensors` | 9,377,240 B (9 MiB, fp32) | `--lora` + `--steps 3` | draft variant; same settings as the 4-step |

Optional files: `comfy/vae/flux2-vae_small.safetensors` (249,521,340 B,
decoder-only variant, ~80 MB smaller) and the bf16 bundle (DiT 10.16 GB,
TE 19.3 GB) for `--tier reference`. The Python client's `available()` requires
the bundle, DiT, TE, VAE and both `distill-8step/lora.safetensors` +
`time_embedding.safetensors`.

`moss-infer` also recognises INT4 ConvRot / NVFP4 DiTs for `--tier turbo`, but
no INT4 SFT file exists and NVFP4 needs an RTX 50; `moss-infer quantize` emits
only INT8 ConvRot or NVFP4. On RTX 30 use INT8 + `high`.

## Lowest-VRAM generation

`min_memory` streams the DiT and the text encoder, so the device peak stays
near 2 GiB even though the files are 12 GiB combined. Device selection is via
`CUDA_VISIBLE_DEVICES`; the engine then uses index 0 of the visible set.

```sh
CUDA_VISIBLE_DEVICES=1 ~/mossinfer/current/bin/moss-infer generate \
  --model  /opt/agi/models/mossimage/sft \
  --dit    /opt/agi/models/mossimage/comfy/diffusion_models/moss_image_sft_int8_convrot.safetensors \
  --te     /opt/agi/models/mossimage/comfy/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors \
  --vae    /opt/agi/models/mossimage/comfy/vae/flux2-vae.safetensors \
  --distill /opt/agi/models/mossimage/distill-8step \
  --tier high --mode min_memory --vram-budget 3 --te-host-pin off \
  --prompt "a red fox in snow" --size 512x512 --seed 42 \
  -o fox.png --json-report fox.json
```

- `--vram-budget 3` leaves headroom on a 4 GB card; the measured 512² peak is
  1.72 GiB (sampled 1.84 GiB including the CUDA context).
- `--te-host-pin off` keeps host-pinned memory low; `min_memory` already keeps
  host private RSS near 1.1 GiB.
- `--distill` resolves 8 steps / CFG 1. A distill bundle's data-space
  sampler cannot start from an image: when adding `--init-image` or `--hires`,
  pass `--sampler euler` (or another sampler) **after** `--distill`.
- The Python client uses the same profile by default (`mode=min_memory`,
  `tier=high`, `MOSS_PAINT_VRAM_MIB=4096`), spawning with
  `CUDA_VISIBLE_DEVICES=$MOSS_PAINT_DEVICE` and sending `device: 0`. It uses
  the 4-step turbo LoRA by default (`MOSS_PAINT_TURBO=0` falls back to the
  8-step distill bundle; `MOSS_PAINT_TURBO_LORA` and `MOSS_PAINT_TURBO_STEPS`
  override the file and step count).

The client exposes img2img/inpaint and the edit adapter directly:

```python
png = client.generate("the same portrait in a bright gym", 1024, 1024,
                      init_image="ref.png", strength=0.45, resize="fit")
png = client.generate("a new background", 1024, 1024,
                      init_image="ref.png", mask="mask.png")
png = client.generate(
    "Change only the background to a bright modern gym with large windows. "
    "Keep the character, face, hair, pose, outfit and composition unchanged.",
    512, 400, mode="edit", reference="ref.png")
```

`strength` defaults to `0.75`; `resize` is `crop` (default), `fit` or
`stretch`; a white mask pixel regenerates and black keeps the reference.
img2img requires the turbo LoRA and runs at `MOSS_PAINT_I2I_STEPS`
(default 8), because `strength` samples only the tail of the schedule.

`mode="edit"` uses the Moss-Image-Edit LoRA instead of the turbo LoRA:
30 steps, CFG 4, euler/normal, `skip_layers` 22 (override with
`MOSS_PAINT_EDIT_LORA`, `MOSS_PAINT_EDIT_STEPS`, `MOSS_PAINT_EDIT_MAX_EDGE`,
`MOSS_PAINT_EDIT_NEGATIVE`). It generates at about 1 MP even when the
placement is small (512x400 becomes 1024x800) because the adapter stops
holding the character below 1024: at 768 the same portrait drifted to a
different woman. Phrase the prompt as "Change only X ... keep the character,
face, hair, pose, outfit and composition unchanged"; it holds the outfit and
a close look-alike, but it is not an identity lock.

Reference-image variants (source image first; at most 4, fit within
`--reference-max-edge`, default 512):

```sh
# img2img: keeps composition/identity, prompt influence grows with --strength
CUDA_VISIBLE_DEVICES=1 ~/mossinfer/current/bin/moss-infer generate \
  --model  /opt/agi/models/mossimage/sft \
  --dit    /opt/agi/models/mossimage/comfy/diffusion_models/moss_image_sft_int8_convrot.safetensors \
  --te     /opt/agi/models/mossimage/comfy/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors \
  --vae    /opt/agi/models/mossimage/comfy/vae/flux2-vae.safetensors \
  --distill /opt/agi/models/mossimage/distill-8step --sampler euler \
  --tier high --mode min_memory --vram-budget 4 --te-host-pin off \
  --init-image ref.png --strength 0.6 \
  --prompt "the girl doing yoga in a gym, full body on a yoga mat" \
  --size 1024x1024 --seed 42 -o yoga-i2i.png

# edit adapter: scene/pose edits; workflow params are 30 steps, CFG 4
CUDA_VISIBLE_DEVICES=1 ~/mossinfer/current/bin/moss-infer generate \
  --model  /opt/agi/models/mossimage/sft \
  --dit    /opt/agi/models/mossimage/comfy/diffusion_models/moss_image_sft_int8_convrot.safetensors \
  --te     /opt/agi/models/mossimage/comfy/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors \
  --vae    /opt/agi/models/mossimage/comfy/vae/flux2-vae.safetensors \
  --lora   /opt/agi/models/mossimage/loras/moss_image_edit_lora_rank_64_bf16.safetensors \
  --reference ref.png --skip-layers 22 \
  --tier high --mode min_memory --vram-budget 4 --te-host-pin off \
  --steps 30 --cfg 4 --sampler euler --scheduler normal \
  --negative "nsfw, worst quality, bad anatomy, watermark, jpeg artifact" \
  --prompt "Change the setting to a gym and her pose to a yoga stretch; keep her face unchanged." \
  --size 1024x1024 --seed 42 -o yoga-edit.png
```

Measured on 2×RTX 3060 12 GB (unlocked, CUDA 13, engine 2.3.0), GPU1,
`min_memory`, `--vram-budget 4`, INT8 DiT + W4A8 TE, 8-step distill unless
noted. Times are wall clock including TE streaming; the device peak is the
engine's report, the sampled column is `nvidia-smi`. The encode step is
page-cache dependent: the 6.8 GiB TE takes ~0.7 s when cached but ~5.5 s when
it has to be read from disk, so totals move by up to ~5 s between runs;
`denoise` is the stable column.

| Resolution | Run | Device peak | Arena | Host peak | Time | Sampled |
|---|---|---|---:|---:|---:|---:|
| 256×256 | txt2img (client) | — | — | — | — | 1.80 GiB |
| 512×512 | txt2img | 1.72 GiB | 1.15 GiB | 1.11 GiB | 17.8 s (denoise 7.0) | 1.84 GiB |
| 512×512 (cold cache) | txt2img | 1.72 GiB | 1.15 GiB | 1.11 GiB | 21.1 s (encode 5.1) | — |
| 704×464 | txt2img | 2.22 GiB (plan) | 1.16 GiB | — | 6.4 s (plan) | — |
| 1024×1024 | txt2img (plan) | 2.36 GiB | 1.31 GiB | — | 9.3 s | — |
| 2048×1280 | txt2img (plan) | 2.72 GiB | 1.66 GiB | — | 29.7 s | — |
| 1024×1024 | img2img 0.6, 5 steps | 2.08 GiB | 1.46 GiB | 1.13 GiB | 10.4 s (denoise 4.1) | 2.20 GiB |
| 1024×1024 | edit LoRA, 30 steps CFG 4 | 2.48 GiB | 2.16 GiB | 0.91 GiB | 56.0 s (denoise 51.1) | 2.60 GiB |
| 1536×1024 | edit LoRA (plan) | 3.41 GiB | 2.08 GiB | — | 12.3 s | — |
| 1280×1280 | edit LoRA (plan) | 3.42 GiB | 2.09 GiB | — | 12.8 s | — |
| 2048×1280 | edit LoRA, 8 steps | 3.14 GiB | 2.29 GiB | 1.15 GiB | 33.3 s (denoise 23.5, decode 5.4) | 3.26 GiB |
| 2048×2048 | edit LoRA | refused at 4 GiB | needs 2.61 GiB | — | — | — |

`2048×1280` is the largest configuration accepted at `--vram-budget 4`;
`2048×2048` (4.19 MP, the engine's cap is 4.2 MP) is refused. Without the edit
adapter, 1024² plans at 2.36 GiB and 2048×1280 at 2.72 GiB (the planner is
conservative: measured 512² peaked 0.48 GiB below plan). Reference/edit
quality is a separate question: in our smoke test the edit adapter produced
the requested gym/yoga scene but did not preserve the reference face, while
img2img preserved the face but barely followed the scene prompt at
`--strength 0.6`. Tune `--strength`, the prompt wording, or use the workflow's
30-step / CFG 4 settings.

### Few-step turbo LoRAs (faster)

The 8-step DMD bundle (`--distill`) is already accelerated, but the community
4-step turbo LoRA is ~35 % faster end to end and uses less VRAM: a rank-1
truncation of `akhaliq/MOSS-Image-SFT-4-steps` v2.0 (Euler-native, no
`time_embedding`/`dataspace` needed) at 9 MiB. It must be driven with the
settings it was trained for — `--steps 4 --cfg 1 --sampler euler
--scheduler simple` — not with the default 8-step/CFG-1 distill schedule.
Above 1024² use 6–8 steps. The 3-step file is the same recipe for drafts.

```sh
CUDA_VISIBLE_DEVICES=1 ~/mossinfer/current/bin/moss-infer generate \
  --model  /opt/agi/models/mossimage/sft \
  --dit    /opt/agi/models/mossimage/comfy/diffusion_models/moss_image_sft_int8_convrot.safetensors \
  --te     /opt/agi/models/mossimage/comfy/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors \
  --vae    /opt/agi/models/mossimage/comfy/vae/flux2-vae.safetensors \
  --lora   /opt/agi/models/mossimage/loras/moss_image_sft_4step_v2.0_rank1.safetensors \
  --tier high --mode min_memory --vram-budget 4 --te-host-pin off \
  --steps 4 --cfg 1 --sampler euler --scheduler simple \
  --prompt "a red fox in snow" --size 512x512 --seed 42 -o fox.png
```

A/B on the same seed and prompt as the 512² row above (GPU1, 4 GiB, TE
cached; sampled = `nvidia-smi` peak):

| Resolution | Path | Steps | Total | Denoise | Device peak | Sampled |
|---|---|---:|---:|---:|---:|---:|
| 512×512 | `--distill` (DMD) | 8 | 9.4 s | 5.9 s | 1.72 GiB | 1.84 GiB |
| 512×512 | 4-step turbo LoRA | 4 | 6.1 s | 3.0 s | 1.22 GiB | 1.34 GiB |
| 512×512 | 3-step turbo LoRA | 3 | 5.3 s | 2.2 s | 1.22 GiB | 1.34 GiB |
| 1024×1024 | `--distill` (DMD) | 8 | 12.1 s | 6.7 s | 1.88 GiB | 1.99 GiB |
| 1024×1024 | 4-step turbo LoRA | 4 | 8.3 s | 3.2 s | 1.37 GiB | 1.48 GiB |
| 1024×1024 | 4-step turbo LoRA | 6 | 9.8 s | 4.8 s | 1.37 GiB | 1.48 GiB |

Quality on the fox and a text prompt (`a sign that reads 'OPEN'`) was
indistinguishable from the 8-step distill, and the lower peak is real (the
distill path keeps a larger non-arena allocation). This is a community
truncation, not an official Comfy-Org file; try the full 1.2 GB
`moss_image_sft_4step_v2.0.safetensors` if a prompt looks degraded. Doubling
`--vram-budget` would keep DiT blocks resident and cut the per-step copy, but
that breaks the 4 GiB ceiling.

### Following a reference image

The turbo LoRA works with `--init-image` too (its `euler`/`simple` settings
already match); just budget enough steps, because `--strength` runs only the
last share of the schedule: 4 steps at `--strength 0.6` runs 2 steps. At
8 steps it runs 5. There are four different mechanisms, and they do not do the
same thing:

| Goal | Mechanism | Settings | Behaviour |
|---|---|---|---|
| Keep composition, restyle/relight/upscale | img2img | `--init-image ref.png --strength 0.25–0.45`; `--resize fit` to keep the whole frame | Pixels and layout stay close; the prompt has little influence; faces drift slightly |
| Same person, new scene | edit adapter | `--lora ...edit... --reference ref.png --skip-layers 22 --steps 30 --cfg 4 --sampler euler --scheduler normal --negative "nsfw, worst quality, ..."` | Follows the prompt (gym, pose) but redraws the person; identity is plausible, not preserved |
| Change only one region | inpaint | `--init-image ref.png --mask mask.png --strength 1` (white regenerates, black keeps) | Pixel-exact outside the mask; VAE round trip inside |
| Loose semantic nudge in txt2img | `vision_references` (server/`--params` JSON only) | `{"images": ["ref.png"], "max_pixels": 250000–1000000, "weight": 1.0}` | Pulls colour/composition/subject from the image; not an identity lock. Weight 2 with 4 MP produced a near-blank image in testing |

Measured on the 504×504 portrait, 1024² output, GPU1, 4 GiB:

| Run | Steps | Total | Result |
|---|---:|---:|---|
| turbo img2img, strength 0.35 | 2 | 7.4 s | near-copy; prompt ignored |
| turbo img2img, strength 0.65 | 3 | 8.3 s | still a portrait; different face |
| turbo img2img, strength 0.6, 8 steps | 5 | 9.8 s | same |
| edit adapter, 30 steps, no init image | 30 | 57.6 s | gym scene, different woman |
| edit adapter + init image, strength 0.5 | 15 | 30.7 s | init image dominates; no scene change |
| `vision_references`, weight 1 / 1 MP | 4 | 8.2 s | gym scene, different woman |

Two practical rules fall out of this:

- **Do not combine `--init-image` with the edit adapter's `--reference`**: the
  init image dominates and the edit stops changing the scene. Use one or the
  other.
- **Nothing in the engine locks identity.** If the reference only needs to be
  *used* rather than *redrawn*, import it as a file in Canvas (`source: file`)
  instead of regenerating it. For a scene rewrite, expect a look-alike, not the
  same face. With `--distill` plus `--init-image`, pass `--sampler euler
  --scheduler normal`; the bundle's own data-space sampler cannot start from an
  image, and `simple` left the distill+euler result washed out.

### SnapRef-Moss PRE1 (not usable here)

[`0ppxnhximxr/SnapRef-Moss-PRE1`](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1)
(Apache-2.0) is a character-reference adapter for MOSS-Image and is the one
public option that reports real identity retention (163/164 references judged
the same character). It is not a LoRA: the file holds read/draw A/B banks and a
per-layer/head `lam`, and it patches MOSS-Image attention to add a second read
over reference keys. It ships as a ComfyUI node, requires MOSS-Image **Base**
BF16 in ComfyUI 0.43–0.47, and is evaluated at 28 steps, CFG 4, SLG block 22.
The card explicitly leaves SFT and few-step variants untested.

`moss-infer` accepts LoRA, control and edit-adapter references only, and this
4 GiB profile runs the INT8 **SFT** DiT with the 4-step turbo LoRA. SnapRef
would need a native attention hook in the engine plus the BF16 Base bundle
(10.2 GB DiT + 19.3 GB TE; ComfyUI would not fit the 4 GiB budget either), so
it is not adopted. Re-check it if an SFT/few-step-trained or diffusers/moss-infer
port appears.

## License

See [LICENSE](LICENSE).
