# Lipsync & Ref-Video Studio — canvas workflow

A workflow for **ComfyUI + H3 Editor** (`igorls/comfyui-h3-editor`, v0.21.0) that
adds the character, song and reference-video uploads to the "H3 Take" graph.

## What it does

One canvas, three upload buttons:

| Node | What you upload | Where it goes |
| --- | --- | --- |
| **LoadImage** | character still | `ref_images.ref_image_0` |
| **LoadAudio** | your song | `source_audio` (H3 Take `audio_hold = full` — the picture is generated to the existing track) |
| **LoadVideo** | reference clip (2–15 s, 24 fps) | `ref_videos.ref_video_0` + `ref_video_audios.ref_video_audio_0` |

The rest of the graph is the editor's own "H3 Take" pipeline, unchanged:
H3 HyperFlow Loader (`ref2va` file — reference pictures require it) →
CLIPLoader (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`) →
VAELoaders → MiniMaxH3SigmaShift → H3Take → sampler/VAE passes →
SaveVideo.

## Canvas upload buttons

All three media nodes use built-in ComfyUI media combo inputs, so the frontend
auto-attaches an **upload button** (and drag-and-drop / paste) on each node —
no extra wiring. Click the button, pick a file, the file path appears in the
dropdown, and the button shows the uploaded file.

- Character: `LoadImage` — `image_upload` combo input.
- Song: `LoadAudio` — `audio_upload` combo input. The saved file lives in the
  input folder; the frontend uploads via `/upload/image`.
- Ref video: `LoadVideo` — `video_upload` combo input.

## H3 Take settings (defaults in the canvas)

- `checkpoint` = **ref2va** (required for reference images; fl2va refuses refs)
- `audio_hold` = **full** (generate picture to an existing track)
- `video_mode` = **off** (the reference video is a reference, not a held span)
- `anchor` = `none`, `ref_image_size` = `match`, `audio_feather` = 8
- `prompt` = a starting lipsync prompt — edit it for your scene
- 1024×576 @ 24 fps, 192 frames (~8 s) — edit width/height/length to your own size. The editor's 32px grid refuses literal 720p (1280×720); 1280×704 is the nearest

## Using it

1. Open ComfyUI, import `Lipsync_Ref_Video_Studio.json` onto the canvas.
2. Drop your character still into **LoadImage**, your song into **LoadAudio**,
   and your reference clip into **LoadVideo** (or press the upload button on
   each).
3. Edit `H3 Take` — prompt (speech shape, grammar, mood), size, length.
4. Press **Run**. Output: `lipsync-ref-video/lipsync_00000.mp4` under the
   ComfyUI output folder.

## Requirements (from the example workflow)

All four are what this canvas actually loads (sizes per Hugging Face HEAD reads):

- `models/text_encoders/qwen3vl_4b_int8_convrot.safetensors` — 4.9 GB
- `models/clip_projections/mmh3-4b-ClipProj-v3.1.safetensors` — 26 MB
- `models/vae/minimax_h3_video_vae_fp16.safetensors` — 5.2 GB
- `models/vae/minimax_h3_audio_vae_fp32.safetensors` — 0.6 GB
- `models/diffusion_models/minimax_h3_ref2va_hyperflow_flash_14b-Q3_K_M.gguf` — 7.4 GB

Total ~18 GB. fl2va, the latent upscaler and taeh3 are NOT needed here.

GGUF because the pack's own docs say INT8 needs a 24 GB+ card; this is the
T4/16 GB path (4B encoder + projection too). For a 24 GB+ card, use the 32B
encoder + `text_encoder`/`text_projection` unset and the INT8 file under
`models/diffusion_models/hyperflow/`.

- 24 fps reference clips, 2–15 seconds.

## What is NOT done here

Nothing has been executed in ComfyUI — this workflow is built and validated
structurally (JSON schema, link types, node/output references) but not run on a
GPU. It has not been tested end-to-end. It is the manual surface: the notebook
(`Lipsync_Ref_Video_Studio.ipynb`) is the HTTP-driven, scripted equivalent.

## How to rebuild

`build_workflow.py` regenerates this JSON from the H3 Editor's own
`H3 Take - extend a clip.json` example — do not edit the JSON by hand.
