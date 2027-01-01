import json

CELLS = []

md0 = """<div style='text-align: center; padding: 28px; background: linear-gradient(135deg, #0f0e0e 0%, #1b1e23 100%); border-radius: 14px; margin: 10px 0; color: #f3f1ec;'>
  <h1 style='margin: 0 0 6px 0; font-size: 2.2em; letter-spacing: -0.02em;'>🎵 Lipsync &amp; Ref-Video Studio</h1>
  <p style='margin: 0; font-size: 1.05em; color: #a3a3ab;'>Character image + your song &rarr; lipsynced video</p>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/ComfyUI-0.45-16a34a?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/H3%20Editor-0.21.0-e0a24a?style=for-the-badge&logoColor=white" />
  <img src="https://img.shields.io/badge/MiniMax%20H3-ref2va-0f0e0e?style=for-the-badge&logoColor=white" />
</p>

**What it does.** You bring a character still and a song. This notebook starts
ComfyUI with the H3 Editor pack, uploads the character to the cast, and renders a
clip whose picture is generated to your song's slice. The same editor also
carries ref-video motion transfer, so a reference clip can drive a new scene.

**The example:** drop your character portrait in the Files pane, drop your song
into the same folder, set the paths in cell 1, and run top to bottom. One
clip is queued automatically and the result can be packed and downloaded.

**Before you run:** pick a GPU runtime (Runtime, Change runtime type). The pinned
runtime is a **T4** — the same as the two reference notebooks this is built on. A
full-size final needs about 40 GB of GPU memory; a larger card (A100/L4) renders
faster and leaves room. Drafts are the intended T4 path; finals want more. The
notebook downloads only the four models it actually uses — the text encoder, the
video and audio VAEs, and the ref2va 14B diffusion — about 38 GB, once per runtime.
Renders come out as sampled at **1024×576 (~0.6 MP, ~580p)** — the editor's 32px grid refuses literal 720p;
1280×704 (~720p) is the nearest. Upscale after, as you planned. Everything is pinned:
ComfyUI `v0.45.0`, H3 Editor `fb1deb5` (0.21.0). The notebook is a launcher. ComfyUI and the pack do the work.
"""

code1 = """#@title 1. Settings — the paths you will point at
#@markdown Pick the GPU runtime (Runtime, Change runtime type) before anything else, then run this cell.
MODELS_ON_DRIVE = True       # @param {type:"boolean"} -- models on Drive (persistent, survives restarts). Free-tier Colab keeps only ~40-50 GB usable in /content; Drive cache is ~38 GB once per session
COMFYUI_REF = "v0.45.0"      # @param {type:"string"}
EDITOR_REF = "fb1deb5"      # @param {type:"string"} -- H3 Editor 0.21.0, pinned
RENDER_SIZE = "1024x576"         # @param {type:"string"} -- 1024x576 (~0.6 MP, ~580p); 1280x704 (~720p) fits a bigger card
QUALITY = "draft"            # @param ["draft", "final"]
# Renders come out as sampled at this size, on the editor's 32px grid (720p = 1280x720 is refused). Upscale after.
# PROFILE = which checkpoint family renders the clip. "hyperflow" (the editor's default) renders reference clips
# on the ref2va 14B in cell 3. Changing it needs that profile's weights, which we do not download.
PROFILE = "hyperflow"        # @param ["hyperflow", "h3_turbo", "pi_h3", "lightx2v", "h3", "singularity", "singularity_v3", "dasiwa", "dasiwa_turbo", "dasiwa_v5", "eros", "prism", "prism_v3", "sulphur3", "triprism"]

CHARACTER = "/content/character.png"      # @param {type:"string"} -- the character still you want to lipsync
SONG = "/content/song.mp3"                 # @param {type:"string"} -- the song to lipsync to
CLIP_SECONDS = 60                          # @param {type:"integer"} -- seconds per clip (0.5–60); cell 6 builds the whole song in pieces of this size. 3+ min song at 60 s = a few clips. Drop it to 30-45 if the T4 struggles
REF_VIDEO = ""                             # @param {type:"string"} -- OPTIONAL: leave blank to skip motion transfer in cell 7
REF_VIDEO_SECONDS = 6                     # @param {type:"integer"} -- seconds of REF_VIDEO to transfer (2–30 s / 48–720 frames); cell 7 uses it

import os, subprocess, sys
ROOT = "/content/ComfyUI"
PACK = ROOT + "/custom_nodes/comfyui-h3-editor"
DRIVE_CACHE = "/content/drive/MyDrive/h3-editor-models"
print("GPU:", subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
      or "No GPU — pick a GPU runtime first (Runtime, Change runtime type).")
print("Character:", CHARACTER, "exists" if os.path.exists(CHARACTER) else "(missing — drop it into the Files pane in this folder)")
print("Song:      ", SONG, "exists" if os.path.exists(SONG) else "(missing — drop the song into the Files pane in this folder)")
print("Ref video: ", REF_VIDEO, "exists" if os.path.exists(REF_VIDEO) else "(not needed — cell 7 will be skipped)")
"""

code2 = """#@title 2. Install ComfyUI and H3 Editor (pinned)
import os, subprocess, sys

def sh(*command):
    print("$", " ".join(command))
    subprocess.run(list(command), check=True)

def said(*command):
    return subprocess.run(list(command), capture_output=True, text=True).stdout.strip()

# Retry a pinned install: a third failure means the network or the ref is wrong, not a flaky install.
for attempt in range(1, 4):
    try:
        if not os.path.isdir(ROOT):
            sh("git", "clone", "--quiet", "https://github.com/comfyanonymous/ComfyUI", ROOT)
            if COMFYUI_REF != "master":
                sh("git", "-C", ROOT, "checkout", "--quiet", COMFYUI_REF)
        if not os.path.isdir(PACK):
            sh("git", "clone", "--quiet", "https://github.com/igorls/comfyui-h3-editor", PACK)
            if EDITOR_REF != "main":
                sh("git", "-C", PACK, "checkout", "--quiet", EDITOR_REF)
        sh(sys.executable, "-m", "pip", "install", "-q", "-r", ROOT + "/requirements.txt")
        sh(sys.executable, "-m", "pip", "install", "-q", "-r", PACK + "/requirements.txt", "hf_transfer")
        break
    except subprocess.CalledProcessError as error:
        if attempt == 3:
            raise
        print("⚠️  Install failed (attempt %d of 3) — retrying in 4 s" % attempt)
        import time; time.sleep(4)
print("ComfyUI", said("git", "-C", ROOT, "describe", "--tags", "--always"), "| H3 Editor", said("git", "-C", PACK, "log", "-1", "--format=%h"))
"""

code3 = """#@title 3. Get the models — only what this notebook needs (~38 GB, once per session)
#@markdown Models land in /content (local disk, fast). With MODELS_ON_DRIVE they also persist to your Drive cache,
#@markdown so a re-run or a new session skips the download. The live line redraws with \\r and shows bytes on disk, so it never lies.
# Only what this workflow uses, in the order the canvas loads them:
#   text encoder (15.7 GB) + video VAE (5.2 GB) + audio VAE (0.6 GB) + ref2va 14B (16.4 GB)
#   = ~38 GB total. fl2va, the latent upscaler and taeh3 are NOT needed and are not downloaded.
MODELS = [
    ("Comfy-Org/MiniMax-H3", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "text_encoders"),
    ("Comfy-Org/MiniMax-H3", "minimax_h3_video_vae_fp16.safetensors", "vae"),
    ("Comfy-Org/MiniMax-H3", "minimax_h3_audio_vae_fp32.safetensors", "vae"),
    ("VideoRebirthAI/hyperflow-h3-flash", "minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors", "diffusion_models/hyperflow"),
]
import os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import HfApi, hf_hub_download

if MODELS_ON_DRIVE and not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")

listed = {}
def resolve(repo):
    if repo not in listed:
        listed[repo] = HfApi().list_repo_files(repo)
    return listed[repo]

def download(repo, name, folder):
    target = os.path.join(ROOT, "models", folder, name)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.exists(target):
        return name, "have", 0.0
    kept = os.path.join(DRIVE_CACHE, folder, name)
    if MODELS_ON_DRIVE and os.path.exists(kept):
        shutil.copyfile(kept, target)
        return name, "from Drive", 0.0
    inside = next((f for f in resolve(repo) if f.split("/")[-1] == name), None)
    if not inside:
        return name, "NOT FOUND", 0.0
    began = time.time()
    got = hf_hub_download(repo, inside, local_dir=os.path.join(ROOT, "_hf"))
    shutil.copyfile(got, target)
    if MODELS_ON_DRIVE:
        # Persist back to Drive — the next session skips the download entirely.
        os.makedirs(os.path.dirname(kept), exist_ok=True)
        shutil.copyfile(target, kept)
    return name, "downloaded", time.time() - began

print("Starting downloads...")
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(download, repo, name, folder) for repo, name, folder in MODELS]
    while not all(f.done() for f in futures):
        time.sleep(0.4)
        total = 0
        for target in [os.path.join(ROOT, "models", folder, name) for repo, name, folder in MODELS]:
            if os.path.exists(target):
                total += Path(target).stat().st_size
        for partial in Path(os.path.join(ROOT, "_hf")).rglob("*"):
            if partial.is_file():
                total += partial.stat().st_size
        print("\\r📥 %.1f GB on disk" % (total / 1e9), end="", flush=True)
print()
for f in futures:
    name, state, seconds = f.result()
    print("  %s — %s%s" % (name, state, " (%.0f s)" % seconds if seconds else ""))
free = subprocess.run(["df", "-h", "/content"], capture_output=True, text=True).stdout.splitlines()[-1].split()[-2]
print("Disk free (/content):", free)
if MODELS_ON_DRIVE:
    kept_total = 0
    for repo, name, folder in MODELS:
        kept = os.path.join(DRIVE_CACHE, folder, name)
        if os.path.exists(kept):
            kept_total += Path(kept).stat().st_size
    print("Drive cache (persistent): %.1f GB" % (kept_total / 1e9))
"""

code4 = """#@title 5. Bring your files — once ComfyUI is open
#@markdown ComfyUI is running now. Drop the character still and the song into the Files pane (or edit the paths in cell 1).
#@markdown A character still is any PNG, JPEG or WebP; the song can be MP3, FLAC, M4A or WAV; an optional reference video (2-30 s, 24 fps) drives motion transfer in cell 7.
import os

def require(path, what):
    if not path:
        return None
    if not os.path.exists(path):
        print("❌ %s not found at %s — drop it into the Files pane and re-run this cell." % (what, path))
        return None
    print("✅ %s: %s (%.1f MB)" % (what, os.path.basename(path), os.path.getsize(path) / 1e6))
    return path

CHARACTER = require(CHARACTER, "Character still")
SONG = require(SONG, "Song")
REF_VIDEO = require(REF_VIDEO, "Reference video") if (REF_VIDEO and os.path.exists(REF_VIDEO)) else None

if not CHARACTER or not SONG:
    print("")
    print("⚠️  No files yet — that is fine. ComfyUI stays up; upload the still and the song in the Files pane")
    print("   (or fix the paths in cell 1), then re-run this cell or jump straight to cell 6 —")
    print("   cell 6 stops with a clear message if they are still missing.")
"""

code5 = """#@title 4. Start ComfyUI and open the editor
import os, subprocess, sys, time, urllib.request

if not globals().get("COMFY") or COMFY.poll() is not None:
    LOG = open("/content/comfyui.log", "a")
    # --disable-cuda-malloc: with PyTorch's async CUDA allocator, a second final in a row ended the process.
    COMFY = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188", "--disable-cuda-malloc"],
                             cwd=ROOT, stdout=LOG, stderr=subprocess.STDOUT)
for _ in range(180):
    try:
        urllib.request.urlopen("http://127.0.0.1:8188/h3take/api/projects", timeout=3)
        break
    except Exception:
        if COMFY.poll() is not None:
            raise SystemExit("ComfyUI stopped. The end of its log:\\n" + open("/content/comfyui.log").read()[-3000:])
        time.sleep(2)
else:
    raise SystemExit("ComfyUI did not answer in six minutes. See /content/comfyui.log")
print("✅ ComfyUI is up. The editor opens in a new tab, for you alone:")
from google.colab import output
output.serve_kernel_port_as_window(8188, path="/h3take/editor")
"""

code6 = """#@title 6. Build the lipsync clips
#@markdown The song is uploaded first, so its real length is known. This cell then builds one clip per CLIP_SECONDS
#@markdown slice of the song, each with its own track slice and the character cast in it, and queues them all.
import json, os, shutil, sys, tempfile, time, urllib.request
import mimetypes, uuid

API = "http://127.0.0.1:8188/h3take/api"

def call(method, path, body=None, timeout=1800):
    headers = {}
    data = None
    if body is not None and not hasattr(body, "read"):
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif body is not None:
        data = body
    req = urllib.request.Request(API + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read() or b"null")
    except urllib.error.HTTPError as error:
        raise SystemExit("%s %s: %s" % (method, path, error.read().decode("utf-8", errors="replace")[:1500]))

def upload(path, file_path, fields=None):
    boundary = uuid.uuid4().hex
    kind = mimetypes.guess_type(file_path)[0] or "application/octet-stream"
    with tempfile.TemporaryFile() as body:
        for name, value in (fields or {}).items():
            if value is None:
                continue
            body.write(("--%s\\r\\nContent-Disposition: form-data; name=\\"%s\\"\\r\\n\\r\\n%s\\r\\n" % (boundary, name, value)).encode("utf-8"))
        body.write(("--%s\\r\\nContent-Disposition: form-data; name=\\"file\\"; filename=\\"%s\\"\\r\\nContent-Type: %s\\r\\n\\r\\n"
                    % (boundary, os.path.basename(file_path), kind)).encode("utf-8"))
        with open(file_path, "rb") as source:
            shutil.copyfileobj(source, body, 1 << 20)
        body.write(("\\r\\n--%s--\\r\\n" % boundary).encode("utf-8"))
        length = body.tell()
        req = urllib.request.Request(API + path, data=body, method="POST",
                                     headers={"Content-Type": "multipart/form-data; boundary=%s" % boundary,
                                            "Content-Length": str(length)})
        with urllib.request.urlopen(req, timeout=1800) as response:
            return json.loads(response.read() or b"null")

if not (CHARACTER and os.path.exists(CHARACTER)) or not (SONG and os.path.exists(SONG)):
    raise SystemExit("Missing files — character still: %s, song: %s. Drop them into the Files pane (or fix the paths in cell 1), then re-run cell 6." % (CHARACTER, SONG))

PROJECT_NAME = "Lipsync_Song"
created = call("POST", "/projects", {"name": PROJECT_NAME})
PROJECT = created.get("folder") or PROJECT_NAME
print("✅ Project:", PROJECT)

print("📤 Uploading the song...")
song_asset = upload("/project/%s/asset?sound=1" % PROJECT, SONG)
song_seconds = float(song_asset.get("seconds") or 0)
if song_seconds <= 0:
    raise SystemExit("Song upload returned no seconds — refusing to build blind: %s" % song_asset)
print("✅ Song:", song_asset.get("file"), song_asset.get("subfolder"), "(%.1f s)" % song_seconds)
print("📤 Uploading the character still...")
still_asset = upload("/project/%s/asset" % PROJECT, CHARACTER)
print("✅ Still:", still_asset.get("file"), still_asset.get("subfolder"))

ops = [
    {"op": "set_project", "fields": {"style": "Highly realistic live-action", "profile": PROFILE, "sizes": {"draft": RENDER_SIZE, "final": RENDER_SIZE}}},
    {"op": "add_cast", "as": "hero", "fields": {
        "name": "Hero",
        "description": "the character from the still, in the song's world",
        "file": still_asset["file"],
        "subfolder": still_asset["subfolder"],
    }},
]

# One clip per CLIP_SECONDS slice of the song. The editor snaps each clip's length to a
# length H3 can render (5 + 17k frames); the track "from" says which second of the song
# the clip's first frame wants. The last clip is whatever is left.
clip_defs = []
offset = 0.0
number = 0
while offset < song_seconds - 0.25:
    number += 1
    dur = min(CLIP_SECONDS, song_seconds - offset)
    clip_defs.append(("lipsync%d" % number, number, dur, offset))
    offset += dur

for label, number, dur, offset in clip_defs:
    ops.append({"op": "add_clip", "as": label, "fields": {
        "name": "Lipsync %d" % number,
        "action": "The character lipsyncs to the song, speaking clearly in a warm light, the character holds a steady gaze.",
        "seconds": dur,
        "cast": ["$hero"],
        "track": {"file": song_asset["file"], "subfolder": song_asset["subfolder"], "from": offset},
    }})
    ops.append({"op": "render", "clip": "$" + label, "quality": QUALITY})

print("🎬 Queuing %d clips from %.1f s of song — renders start in the background" % (len(clip_defs), song_seconds))
reply = call("POST", "/project/%s/ops" % PROJECT, {"ops": ops}, timeout=3600)
print(json.dumps(reply, indent=1, ensure_ascii=False)[:3000])
"""

code7 = """#@title 7. Wait for the render and optionally try a motion-transfer ref-video
#@markdown The wait blocks until nothing in the project is rendering. Then, if a reference video is present,
#@markdown a motion-transfer clip is queued next to the source footage (keeping the original untouched).
import json, os, time, urllib.request

print("⏳ Waiting for the render queue to empty...")
reply = None
for _round in range(40):
    reply = call("GET", "/project/%s/wait?timeout=1800" % PROJECT, timeout=1900)
    print(json.dumps(reply, indent=1, ensure_ascii=False)[:800])
    if not reply.get("timed_out"):
        break
    print("... still rendering, waiting another round ...")
else:
    print("⚠️  Still rendering after ~20 h of waits — interrupt and re-run this cell later.")

project = call("GET", "/project/%s" % PROJECT)
clips = project.get("clips") or []
print("Clips:", [(c.get("name"), c.get("kind")) for c in clips])
for c in clips:
    active = next((t for t in (c.get("takes") or []) if t.get("id") == c.get("active")), None)
    if active:
        print("  ·", c.get("name"), "— take", active.get("quality"), "—", active.get("file"))

if REF_VIDEO and os.path.exists(REF_VIDEO):
    print("\\n🎬 Ref-video motion transfer (optional)...")
    ref_asset = upload("/project/%s/import" % PROJECT, REF_VIDEO, {"name": "Ref video"})
    print("📤 Imported the ref video:", ref_asset)
    ref_clip_id = ref_asset.get("clip")
    ref_frames_available = ref_asset.get("frames") or 0
    if not ref_clip_id:
        raise SystemExit("Import failed: %s" % ref_asset)
    ref_seconds = min(max(int(REF_VIDEO_SECONDS or 0), 2), 30)
    ref_frames = int(ref_seconds * 24)
    if ref_frames_available:
        ref_frames = min(ref_frames, ref_frames_available)
    print("  · transferring %d frames (%.1f s) from %d available (in=0, out=%d)" % (ref_frames, ref_frames / 24.0, ref_frames_available, ref_frames))
    motion_ops = [
        {"op": "add_motion_transfer", "clip": ref_clip_id, "motion": {"cast": "$hero"}, "action": "", "name": "Motion transfer", "as": "motion",
         "in": 0, "out": ref_frames},
        {"op": "render", "clip": "$motion", "quality": QUALITY},
    ]
    print("🎬 Queuing motion transfer...")
    reply = call("POST", "/project/%s/ops" % PROJECT, {"ops": motion_ops}, timeout=3600)
    print(json.dumps(reply, indent=1, ensure_ascii=False)[:2000])
else:
    print("\\n⏭️  No reference video — skipping motion transfer. Drop a video in the Files pane and re-run.")
"""

code8 = """#@title 8. Pack the project for download
#@markdown Packs the project, with every take, into one file you can download from the Files pane.
import os, tarfile
packed = "/content/%s_from_colab.tar" % PROJECT
with tarfile.open(packed, "w") as tar:
    tar.add(os.path.join(ROOT, "output", "h3take_projects", PROJECT), arcname="h3take_projects/" + PROJECT)
print(packed, "%.0f MB" % (os.path.getsize(packed) / 1e6))
print("✅ The project is on the Files pane. Carry it home to your own ComfyUI's output folder.")
"""

md9 = """## Notes

- **Finals need more GPU.** A draft is small and fast. If a final fails for memory, set the project's **Final size** to Large in the editor's Project tab, or reduce the size for the clip.
- **Ref-video (optional).** Bring a reference video into the Files pane, set `REF_VIDEO` in cell 1, and cell 7 queues a motion-transfer clip. The source footage stays untouched — motion transfer adds a new take next to it. See `docs/motion-transfer.md` in the pack for the modes (replace, new scene, pose choreography) and models.
- **Logs.** ComfyUI writes to `/content/comfyui.log`. `!tail -50 /content/comfyui.log` shows the end of it.
- **The editor link** from step 5 works only in your own browser, signed in to this Colab. Nothing is exposed publicly.
- **VFX clips render in the browser** — the editor page renders what the page says, so the editor must be open.
- **The character is reference, not a frame it must hit.** The still is used as cast; H3 may still vary the composition. Keep the still's lighting and outfit consistent with the song's world.
"""

cells = []

def md_cell(source):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)})

def code_cell(source):
    cells.append({"cell_type": "code", "metadata": {"cellView": "form"},
                  "source": source.splitlines(keepends=True),
                  "outputs": [], "execution_count": None})

md_cell(md0)
code_cell(code1)
code_cell(code2)
code_cell(code3)
code_cell(code5)
code_cell(code4)
code_cell(code6)
code_cell(code7)
code_cell(code8)
md_cell(md9)

notebook = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "accelerator": "GPU",
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
        "colab": {"provenance": [], "gpuType": "T4"},
    },
    "cells": cells,
}

from pathlib import Path as _P
with open(_P(__file__).parent / "Lipsync_Ref_Video_Studio.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
print("wrote", len(cells), "cells")
