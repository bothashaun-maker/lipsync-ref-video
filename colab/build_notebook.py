import json

CELLS = []

md0 = """<div style='text-align: center; padding: 30px; background: linear-gradient(135deg, #0f0e0e 0%, #14242a 100%); border-radius: 15px; margin: 10px 0; box-shadow: 0 10px 30px rgba(0,0,0,0.4);'>
  <h1 style='color: #f3f1ec; margin: 0 0 8px 0; font-size: 2.3em; letter-spacing: -0.02em;'>🎵 Lipsync &amp; Ref-Video Studio</h1>
  <h3 style='color: #7fd8d8; margin: 0 0 5px 0; font-weight: 400;'>Google Colab T4 Edition | MiniMax H3 Ref2VA</h3>
  <p style='color: #a3a3ab; margin: 0;'>Character still + your song &rarr; lipsynced video &rarr; optional motion-transfer</p>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/ComfyUI-0.45-16a34a?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/H3%20Editor-0.21.0-e0a24a?style=for-the-badge&logoColor=white" />
  <img src="https://img.shields.io/badge/MiniMax%20H3-ref2va-0f0e0e?style=for-the-badge&logoColor=white" />
  <img src="https://img.shields.io/badge/Colab-T4%20GPU-4285F4?style=for-the-badge&logo=google-colab&logoColor=white" />
</p>

**Quick start:** choose **Runtime → Change runtime type → T4 GPU**, run **Step 1** and **Step 2**, drop your character portrait and your song into the Files pane, set the paths in **Step 1**, then run **Step 3** and **Step 4**. The editor opens in its own tab. **Step 5** builds the clips, **Step 6** waits for the render, **Step 7** packs the project.

## 🎛️ How to get a good render

1. **The face is the whole job.** Give the character 3–8 pictures of the face and head from a few angles — front, three-quarter, side — cropped tight, with no fixed outfit (the RefMix lesson from the H3 video). For several looks, add one or two pictures of the character in each outfit, cropped below the chin — a face in the look picture reads as a second person.
2. **One shot, one look.** A look change in the middle of a shot carries the old clothes with it; start a new clip at the change. Aim for 5–10 seconds per clip — the pack renders 0.5–60 s clips and snaps them to renderable lengths.
3. **The prompt describes motion, not the picture.** The already-rendered still carries the scene; the action must change something. A picture-only prompt makes the model invent a story in whatever it invents.
4. **Match the song.** The lipsynced picture is the song's rhythm: the editor queues a clip per slice of the song, at your chosen size. 1280×704 is the nearest ~720p the editor's 32px grid allows (1280×720 is refused); the draft here renders 1024×576 so it fits a T4. Upscale the finished cuts afterwards, as you planned.
5. **The checkpoint is a GGUF.** A T4 (16 GB) cannot hold the pack's INT8 checkpoint (16.4 GB) — the pack says INT8 is for 24 GB+ cards. This notebook downloads the GGUF Q3_K_M (7.4 GB) instead. Smaller means some detail gives up; check the face and the audio before you keep a take.
6. **The small encoder for a tight card.** When the 32B text encoder does not fit a T4, `SMALL_ENCODER = True` (step 1) pulls a 4B encoder plus the 26 MB projection instead — the pack documents this for exactly that case. It knows less: named people and speech in other languages suffer. English, one character, clean prompts — it works. Listen to every line it speaks.
7. **A good cut is a good cut.** Keep the audio window tight to the render — a matched-length song means the video and the sound start at the same time; whatever clips are left after the render can sit in the Files pane for the final cut in your editor.

The example: drop your character portrait in the Files pane, drop your song into the same folder, set the paths in **Step 1**, and run top to bottom. The song is built into one clip per **CLIP_SECONDS** (60 by default), queued one by one, and the result is packed and downloaded at the end.
"""

code1 = """#@title 📦 Step 1: Settings — the paths you will point at
#@markdown Pick the GPU runtime (Runtime, Change runtime type) before anything else, then run this cell.
MODELS_ON_DRIVE = False      # @param {type:"boolean"} -- opt-in only: keep a Drive cache copy. Plain /content works for an ~18 GB set on a 112 GB runtime
PUBLIC_LINK = True           # @param {type:"boolean"} -- True: a Cloudflare quick tunnel gives you a public URL to the editor. Anyone who opens it sees the editor and can drive the render for this session's lifetime. False: only the Colab window.
COMFYUI_REF = "v0.45.0"      # @param {type:"string"}
EDITOR_REF = "fb1deb5"      # @param {type:"string"} -- H3 Editor 0.21.0, pinned
SMALL_ENCODER = True       # @param {type:"boolean"} -- True on a T4: the 4B encoder + 26 MB projection (~4.9 GB) instead of the 32B (15.7 GB). The pack says to use it only when the 32B does not fit; it knows less — speech and named people suffer most
RENDER_SIZE = "1024x576"   # @param {type:"string"} -- 1024x576 (~0.6 MP, ~580p); 1280x704 (~720p) fits a bigger card. 1280x720 is refused by the editor's 32px grid
QUALITY = "draft"            # @param ["draft", "final"]
PROFILE = "hyperflow"        # @param ["hyperflow", "h3_turbo", "pi_h3", "lightx2v", "h3", "singularity", "singularity_v3", "dasiwa", "dasiwa_turbo", "dasiwa_v5", "eros", "prism", "prism_v3", "sulphur3", "triprism"]

CHARACTER = "/content/character.png"      # @param {type:"string"} -- the character still you want to lipsync
SONG = "/content/song.mp3"                 # @param {type:"string"} -- the song to lipsync to
CLIP_SECONDS = 60                          # @param {type:"integer"} -- seconds per clip (0.5–60); the song is built in pieces of this size. 3+ min song at 60 s = a few clips. Drop it to 30-45 if the T4 struggles
REF_VIDEO = ""                             # @param {type:"string"} -- OPTIONAL: leave blank to skip motion transfer in Step 6
REF_VIDEO_SECONDS = 6                     # @param {type:"integer"} -- seconds of REF_VIDEO to transfer (2–30 s / 48–720 frames); Step 6 uses it

import os, subprocess, sys
ROOT = "/content/ComfyUI"
PACK = ROOT + "/custom_nodes/comfyui-h3-editor"
DRIVE_CACHE = "/content/drive/MyDrive/h3-editor-models"
def gpu_line():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "No GPU — pick a GPU runtime first (Runtime, Change runtime type)."
    except Exception:
        return "No GPU — pick a GPU runtime first (Runtime, Change runtime type)."
print("GPU:", gpu_line())
print("Character:", CHARACTER, "exists" if os.path.exists(CHARACTER) else "(missing — drop it into the Files pane in this folder)")
print("Song:      ", SONG, "exists" if os.path.exists(SONG) else "(missing — drop the song into the Files pane in this folder)")
print("Ref video: ", REF_VIDEO, "exists" if os.path.exists(REF_VIDEO) else "(not needed — Step 6 will be skipped)")
"""

code2 = """#@title 📦 Step 2: Install ComfyUI and H3 Editor (pinned)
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
    except subprocess.CalledProcessError:
        if attempt == 3:
            raise
        print("⚠️  Install failed (attempt %d of 3) — retrying in 4 s" % attempt)
        import time; time.sleep(4)
print("ComfyUI", said("git", "-C", ROOT, "describe", "--tags", "--always"), "| H3 Editor", said("git", "-C", PACK, "log", "-1", "--format=%h"))
"""

code3 = """#@title 📦 Step 3: Get the models — only what this notebook needs
#@markdown Models land in /content — your runtime's own disk. A ~19 GB set fits comfortably on a 112 GB runtime. A restart
#@markdown loses them and re-downloads. If you set MODELS_ON_DRIVE = True, a Drive cache is kept instead. The live line redraws and shows bytes on disk.
# Each entry: (repo, file in the repo, ComfyUI folder under models/, label)
# The checkpoint is the GGUF Q8_0-class file, not the INT8 safetensors: the pack
# itself recommends INT8 only on 24 GB+ cards. On a T4 (16 GB) the GGUF is the
# supported file. Q3_K_M is the smallest quantization (7.4 GB).
GGUF_FILE = "minimax_h3_ref2va_hyperflow_flash_14b-Q3_K_M.gguf"
if SMALL_ENCODER:
    # The 4B encoder + 26 MB projection, instead of the 32B (~15.7 GB). The pack's own docs say to use this only
    # when the 32B does not fit; it knows less (named people, speech in other languages). It needs a project set
    # with text_encoder + text_projection — Step 5 does it.
    MODELS = [
        ("Comfy-Org/Krea-2", "text_encoders/qwen3vl_4b_int8_convrot.safetensors", "text_encoders", "4B encoder (4.9 GB)"),
        ("NicoLab28/ClipProj-MiniMax-H3", "mmh3-4b-ClipProj-v3.1.safetensors", "clip_projections", "projection (26 MB)"),
        ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_fp16.safetensors", "vae", "video VAE (5.2 GB)"),
        ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", "vae", "audio VAE (0.6 GB)"),
        ("VideoRebirthAI/hyperflow-h3-flash", "ref2va_gguf/minimax_h3_ref2va_hyperflow_flash_14b-Q3_K_M.gguf", "diffusion_models", "HyperFlow 14B GGUF Q3_K_M (7.4 GB)"),
    ]
else:
    # The 32B encoder (15.7 GB) — the full-strength path, needs a card that can hold it.
    MODELS = [
        ("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "text_encoders", "32B encoder (15.7 GB)"),
        ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_fp16.safetensors", "vae", "video VAE (5.2 GB)"),
        ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", "vae", "audio VAE (0.6 GB)"),
        ("VideoRebirthAI/hyperflow-h3-flash", "ref2va_gguf/minimax_h3_ref2va_hyperflow_flash_14b-Q3_K_M.gguf", "diffusion_models", "HyperFlow 14B GGUF Q3_K_M (7.4 GB)"),
    ]
import os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import hf_hub_download

if MODELS_ON_DRIVE and not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")

def download(repo, repo_path, folder, label):
    name = repo_path.split("/")[-1]
    target = os.path.join(ROOT, "models", folder, name)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.exists(target):
        return label, "have", 0.0
    kept = os.path.join(DRIVE_CACHE, folder, name)
    if MODELS_ON_DRIVE and os.path.exists(kept):
        shutil.copyfile(kept, target)
        return label, "from Drive", 0.0
    began = time.time()
    try:
        got = hf_hub_download(repo, repo_path, local_dir=os.path.join(ROOT, "_hf"))
    except Exception as e:
        return label, "NOT FOUND (%s)" % e, 0.0
    shutil.copyfile(got, target)
    if MODELS_ON_DRIVE:
        # Persist back to Drive — the next session skips the download entirely.
        os.makedirs(os.path.dirname(kept), exist_ok=True)
        shutil.copyfile(target, kept)
    return label, "downloaded", time.time() - began

print("Starting downloads...")
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(download, repo, repo_path, folder, label) for repo, repo_path, folder, label in MODELS]
    while not all(f.done() for f in futures):
        time.sleep(0.4)
        total = 0
        for target in [os.path.join(ROOT, "models", folder, repo_path.split("/")[-1]) for repo, repo_path, folder, label in MODELS]:
            if os.path.exists(target):
                total += Path(target).stat().st_size
        for partial in Path(os.path.join(ROOT, "_hf")).rglob("*"):
            if partial.is_file():
                total += partial.stat().st_size
        print("\\r📥 %.1f GB on disk" % (total / 1e9), end="", flush=True)
print()
for f in futures:
    label, state, seconds = f.result()
    print("  %s — %s%s" % (label, state, " (%.0f s)" % seconds if seconds else ""))
free = subprocess.run(["df", "-h", "/content"], capture_output=True, text=True).stdout.splitlines()[-1].split()[-2]
print("Disk free (/content):", free)
if MODELS_ON_DRIVE:
    kept_total = 0
    for repo, repo_path, folder, label in MODELS:
        kept = os.path.join(DRIVE_CACHE, folder, repo_path.split("/")[-1])
        if os.path.exists(kept):
            kept_total += Path(kept).stat().st_size
    print("Drive cache (persistent): %.1f GB" % (kept_total / 1e9))
"""

code4 = """#@title 🚀 Step 4: Start ComfyUI and open the editor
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
print("✅ ComfyUI is up.")
from google.colab import output
output.serve_kernel_port_as_window(8188, path="/h3take/editor")

# Optional public tunnel — flip PUBLIC_LINK = False in Step 1 to skip.
if PUBLIC_LINK:
    # A Cloudflare quick tunnel: a public URL anyone can open. Honored fully by the notebook,
    # but it exposes this editor and the whole render workflow to the internet for this
    # session's lifetime. Close it by ending the Colab runtime (killing the tab).
    import threading, urllib.request, re, time
    try:
        bin_path = "/content/cloudflared"
        if not os.path.exists(bin_path):
            urllib.request.urlretrieve(
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                bin_path)
            os.chmod(bin_path, 0o755)
        def tunnel_loop():
            while True:
                proc = subprocess.Popen([bin_path, "tunnel", "--url", "http://127.0.0.1:8188"],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1)
                for line in proc.stdout:
                    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
                    if m and not print_done["seen"]:
                        print_done["seen"] = True
                        print("PUBLIC LINK — anyone who opens it sees your editor and can drive the render:")
                        print("  " + m.group(0))
                        print("")
                        print("Use the Colab window above instead if you do not want a public link.")
                proc.wait()
                time.sleep(5)
        print_done = {"seen": False}
        t = threading.Thread(target=tunnel_loop, daemon=True)
        t.start()
        time.sleep(12)
    except Exception as e:
        print("Tunnel unavailable (%s) — the Colab window above still has the editor." % e)
"""

code5 = """#@title 🎥 Step 5: Build the lipsync clips
#@markdown Upload the character still and the song into the Files pane (or fix the paths in Step 1) before running this cell.
#@markdown The song is uploaded first here, so its real length is known. This cell then builds one clip per CLIP_SECONDS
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
    raise SystemExit("Missing files — character still: %s, song: %s. Drop them into the Files pane (or fix the paths in Step 1), then re-run the cell." % (CHARACTER, SONG))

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

project_fields = {"style": "Highly realistic live-action", "profile": PROFILE, "sizes": {"draft": RENDER_SIZE, "final": RENDER_SIZE}}
if SMALL_ENCODER:
    # The 4B encoder + the projection — the pack's own shape for not fitting the 32B.
    project_fields["text_encoder"] = "qwen3vl_4b_int8_convrot.safetensors"
    project_fields["text_projection"] = "mmh3-4b-ClipProj-v3.1.safetensors"

ops = [
    {"op": "set_project", "fields": project_fields},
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

code6 = """#@title ⏳ Step 6: Wait for the render and optionally try a motion-transfer ref-video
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
    hero_id = next((c.get("id") for c in (project.get("cast") or []) if c.get("name") == "Hero"), None) or (project.get("cast") or [{}])[0].get("id")
    if not hero_id:
        raise SystemExit("No cast member found in this project — the lipsync build did not run, or the cast was removed.")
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
        {"op": "add_motion_transfer", "clip": ref_clip_id, "motion": {"cast": hero_id}, "action": "", "name": "Motion transfer", "as": "motion",
         "in": 0, "out": ref_frames},
        {"op": "render", "clip": "$motion", "quality": QUALITY},
    ]
    print("🎬 Queuing motion transfer...")
    reply = call("POST", "/project/%s/ops" % PROJECT, {"ops": motion_ops}, timeout=3600)
    print(json.dumps(reply, indent=1, ensure_ascii=False)[:2000])
else:
    print("\\n⏭️  No reference video — skipping motion transfer. Drop a video in the Files pane and re-run.")
"""

code7 = """#@title 📦 Step 7: Pack the project for download
#@markdown Packs the project, with every take, into one file you can download from the Files pane.
import os, tarfile
packed = "/content/%s_from_colab.tar" % PROJECT
with tarfile.open(packed, "w") as tar:
    tar.add(os.path.join(ROOT, "output", "h3take_projects", PROJECT), arcname="h3take_projects/" + PROJECT)
print(packed, "%.0f MB" % (os.path.getsize(packed) / 1e6))
print("✅ The project is on the Files pane. Carry it home to your own ComfyUI's output folder.")
"""

md8 = """## Notes

- **The checkpoint is the GGUF Q3_K_M.** The pack says INT8 needs a 24 GB+ card; on a T4 (16 GB) the 14B GGUF at 7.4 GB is the supported file. It gives up some detail — listen to the audio, and check the face close-up before you keep a take.
- **Restart loses the models** — /content is ephemeral; a new session re-downloads (~18 GB 4B path / ~28 GB 32B path; the GGUF checkpoint is 7.4 GB). OPT-IN via `MODELS_ON_DRIVE = True` keeps a Drive cache.
- **The small encoder (4B) is the T4 path.** With `SMALL_ENCODER = True` (the default here), Step 5 asks the project for the 4B encoder and the 26 MB projection — about 4.9 GB instead of 15.7 GB. The pack warns it knows less: named people and speech in languages other than English suffer most. For a fully English line with one character it holds up; listen to every spoken line. Set `SMALL_ENCODER = False` and the 32B in Step 3 is used instead — you need a card that can hold it.
- **Character sheet.** The still is one picture of the face, not a sheet. If you can, give the cast 3–8 pictures cropped tight — face and head from a few angles (front, three-quarter, side), no fixed outfit in any of them. Tight crops hold the face. One or two pictures per look, cropped below the chin, and never a face in the look picture.
- **Ref-video (optional).** Bring a reference video into the Files pane, set `REF_VIDEO` in Step 1, and Step 6 queues a motion-transfer clip. The source footage stays untouched — motion transfer adds a new take next to it. See `docs/motion-transfer.md` in the pack for the modes (replace, new scene, pose choreography) and models.
- **Logs.** ComfyUI writes to `/content/comfyui.log`. `!tail -50 /content/comfyui.log` shows the end of it.
- **The editor link.** Step 4 opens the editor in a Colab window (your own browser). If `PUBLIC_LINK = True` (Step 1), a Cloudflare quick tunnel is also started and the editor gets a public URL — printed in the cell output and printed again with the tunnel. **Anyone who opens that URL sees your editor and can drive the render.** Set `PUBLIC_LINK = False` to skip it.
- **The editor is not a Gradio app** — there is no public link by default; the editor is a ComfyUI web extension opened in its own tab.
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
code_cell(code4)
code_cell(code5)
code_cell(code6)
code_cell(code7)
md_cell(md8)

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
