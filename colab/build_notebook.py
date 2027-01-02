import json

CELLS = []

md0 = """<div style='text-align: center; padding: 30px; background: linear-gradient(135deg, #0f0e0e 0%, #14242a 100%); border-radius: 15px; margin: 10px 0; box-shadow: 0 10px 30px rgba(0,0,0,0.4);'>
  <h1 style='color: #f3f1ec; margin: 0 0 8px 0; font-size: 2.3em; letter-spacing: -0.02em;'>🎵 Lipsync &amp; Ref-Video Studio</h1>
  <h3 style='color: #7fd8d8; margin: 0 0 5px 0; font-weight: 400;'>Google Colab T4 Edition | MiniMax H3 Ref2VA</h3>
  <p style='color: #a3a3ab; margin: 0;'>The notebook starts ComfyUI and the editor. The upload and the render happen in the editor.</p>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/ComfyUI-0.45-16a34a?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/H3%20Editor-0.21.0-e0a24a?style=for-the-badge&logoColor=white" />
  <img src="https://img.shields.io/badge/MiniMax%20H3-ref2va-0f0e0e?style=for-the-badge&logoColor=white" />
  <img src="https://img.shields.io/badge/Colab-T4%20GPU-4285F4?style=for-the-badge&logo=google-colab&logoColor=white" />
</p>

**Quick start:** choose **Runtime → Change runtime type → T4 GPU**, run **Step 1** → **Step 2** → **Step 3** → **Step 4**, then open the editor link (the Colab window, or the public link if you kept `PUBLIC_LINK = True`). Upload your character still and your song in the editor, and run the take there.

## 🎛️ How to get a good render

1. **The face is the whole job.** Give the character 3–8 pictures of the face and head from a few angles — front, three-quarter, side — cropped tight, with no fixed outfit (the RefMix lesson from the H3 video). For several looks, add one or two pictures of the character in each outfit, cropped below the chin — a face in the look picture reads as a second person.
2. **One shot, one look.** A look change in the middle of a shot carries the old clothes with it; start a new shot at the change. Aim for 5–10 seconds per shot — the pack renders 0.5–60 s clips and snaps them to renderable lengths.
3. **The prompt describes motion, not the picture.** The already-rendered still carries the scene; the action must change something. A picture-only prompt makes the model invent a story in whatever it invents.
4. **Match the song.** The editor queues shots per slice of the song at your chosen size. 1280×704 is the nearest ~720p the editor's 32px grid allows (1280×720 is refused); the default renders 1024×576. Upscale the finished cuts afterwards, as you planned.
5. **The checkpoint is a GGUF.** A T4 (16 GB) cannot hold the pack's INT8 checkpoint (16.4 GB) — the pack says INT8 is for 24 GB+ cards. This notebook downloads the GGUF Q3_K_M (7.4 GB) instead. Smaller means some detail gives up; check the face and the audio before you keep a take.
6. **The small encoder for a tight card.** When the 32B text encoder does not fit a T4, `SMALL_ENCODER = True` (Step 1) pulls a 4B encoder plus the 26 MB projection instead — the pack documents this for exactly that case. It knows less: named people and speech in other languages suffer. English, one character, clean prompts — it works. Listen to every line it speaks.
7. **Pick the 4B encoder in the editor before the first render.** The notebook downloads the 4B + projection, but the editor's default text encoder is the 32B — which is NOT downloaded. Pick it in the Project tab (Edit beside Model files) or in Models and their settings. A project that names a small encoder without its projection falls back to the 32B and fails.
8. **The editor opens before anything is uploaded.** There are no preloaded paths. Upload the character and the song in the editor, in the canvas. If you have a reference video, upload it too — the editor handles motion transfer from it.

Nothing in this notebook touches your files before you do. Open the editor and do the work there.
"""

code1 = """#@title 📦 Step 1: Settings
#@markdown Pick the GPU runtime (Runtime, Change runtime type) before anything else, then run this cell. Nothing here points at files — no paths, no uploads.
MODELS_ON_DRIVE = False      # @param {type:"boolean"} -- opt-in only: keep a Drive cache copy. Plain /content works for an ~18 GB set on a 112 GB runtime
PUBLIC_LINK = True           # @param {type:"boolean"} -- True: a Cloudflare quick tunnel gives you a public URL to the editor. Anyone who opens it sees the editor and can drive the render for this session's lifetime. False: only the Colab window.
COMFYUI_REF = "v0.45.0"      # @param {type:"string"}
EDITOR_REF = "fb1deb5"      # @param {type:"string"} -- H3 Editor 0.21.0, pinned
SMALL_ENCODER = True       # @param {type:"boolean"} -- True on a T4: the 4B encoder + 26 MB projection (~4.9 GB) instead of the 32B (15.7 GB). The pack says to use it only when the 32B does not fit; it knows less — speech and named people suffer most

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
try:
    import torch
    assert torch.cuda.is_available(), "torch reports no CUDA device"
except Exception as e:
    raise SystemExit("NO GPU — this runtime has no CUDA device (%s). Pick a GPU runtime first: Runtime, Change runtime type, T4 GPU — then run this notebook again." % e)
print("CUDA: OK — %s" % torch.cuda.get_device_name(0))
print("This notebook installs ComfyUI + the models, opens the editor — then you do the work there.")
"""

code2 = """#@title 📦 Step 2: Install ComfyUI and H3 Editor (pinned)
import os, subprocess, sys

import torch
if not torch.cuda.is_available():
    raise SystemExit("NO GPU — this runtime has no CUDA device. Pick a GPU runtime first: Runtime, Change runtime type, T4 GPU. Nothing was installed.")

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

# The pip install above can leave torch without CUDA support (a CPU build sneaks in if the
# default index wins). Verify and repair — the way the ACE notebook does. Driver is
# probed first so the right CUDA build is pulled.
def _torch_check():
    import torch
    print("torch: %s | torch cuda build: %s" % (torch.__version__, torch.version.cuda))
    return torch.cuda.is_available()

try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                        capture_output=True, text=True, timeout=20).stdout.strip()
    driver = int(out.split(".")[0]) if out else 0
except Exception:
    driver = 0
print("GPU driver:", driver or "unknown")
if not _torch_check():
    index = "cu130" if driver >= 580 else "cu126"
    url = "https://download.pytorch.org/whl/%s" % index
    print("⚠️  Installed torch has no CUDA support — installing the CUDA build (%s)" % index)
    sh(sys.executable, "-m", "pip", "install", "-q", "--upgrade", "torch", "torchvision", "--index-url", url)
    if not _torch_check():
        raise SystemExit("torch still has no CUDA support after repair. The runtime cannot render — pick a GPU runtime and re-run.")
print("CUDA: OK — %s" % torch.cuda.get_device_name(0))
"""

code3 = """#@title 📦 Step 3: Get the models — only what this notebook needs
#@markdown Models land in /content — your runtime's own disk. A ~18 GB set fits comfortably on a 112 GB runtime. A restart
#@markdown loses them and re-downloads. If you set MODELS_ON_DRIVE = True, a Drive cache is kept instead. The live line redraws and shows bytes on disk.
import torch
if not torch.cuda.is_available():
    raise SystemExit("NO GPU — this runtime has no CUDA device. Pick a GPU runtime first: Runtime, Change runtime type, T4 GPU. No models were downloaded.")
# Each entry: (repo, file in the repo, ComfyUI folder under models/, label)
# The checkpoint is the GGUF Q8_0-class file, not the INT8 safetensors: the pack
# itself recommends INT8 only on 24 GB+ cards. On a T4 (16 GB) the GGUF is the
# supported file. Q3_K_M is the smallest quantization (7.4 GB).
if SMALL_ENCODER:
    # The 4B encoder + 26 MB projection, instead of the 32B (~15.7 GB). The pack's own docs say to use this only
    # when the 32B does not fit; it knows less (named people, speech in other languages). The project you build in
    # the editor selects it in its Model settings — this cell only downloads the files.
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
#@markdown The editor opens in its own tab — that is where you upload your character, song, and reference video, and where the take happens. The notebook does nothing further.
import os, subprocess, sys, time, urllib.request

import torch
if not torch.cuda.is_available():
    raise SystemExit("NO GPU — CUDA is not available in this runtime. Pick a GPU runtime first: Runtime, Change runtime type, T4 GPU.")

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
print("✅ ComfyUI is up. The ComfyUI page opens in a new tab — the editor is a sidebar tab in it.")
from google.colab import output
output.serve_kernel_port_as_window(8188)

print("")
print("Open the editor: in the new tab, click H3 Editor in the sidebar (or the Open H3 Editor menu item).")
print("The editor is NOT a standalone page — it loads inside the ComfyUI window.")
print("=" * 78)
print("MODEL SELECTION — the notebook downloads files, the editor picks what renders.")
print("=" * 78)
print("Checkpoint: the only one installed is the GGUF Q3_K_M (7.4 GB). The editor's")
print("HyperFlow profile picks it, since it is the only file it finds.")
print("")
print("Text encoder: the editor's default is the 32B (15.7 GB), which is NOT downloaded.")
print("With SMALL_ENCODER = True (the default), the file on disk is the 4B + projection.")
print("You MUST pick it in the editor, or the first render will fail:")
print("  Project tab  →  Edit beside Model files  →  Text encoder  →  qwen3vl_4b...")
print("  (or open Models and their settings and pick it there).")
print("The 4B shows there as a projection-driven encoder. A project that names a")
print("small encoder without a projection falls back to the 32B and fails.")
print("=" * 78)

# Optional public tunnel — flip PUBLIC_LINK = False in Step 1 to skip.
# This is the same mechanism the ACE notebook uses: a background supervisor that
# retries up to 4 times, verifies DNS, prints the link once it resolves, and
# replaces a dropped tunnel. The link is NOT known until the tunnel is up.
if PUBLIC_LINK:
    import atexit, stat, threading, re

    def _first_line(e):
        return str(e).splitlines()[0][:200]

    def _dns_published(host):
        try:
            req = urllib.request.Request("https://cloudflare-dns.com/dns-query?name=%s&type=A" % host,
                                         headers={"accept": "application/dns-json"})
            return bool(json.loads(urllib.request.urlopen(req, timeout=5).read()).get("Answer"))
        except Exception:
            return None

    def start_cloudflare_tunnel(port):
        # Opens a Cloudflare quick tunnel in the background and keeps it open.
        found = {"url": None, "ready": False, "late": False, "proc": None}
        binary = "/tmp/cloudflared"
        for attempt in range(3):
            try:
                if not os.path.exists(binary):
                    urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                                               binary + ".part")
                    os.replace(binary + ".part", binary)
                    os.chmod(binary, os.stat(binary).st_mode | stat.S_IEXEC)
                break
            except Exception as e:
                if attempt == 2:
                    print("⚠️ Cloudflare tunnel unavailable (cloudflared download failed: %s)" % _first_line(e))
                    return found
                time.sleep(3)
        atexit.register(lambda: found["proc"] and found["proc"].kill())

        def open_tunnel(protocol):
            state = {"url": None, "registered": False, "log": []}
            cmd = [binary, "tunnel", "--url", "http://127.0.0.1:%d" % port, "--no-autoupdate"] + (["--protocol", protocol] if protocol else [])  # root page serves ComfyUI; the editor is the sidebar tab
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

            def read():
                for line in proc.stdout:
                    state["log"] = (state["log"] + [line.strip()])[-6:]
                    match = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", line)
                    if match and not state["url"]:
                        state["url"] = match.group(0)
                    if "Registered tunnel connection" in line:
                        state["registered"] = True

            threading.Thread(target=read, daemon=True).start()
            return proc, state

        def show(url):
            found.update(url=url, ready=True)
            if found["late"]:
                print("🌐 Cloudflare: %s" % url)
                sys.stdout.flush()

        def supervise():
            tries, last = 0, ""
            while tries < 4:
                tries += 1
                proc, state = open_tunnel("http2" if tries < 4 else None)
                found["proc"] = proc
                deadline = time.time() + 60
                while time.time() < deadline and proc.poll() is None and not (state["registered"] and state["url"]):
                    time.sleep(1)
                if not (state["registered"] and state["url"]):
                    last = next((l for l in reversed(state["log"]) if "ERR" in l or "error" in l.lower()), state["log"][-1] if state["log"] else "")
                    proc.kill()
                    continue
                host = state["url"].split("//", 1)[1]
                settle = time.time() + 45
                while time.time() < settle and proc.poll() is None:
                    published = _dns_published(host)
                    if published or (published is None and time.time() > settle - 30):
                        break
                    time.sleep(3)
                if proc.poll() is not None:
                    continue
                show(state["url"])
                proc.wait()
                found["ready"], found["late"] = False, True
                print("⚠️ The Cloudflare tunnel closed; opening a new one (the link will change)")
                sys.stdout.flush()
                tries = 0
            print("⚠️ No Cloudflare link after 4 tries. cloudflared said: %s" % (last[:200] or "nothing"))
            sys.stdout.flush()

        threading.Thread(target=supervise, daemon=True).start()
        return found

    import json, sys
    cf = start_cloudflare_tunnel(8188)
    # The ACE notebook waits here and prints the link only once the tunnel is ready.
    # The background thread keeps the tunnel up; the cell itself prints the link
    # deterministically from the main thread so the URL is actually visible.
    deadline = time.time() + 90
    while not cf["ready"] and time.time() < deadline:
        time.sleep(1)
    if cf["ready"]:
        print("🌐 Cloudflare: %s" % cf["url"])
        print("Anyone who opens this URL sees your editor and can drive the render.")
    else:
        print("🌐 Cloudflare: not up yet — the background thread is still retrying.")
        print("If it never comes up, the editor is still at the Colab window above.")

"""

md5 = """## Notes

- **The editor is the surface.** Step 4 opens the editor in a tab. Upload your character still there (Cast panel → Add → drag-and-drop), add your song as the track, and run the take in the editor. The notebook does no builds, no ops, no file handling beyond this.
- **No preloaded paths.** There is no file or folder list anywhere in this notebook. Upload in the editor, whenever you are ready. If you want a fixed size, the editor starts you at 1024×576 — the 32px grid refuses literal 720p (1280×720); 1280×704 is the nearest.
- **The checkpoint is the GGUF Q3_K_M.** The pack says INT8 needs a 24 GB+ card; on a T4 (16 GB) the 14B GGUF at 7.4 GB is the supported file. It gives up some detail — check the face and the audio before you keep a take.
- **The small encoder (4B) is the T4 path — and it is a project setting, not a notebook default.** Step 3 downloads the 4B + projection. The editor's default text encoder is the 32B, which is NOT installed. Pick the 4B in the Project tab (Edit beside Model files) or in Models and their settings before the first render. A project that names a small encoder without its projection falls back to the 32B and fails. The pack warns it knows less: named people and speech in languages other than English suffer most. Set `SMALL_ENCODER = False` and the 32B in Step 3 is used instead — you need a card that can hold it.
- **Restart loses the models** — /content is ephemeral; a new session re-downloads (~18 GB 4B path / ~28 GB 32B path). OPT-IN via `MODELS_ON_DRIVE = True` keeps a Drive cache.
- **Character sheet.** The still is one picture of the face, not a sheet. If you can, give the cast 3–8 pictures cropped tight — face and head from a few angles (front, three-quarter, side), no fixed outfit in any of them. Tight crops hold the face. One or two pictures per look, cropped below the chin, and never a face in the look picture.
- **Ref-video (optional).** Bring a reference video into the editor and upload it there — the editor handles motion transfer from it. See the pack's `docs/motion-transfer.md` for the modes and models.
- **The editor link.** Step 4 opens the editor in a Colab window (your own browser). If `PUBLIC_LINK = True` (Step 1), a Cloudflare quick tunnel is also started and the editor gets a public URL — printed in the cell output. **Anyone who opens that URL sees your editor and can drive the render.** Set `PUBLIC_LINK = False` to skip it.
- **The editor is not a Gradio app** — there is no public link by default; the editor is a ComfyUI web extension opened in its own tab.
- **The canvas workflow.** `workflows/Lipsync_Ref_Video_Studio.json` in this repo is the manual canvas version — three media nodes with auto-upload buttons (character image, song audio, reference video), wired to the H3 Take. Import it into the editor's own canvas if you want it. It needs the same GGUF checkpoint and models as the notebook.
- **Logs.** ComfyUI writes to `/content/comfyui.log`. `!tail -50 /content/comfyui.log` shows the end of it.
"""

cells = []

def md_cell(source):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)})

def code_cell(source):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source.splitlines(keepends=True)})

md_cell(md0)
code_cell(code1)
code_cell(code2)
code_cell(code3)
code_cell(code4)
md_cell(md5)

def build():
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": cells,
    }
    return nb

if __name__ == "__main__":
    nb = build()
    with open("Lipsync_Ref_Video_Studio.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("wrote", len(cells), "cells")
