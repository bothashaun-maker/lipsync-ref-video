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

**Quick start:** choose **Runtime → Change runtime type → T4 GPU**, run **Step 1** → **Step 2** → **Step 3** → **Step 4**. Step 4 prints ONE public URL only after it is verified live (ComfyUI page + H3 Editor API + H3 Editor extension). Open that URL and click **H3 Editor** in the sidebar. If the editor shows a **Get the models** panel, click **Not now** — it only checks for the 32B encoder; the 4B encoder + projection are already installed and the project is set to use them. Upload your character still and your song in the editor, and run the take there. Do not rerun Steps 1–3 if Step 4 already printed a link.

## 🎛️ How to get a good render

1. **The face is the whole job.** Give the character 3–8 pictures of the face and head from a few angles — front, three-quarter, side — cropped tight, with no fixed outfit (the RefMix lesson from the H3 video). For several looks, add one or two pictures of the character in each outfit, cropped below the chin — a face in the look picture reads as a second person.
2. **One shot, one look.** A look change in the middle of a shot carries the old clothes with it; start a new shot at the change. Aim for 5–10 seconds per shot — the pack renders 0.5–60 s clips and snaps them to renderable lengths.
3. **The prompt describes motion, not the picture.** The already-rendered still carries the scene; the action must change something. A picture-only prompt makes the model invent a story in whatever it invents.
4. **Match the song.** The editor queues shots per slice of the song at your chosen size. 1280×704 is the nearest ~720p the editor's 32px grid allows (1280×720 is refused); the default renders 1024×576. Upscale the finished cuts afterwards, as you planned.
5. **The checkpoint is a GGUF.** A T4 (16 GB) cannot hold the pack's INT8 checkpoint (16.4 GB) — the pack says INT8 is for 24 GB+ cards. This notebook downloads the GGUF Q3_K_M (7.4 GB) instead. Smaller means some detail gives up; check the face and the audio before you keep a take.
6. **The small encoder for a tight card.** When the 32B text encoder does not fit a T4, `SMALL_ENCODER = True` (Step 1) pulls a 4B encoder plus the 26 MB projection instead — the pack documents this for exactly that case. It knows less: named people and speech in other languages suffer. English, one character, clean prompts — it works. Listen to every line it speaks.
7. **The 4B encoder is wired in automatically.** Step 3 downloads the 4B + projection and Step 4 sets the project to use them. The editor's "Get the models" panel checks only for the 32B and can falsely ask for downloads — click **Not now**, do not download. You can verify the choice in the Project tab (Edit beside Model files).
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
#@markdown ComfyUI is embedded in this cell output (private to you). The editor is the H3 Editor tab inside the ComfyUI page. If PUBLIC_LINK is on, ONE public URL is printed only after it is verified reachable.
import os, subprocess, sys, time, urllib.request

import torch
if not torch.cuda.is_available():
    raise SystemExit("NO GPU — CUDA is not available in this runtime. Pick a GPU runtime first: Runtime, Change runtime type, T4 GPU.")

if not globals().get("COMFY") or COMFY.poll() is not None:
    LOG = open("/content/comfyui.log", "a")
    # --listen 0.0.0.0 so Colab's port proxy can reach it. --disable-cuda-malloc: with
    # PyTorch's async CUDA allocator, a second final in a row ended the process.
    COMFY = subprocess.Popen([sys.executable, "main.py", "--listen", "0.0.0.0", "--port", "8188", "--disable-cuda-malloc"],
                             cwd=ROOT, stdout=LOG, stderr=subprocess.STDOUT)

def _local_ok(path):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8188" + path, timeout=3) as r:
            return r.status == 200
    except Exception:
        return False

for _ in range(180):
    if _local_ok("/") and _local_ok("/h3take/api/projects"):
        break
    if COMFY.poll() is not None:
        raise SystemExit("ComfyUI stopped. The end of its log:\\n" + open("/content/comfyui.log").read()[-3000:])
    time.sleep(2)
else:
    raise SystemExit("ComfyUI did not serve its page and API in six minutes. See /content/comfyui.log")
print("✅ ComfyUI is up.")
print("The ONE working public link is printed at the bottom of this cell only after it passes a live HTTP check.")
print("")
print("Open the editor: on that page, click H3 Editor in the sidebar (or the Open H3 Editor menu item).")
print("The editor is NOT a standalone page — it loads inside the ComfyUI page.")

# The editor's "Get the models" panel checks only for the 15.7 GB 32B encoder and opens
# even when the 4B encoder + projection are already installed. Point the project at the
# installed 4B files so Automatic never asks for the missing 32B.
if SMALL_ENCODER:
    import json as _json

    def _h3(method, path, body=None):
        data = None if body is None else _json.dumps(body).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:8188/h3take/api" + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return _json.loads(r.read().decode("utf-8"))

    try:
        listing = _h3("GET", "/projects")
        folders = listing.get("projects") or []
        if not folders:
            created = _h3("POST", "/projects", {"name": "First scene"})
            folder = created.get("folder")
        else:
            folder = folders[0]
        project = _h3("GET", "/project/" + folder)
        if not (project.get("models") or {}).get("clip"):
            project["models"] = {"clip": "qwen3vl_4b_int8_convrot.safetensors",
                                 "projection": "mmh3-4b-ClipProj-v3.1.safetensors"}
            _h3("PUT", "/project/" + folder + "?client=notebook", project)
        print("✅ Project '%s' uses the installed 4B encoder + projection." % folder)
    except Exception as e:
        print("⚠️ Could not set the 4B encoder on the project automatically: %s" % e)
    print("")
    print("⚠️ IF THE EDITOR SHOWS A 'GET THE MODELS' PANEL: click 'Not now' — do NOT click Download.")
    print("   It checks only for the 15.7 GB 32B encoder. The 4B encoder + projection are already")
    print("   installed and the project is already set to use them. Nothing else needs downloading.")
print("=" * 78)
print("MODEL SELECTION — the notebook downloads files, the editor picks what renders.")
print("=" * 78)
print("Checkpoint: the only one installed is the GGUF Q3_K_M (7.4 GB). The editor's")
print("HyperFlow profile picks it, since it is the only file it finds.")
print("")
print("Text encoder: the editor's default is the 32B (15.7 GB), which is NOT downloaded.")
print("With SMALL_ENCODER = True (the default), the 4B + projection are installed and the")
print("project is set to use them automatically. IF THE EDITOR OPENS A 'GET THE MODELS' PANEL,")
print("CLICK 'NOT NOW' — it checks only for the 32B; do NOT click Download.")
print("To check: Project tab → Edit beside Model files → Text encoder should show qwen3vl_4b...")
print("with Projection = mmh3-4b-ClipProj-v3.1 (Automatic).")
print("=" * 78)

# Optional public tunnel — flip PUBLIC_LINK = False in Step 1 to skip.
# Only ONE public link is printed, and only after an actual HTTP request through
# the tunnel returns 200. No "warming up" URL is printed: opening a quick-tunnel
# URL before its route is live is what produced the Cloudflare 403 page.
if PUBLIC_LINK:
    import atexit, json, re, stat, threading

    def _first_line(e):
        return str(e).splitlines()[0][:200]

    def _dns_published(host):
        try:
            req = urllib.request.Request("https://cloudflare-dns.com/dns-query?name=%s&type=A" % host,
                                         headers={"accept": "application/dns-json"})
            return bool(json.loads(urllib.request.urlopen(req, timeout=5).read()).get("Answer"))
        except Exception:
            return None

    def _public_check(url):
        try:
            req = urllib.request.Request(url + "/", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=12) as r:
                html = r.read().decode("utf-8", "replace")
                if r.status != 200 or "ComfyUI" not in html:
                    return False, "root HTTP %s" % r.status
            for path, needle in (("/h3take/api/projects", None), ("/extensions", "comfyui-h3-editor")):
                req = urllib.request.Request(url + path, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=12) as r:
                    body = r.read().decode("utf-8", "replace")
                    if r.status != 200 or (needle and needle not in body):
                        return False, "%s HTTP %s" % (path, r.status)
            return True, "HTTP 200: ComfyUI page + H3 Editor API + H3 Editor extension"
        except Exception as e:
            return False, "HTTP %s" % (getattr(e, "code", None) or type(e).__name__)

    def start_cloudflare_tunnel(port):
        found = {"url": None, "registered": False, "proc": None, "log": []}
        binary = "/tmp/cloudflared"
        try:
            if not os.path.exists(binary):
                tmp = binary + ".part"
                urllib.request.urlretrieve(
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", tmp)
                os.replace(tmp, binary)
                os.chmod(binary, os.stat(binary).st_mode | stat.S_IEXEC)
            tunnel = subprocess.Popen(
                [binary, "tunnel", "--url", "http://127.0.0.1:%d" % port, "--no-autoupdate", "--protocol", "http2"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            found["proc"] = tunnel
            atexit.register(lambda: tunnel.poll() is None and tunnel.kill())
        except Exception as e:
            print("⚠️ Cloudflare tunnel unavailable: %s" % _first_line(e))
            return found

        def _watch():
            for line in tunnel.stdout:  # keep draining so cloudflared never blocks on a full pipe
                found["log"] = (found["log"] + [line.strip()])[-8:]
                match = re.search(r"https://(?!api\\.)[a-z0-9-]+\\.trycloudflare\\.com", line)
                if match and not found["url"]:
                    found["url"] = match.group(0)
                if "Registered tunnel connection" in line:
                    found["registered"] = True

        threading.Thread(target=_watch, daemon=True).start()
        return found

    cf = start_cloudflare_tunnel(8188)
    public_url, deadline = None, time.time() + 180
    last_status = "waiting for cloudflared to print a URL"
    while time.time() < deadline:
        if cf["proc"] is not None and cf["proc"].poll() is not None:
            last_status = "cloudflared exited: %s" % (cf["log"][-1][:200] if cf["log"] else "no output")
            break
        if cf["url"] and cf["registered"]:
            if _dns_published(cf["url"].split("//", 1)[1]) is not False:
                ok, detail = _public_check(cf["url"])
                last_status = "public URL check: %s" % detail
                if ok:
                    public_url = cf["url"]
                    break
        time.sleep(3)

    print("")
    print("=" * 78)
    if public_url:
        print("🌐 OPEN THIS LINK — %s" % last_status)
        print("")
        print("    %s" % public_url)
        print("")
        print("Anyone with this link sees your ComfyUI page and the H3 Editor tab in its sidebar.")
        print("This link dies when the runtime stops or restarts.")
    else:
        print("⚠️ No public link verified: %s" % last_status)
        print("Do NOT rerun Steps 1-3 — the runtime and models are still running. Check /content/comfyui.log instead.")
    print("=" * 78)
else:
    print("PUBLIC_LINK is False — no browser link was created. Set PUBLIC_LINK = True in Step 1.")

"""

md5 = """## Notes

- **The editor is the surface.** Step 4 prints one verified public link (no embedded iframe, no popup tab, no localhost link). Open that link and click H3 Editor in the sidebar. If the editor's **Get the models** panel opens, click **Not now** — do not download. That panel only checks for the 15.7 GB 32B text encoder; Step 4 already installed the 4B encoder + projection and pointed the project at them. Upload your character still there (Cast panel → Add → drag-and-drop), add your song as the track, and run the take in the editor. The notebook does no builds, no ops, no file handling beyond this.
- **No preloaded paths.** There is no file or folder list anywhere in this notebook. Upload in the editor, whenever you are ready. If you want a fixed size, the editor starts you at 1024×576 — the 32px grid refuses literal 720p (1280×720); 1280×704 is the nearest.
- **The checkpoint is the GGUF Q3_K_M.** The pack says INT8 needs a 24 GB+ card; on a T4 (16 GB) the 14B GGUF at 7.4 GB is the supported file. It gives up some detail — check the face and the audio before you keep a take.
- **The small encoder (4B) is the T4 path — and it is a project setting, not a notebook default.** Step 3 downloads the 4B + projection, and Step 4 writes both into the project's `models` setting automatically. **If the editor opens its "Get the models" panel, click "Not now" and do NOT download:** that panel checks only for the 15.7 GB 32B encoder and falsely treats the installed 4B + projection as missing. You can confirm in the Project tab (Edit beside Model files): Text encoder = `qwen3vl_4b_int8_convrot.safetensors`, Projection = `mmh3-4b-ClipProj-v3.1.safetensors`. The pack warns the 4B knows less: named people and speech in languages other than English suffer most. Set `SMALL_ENCODER = False` and the 32B in Step 3 is used instead — you need a card that can hold it.
- **Restart loses the models** — /content is ephemeral; a new session re-downloads (~18 GB 4B path / ~28 GB 32B path). OPT-IN via `MODELS_ON_DRIVE = True` keeps a Drive cache.
- **Character sheet.** The still is one picture of the face, not a sheet. If you can, give the cast 3–8 pictures cropped tight — face and head from a few angles (front, three-quarter, side), no fixed outfit in any of them. Tight crops hold the face. One or two pictures per look, cropped below the chin, and never a face in the look picture.
- **Ref-video (optional).** Bring a reference video into the editor and upload it there — the editor handles motion transfer from it. See the pack's `docs/motion-transfer.md` for the modes and models.
- **The editor link.** Step 4 starts ComfyUI and a Cloudflare quick tunnel, then prints **one** public URL only after a live check confirms the ComfyUI page returns 200, the H3 Editor API returns 200, and the H3 Editor extension is listed. No iframe, no popup tab, no `localhost` link, and no "warming up" URL. **Anyone who opens that URL sees your ComfyUI page and the H3 Editor tab in its sidebar and can drive the render.** The link dies when the runtime stops or restarts. Set `PUBLIC_LINK = False` in Step 1 to skip the tunnel.
- **The editor is not a Gradio app** — it is a ComfyUI web extension loaded inside the ComfyUI page.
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
