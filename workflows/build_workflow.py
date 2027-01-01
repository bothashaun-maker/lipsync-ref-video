#!/usr/bin/env python3
"""Build the Lipsync & Ref-Video canvas workflow from the H3 Editor's
"H3 Take - extend a clip.json" example.

Adds three upload widgets on the canvas (built-in media combo inputs, which
the frontend auto-attaches an upload button to):
  - LoadImage  -> character still -> ref_images.ref_image_0
  - LoadAudio  -> song            -> H3Take.source_audio (audio_hold=full)
  - LoadVideo  -> ref video       -> ref_videos.ref_video_0 +
                                     ref_video_audios.ref_video_audio_0

Reuses the whole H3Take/hyperflow/sampler graph unchanged. Only the widget
values that select the mode change (ref2va checkpoint, audio_hold=full,
video_mode=off since the ref video is a reference, not a held span).
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2] / "ltx-director" / "comfyui-h3-editor"
SRC = REPO / "example_workflows" / "H3 Take - extend a clip.json"
DST = Path(__file__).parent / "Lipsync_Ref_Video_Studio.json"

d = json.loads(SRC.read_text(encoding="utf-8"))


def node(nid):
    n = next((n for n in d["nodes"] if n["id"] == nid), None)
    if n is None:
        raise SystemExit(f"node {nid} missing")
    return n


def assert_input(n, index, expected_name):
    actual = n["inputs"][index].get("name")
    if actual != expected_name:
        raise SystemExit(f"node {n['id']} input {index} is {actual!r}, expected {expected_name!r}")


# -- 1. HyperFlow loader: reference (ref2va) model
loader = node(1)
assert_input(loader, 0, "unet_name")
loader["widgets_values"][0] = "hyperflow/minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors"
loader["widgets_values_named"]["unet_name"] = loader["widgets_values"][0]

# -- 2. H3Take widgets
take = node(10)
assert_input(take, 6, "source_video")
assert_input(take, 11, "source_audio")
assert_input(take, 12, "ref_images.ref_image_0")
assert_input(take, 13, "ref_videos.ref_video_0")
assert_input(take, 14, "ref_video_audios.ref_video_audio_0")
assert_input(take, 16, "prompt")

prompt = (
    "Integrated multimodal description: [Shot 1] Live-action, cinematic — the character sings along lyrically with the song. "
    "The character is centered in warm light, the face and mouth move with the syllables, the room is dark and intimate.\n\n"
    "overall_soundscape: the song.\n\n"
    "non_diegetic_music: N/A"
)

take["widgets_values"] = [
    prompt,          # prompt
    1024,            # width
    576,             # height
    192,             # length  (~8s @ 24 fps)
    "ref2va",        # checkpoint — required for reference images
    "none",          # anchor
    "",              # mid_frames
    "off",           # video_mode — ref video is a reference, not a held span
    39,              # hold_frames (kept from example)
    "hold",          # strength
    0,               # keep
    "av",            # align
    0,               # video_feather
    0.95,            # context_noise (unused with video_mode off)
    "full",          # audio_hold — picture generated to an existing track (the song)
    8,               # audio_feather
    "match",         # ref_image_size
]
take["widgets_values_named"] = {
    "prompt": prompt,
    "width": 1024,
    "height": 576,
    "length": 192,
    "checkpoint": "ref2va",
    "anchor": "none",
    "mid_frames": "",
    "video_mode": "off",
    "hold_frames": 39,
    "strength": "hold",
    "keep": 0,
    "align": "av",
    "video_feather": 0,
    "context_noise": 0.95,
    "audio_hold": "full",
    "audio_feather": 8,
    "ref_image_size": "match",
}

# -- 3. LoadVideo (ref video): empty file, keep the upload input
ref_video = node(6)
assert_input(ref_video, 0, "file")
assert_input(ref_video, 1, "upload")
ref_video["widgets_values"][0] = ""
ref_video["widgets_values_named"]["file"] = ""

# -- 4. GetVideoComponents: keep as-is (images -> ref_video_0, audio -> ref_video_audio_0)

# -- 5. H3Take inputs: re-point ref_video links, drop source_video, add ref_image / source_audio
assert_input(take, 0, "clip")
assert_input(take, 1, "vae")
take["inputs"][6]["link"] = None                     # source_video — no longer used
take["inputs"][11]["link"] = 26                     # source_audio — from LoadAudio
take["inputs"][12]["link"] = 25                     # ref_image_0 — from LoadImage
take["inputs"][13]["link"] = 8                      # ref_video_0 — from GetVideoComponents images
take["inputs"][14]["link"] = 9                      # ref_video_audio_0 — from GetVideoComponents audio

# -- 6. Links: remap 8/9 to the ref inputs, add 25/26
links = {l[0]: l for l in d["links"]}
old_8, old_9 = links[8], links[9]
old_8[4] = 13   # dst input = ref_video_0 (src stays node 7, output 0)
old_9[4] = 14   # dst input = ref_video_audio_0 (src stays node 7, output 1)
links[25] = [25, 21, 0, 10, 12, "IMAGE"]  # LoadImage.IMAGE  -> in 12
links[26] = [26, 22, 0, 10, 11, "AUDIO"]  # LoadAudio.AUDIO  -> in 11
d["links"] = [links[i] for i in sorted(links)]

# -- 7. New nodes: LoadImage (character) + LoadAudio (song)
load_image = {
    "id": 21,
    "type": "LoadImage",
    "pos": [0, 1550],
    "size": [380, 100],
    "flags": {},
    "order": 20,
    "mode": 0,
    "inputs": [
        {"localized_name": "image", "name": "image", "type": "COMBO",
         "widget": {"name": "image"}, "link": None},
        {"localized_name": "choose file to upload", "name": "upload",
         "type": "IMAGEUPLOAD", "widget": {"name": "upload"}, "link": None},
    ],
    "outputs": [
        {"localized_name": "IMAGE", "name": "IMAGE", "type": "IMAGE", "links": [25]},
        {"localized_name": "MASK", "name": "MASK", "type": "MASK", "links": None},
    ],
    "properties": {"Node name for S&R": "LoadImage"},
    "widgets_values": ["", "image"],
    "widgets_values_named": {"image": "", "upload": "image"},
}

load_audio = {
    "id": 22,
    "type": "LoadAudio",
    "pos": [0, 1780],
    "size": [380, 100],
    "flags": {},
    "order": 21,
    "mode": 0,
    "inputs": [
        {"localized_name": "audio", "name": "audio", "type": "COMBO",
         "widget": {"name": "audio"}, "link": None},
        {"localized_name": "choose file to upload", "name": "upload",
         "type": "AUDIOUPLOAD", "widget": {"name": "upload"}, "link": None},
    ],
    "outputs": [
        {"localized_name": "AUDIO", "name": "AUDIO", "type": "AUDIO", "links": [26]},
    ],
    "properties": {"Node name for S&R": "LoadAudio"},
    "widgets_values": ["", "audio"],
    "widgets_values_named": {"audio": "", "upload": "audio"},
}
d["nodes"].append(load_image)
d["nodes"].append(load_audio)

# -- 8. GetVideoComponents outputs: keep as-is (images links [8], audio links [9])

# -- 9. SaveVideo prefix
save = node(19)
save["widgets_values"][0] = "lipsync-ref-video/lipsync"
save["widgets_values_named"]["filename_prefix"] = "lipsync-ref-video/lipsync"

# -- 10. MarkdownNote
note = node(20)
note["widgets_values"][0] = (
    "# Lipsync & Ref-Video Studio (H3 Take)\n\n"
    "One canvas: your character, your song, your reference video.\n\n"
    "1. **Load Image** — upload your character still. It becomes **ref_image_0**.\n"
    "2. **Load Audio** — upload your song. It becomes **source_audio**, and **audio_hold = full** generates the picture to the existing track.\n"
    "3. **Load Video** — upload your reference clip (2–15 s, 24 fps). Its frames go to **ref_video_0**, its sound to **ref_video_audio_0**.\n"
    "4. **H3 Take** — write the shot, keep checkpoint on **ref2va** (references need it), and press **Run**.\n"
    "   Defaults render at 1024×576 (~0.6 MP, ~580p) — upscale after, as you planned. 720p (1280×720) is refused by the editor's 32px grid; 1280×704 is the nearest.\n\n"
    "The model is HyperFlow H3 14B INT8 (ref2va). All three uploads are auto-attached buttons on the canvas — drop, paste, or press the button. The saved video starts with the held frames; trim them off, or place extensions on your timeline in **H3 Editor**."
)
note["widgets_values_named"]["text"] = note["widgets_values"][0]

# -- 11. globals
d["last_node_id"] = 22
d["last_link_id"] = 26

DST.parent.mkdir(parents=True, exist_ok=True)
DST.write_text(json.dumps(d, indent=2), encoding="utf-8")
print(f"wrote {DST}")

# --- validation
d2 = json.loads(DST.read_text(encoding="utf-8"))
ids = [n["id"] for n in d2["nodes"]]
assert len(ids) == len(set(ids)), "duplicate node ids"
assert d2["last_node_id"] == max(ids), "last_node_id stale"
for link in d2["links"]:
    lid, src, out, dst, inp, typ = link
    assert src in ids and dst in ids, f"link {lid} bad node refs"
    src_node = next(n for n in d2["nodes"] if n["id"] == src)
    dst_node = next(n for n in d2["nodes"] if n["id"] == dst)
    assert out < len(src_node["outputs"]), f"link {lid} bad src output {out}"
    assert inp < len(dst_node["inputs"]), f"link {lid} bad dst input {inp}"
    assert src_node["outputs"][out]["type"] == typ, f"link {lid} type mismatch"
    assert dst_node["inputs"][inp]["type"] == typ, f"link {lid} dst type mismatch"
print("validation OK:", len(d2["nodes"]), "nodes,", len(d2["links"]), "links")
