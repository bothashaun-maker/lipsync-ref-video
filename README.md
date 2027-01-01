<img src="assets/icon.svg" width="64" height="64" alt="">

# Lipsync & Ref-Video Studio

A Colab notebook that takes a character image/still and a song and produces a
lipsynced video, with ref-video motion transfer as an optional path. Built on
the H3 Editor pack (igorls/comfyui-h3-editor) running in ComfyUI.

Two surfaces, same workflow:

- `workflows/Lipsync_Ref_Video_Studio.json` — the ComfyUI canvas workflow (character, song and ref-video upload buttons on the canvas). See `workflows/README.md`.
- `colab/Lipsync_Ref_Video_Studio.ipynb` — the same job scripted as a Colab launcher. See its notes.

Render size: 1024×576 (~0.6 MP, ~580p) by default, sampled — upscale after. The
editor's 32px grid refuses literal 720p; the nearest is 1280×704 (~720p).

Neither surface has been executed yet — both need a GPU runtime and ~38 GB of model downloads.

Runtime: T4 by pin, the same as the two reference notebooks this is built on
(drafts are the T4 path; full-size finals need about 40 GB of GPU memory, so a
larger card such as A100/L4 renders faster and leaves room). The pin is set
in the notebook metadata (`metadata.colab.gpuType`).
It is a launcher: ComfyUI + the H3 Editor pack do the work, the notebook does
setup, the browser does the talking.
