"""
E4: Download a second, generic CLIP ViT-L/14 (LAION-2B, standard CLIP training)
via the hf-mirror endpoint. Same architecture & zero-shot protocol as DFN-CLIP,
but different training -> isolates whether the CLIP-vs-ResNet gap is a
paradigm/systematic effect rather than DFN-specific.

Saves the .bin (+ config) into a self-contained local dir so it can be loaded
with open_clip(..., pretrained=<local .bin>), mirroring the DFN-CLIP setup.
"""

# === probe-protocol standard path header (layout v2; see scripts/README.md) ===
# Standardised so every entry point resolves flat cross-script imports
# (dataset, model_zoo, coop_experiment, arm_* modules, ...) and repo-root
# paths from any scripts/<category>/ directory, regardless of CWD.
import os as _pp_os, sys as _pp_sys
_PP_HERE = _pp_os.path.abspath(_pp_os.path.dirname(_pp_os.path.abspath(__file__)))
_PP_SCRIPTS = _pp_os.path.abspath(_pp_os.path.join(_PP_HERE, ".."))
for _pp_d in (_PP_SCRIPTS, _PP_HERE) + tuple(
        _pp_os.path.join(_PP_SCRIPTS, _pp_c) for _pp_c in
        ("common", "experiments", "analysis", "figures", "verify", "downloads")):
    if _pp_d not in _pp_sys.path:
        _pp_sys.path.insert(0, _pp_d)
# === end standard path header ===
import os
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
import shutil
from huggingface_hub import hf_hub_download

CKPT_DIR = 'checkpoints/clip_vitl14_laion2b'
REPO = 'laion/CLIP-ViT-L-14-laion2B-s32B-b82K'
BIN_LOCAL = os.path.join(CKPT_DIR, 'open_clip_pytorch_model.bin')
CFG_LOCAL = os.path.join(CKPT_DIR, 'open_clip_config.json')
os.makedirs(CKPT_DIR, exist_ok=True)

if not (os.path.exists(BIN_LOCAL) and os.path.getsize(BIN_LOCAL) > 100_000_000):
    print('downloading open_clip_pytorch_model.bin ...')
    src = hf_hub_download(repo_id=REPO, filename='open_clip_pytorch_model.bin')
    shutil.copyfile(src, BIN_LOCAL)
else:
    print('bin already present')
src = hf_hub_download(repo_id=REPO, filename='open_clip_config.json')
shutil.copyfile(src, CFG_LOCAL)
print('DONE ->', BIN_LOCAL, os.path.getsize(BIN_LOCAL)//1e6, 'MB')
