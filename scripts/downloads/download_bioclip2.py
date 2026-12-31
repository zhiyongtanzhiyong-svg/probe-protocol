"""
Download BioCLIP 2 (imageomics/bioclip-2, ViT-L/14, open_clip format).
Set HF_ENDPOINT to override the default mirror endpoint.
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
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import hf_hub_download

DEST = "checkpoints/bioclip2"
os.makedirs(DEST, exist_ok=True)

FILES = [
    "open_clip_pytorch_model.bin",
    "open_clip_config.json",
    "merges.txt",
    "vocab.json",
    "tokenizer.json",
    "tokenizer_config.json",
]

for f in FILES:
    p = hf_hub_download("imageomics/bioclip-2", f, local_dir=DEST)
    print(f"OK {p}  ({os.path.getsize(p)/1e6:.1f} MB)")
print("DONE: BioCLIP 2 downloaded to", DEST)
