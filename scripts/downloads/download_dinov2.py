"""Download base DINOv2 ViT-L/14 (native .pth) via HF mirror (facebook/ is not proxied)."""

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
import os, urllib.request

DEST = "checkpoints/dinov2"
os.makedirs(DEST, exist_ok=True)
SRC = "https://hf-mirror.com/hdtech/dinov2_vitl14_pretrain/resolve/main/dinov2_vitl14_pretrain.pth"
DEST_P = os.path.join(DEST, "dinov2_vitl14_pretrain.pth")

_last = [0]
def hook(a, b, t):
    cur = a * b
    if cur - _last[0] > 50_000_000 or (t > 0 and cur >= t):
        _last[0] = cur
        print("\r%.0f/%.0f MB" % (cur / 1e6, max(t, 1) / 1e6), end="", flush=True)

print("downloading", SRC, flush=True)
urllib.request.urlretrieve(SRC, DEST_P, reporthook=hook)
print("\nDONE", DEST_P, round(os.path.getsize(DEST_P) / 1e6, 1), "MB", flush=True)
