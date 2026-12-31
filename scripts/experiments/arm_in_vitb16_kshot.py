"""
arm_in_vitb16_kshot.py — P0.2 ViT-side supervised arm: torchvision vit_b_16 (IN-1k), K-shot full FT.

Paired with arm_clip_vitb16 (CLIP ViT-B/16, contrastive) for P02 C2: same /16-patch ViT-B
architecture, only the pretraining objective differs. P02 D1 deviation (IN-1k, not IN-21k)
keeps the identical stack as the repo's existing supervised arm (torchvision vit_l_16 IN-1k)
and ResNet arms (IN-1k); recorded in plans/protocols/P02_SAMEARCH_PREREGISTRATION.md.
Protocol + resume live in ft_common.py.
Run: python3 scripts/arm_in_vitb16_kshot.py --k 5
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
import sys
import argparse

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch
import torch.nn as nn
import torchvision.models as TVM

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from ft_common import NC, DEVICE, run_arm, EPOCH_GRID_DEFAULT  # noqa: E402
from dataset import TRAIN_TRANSFORM, EVAL_TRANSFORM            # noqa: E402  (ImageNet normalization)

HEAD_LR = 1e-3
# Supervised-ViT grid, same convention as the existing vit_l_16 supervised arm.
LR_GRID = [1e-5, 3e-5, 1e-4]


class ArmInViTB16:
    name = "in_vitb16"
    lr_grid = LR_GRID
    epoch_grid = EPOCH_GRID_DEFAULT
    wd = 0.01
    train_transform = TRAIN_TRANSFORM
    eval_transform = EVAL_TRANSFORM
    meta = {"backbone": "torchvision vit_b_16 (IMAGENET1K_V1)", "params_M": 86, "patch": "/16",
            "purpose": "P02 C2 supervised side (ViT-side pretraining objective)",
            "caveat": "IN-1k (P02 D1), not IN-21k; patch size matches the CLIP ViT-B/16 arm"}

    def describe(self):
        return "torchvision vit_b_16 (ImageNet-1k supervised) full FT + 16-class head"

    def build(self):
        m = TVM.vit_b_16(weights=TVM.ViT_B_16_Weights.IMAGENET1K_V1).to(DEVICE)
        last = m.heads[-1] if isinstance(m.heads, nn.Sequential) else m.heads
        dim = last.in_features
        m.heads = nn.Linear(dim, NC).to(DEVICE)
        self.model = m
        self._pre = {k: v.detach().cpu().clone()
                     for k, v in m.state_dict().items() if not k.startswith("heads.")}

    def param_groups(self, lr):
        body = [p for n, p in self.model.named_parameters() if not n.startswith("heads.")]
        return [{"params": body, "lr": lr},
                {"params": [self.model.heads.weight, self.model.heads.bias],
                 "lr": HEAD_LR, "weight_decay": 0.0}]

    def reset_scratch(self):
        nn.init.kaiming_uniform_(self.model.heads.weight, a=5)
        nn.init.zeros_(self.model.heads.bias)

    def restore_pretrained(self):
        self.model.load_state_dict(self._pre, strict=False)

    def forward(self, img):
        return self.model(img)

    def trainable_params(self):
        return [p for n, p in self.model.named_parameters()
                if not n.startswith("heads.")] + [self.model.heads.weight, self.model.heads.bias]

    def train_mode(self):
        self.model.train()

    def eval_mode(self):
        self.model.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--canary", action="store_true", help="1 config x 1 seed smoke test")
    a = ap.parse_args()
    run_arm(ArmInViTB16(), a.k, batch=a.batch, out=a.out, ckpt_path=a.ckpt, canary=a.canary)
