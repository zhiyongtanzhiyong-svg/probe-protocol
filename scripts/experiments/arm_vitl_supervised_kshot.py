"""
arm_vitl_supervised_kshot.py — M2 PRETRAINING arm: supervised (ImageNet-1k) ViT-L/16, K-shot full FT.

Isolates PRETRAINING OBJECTIVE: a ViT-L trained with ImageNet-1k SUPERVISION (not a contrastive
image-text objective), under the same full-FT P3b protocol as the CLIP arms.

Honest caveat (recorded in meta + reported in the paper, plan §11 D2): torchvision vit_l_16 is
102M with a /16 patch, NOT the exact 304M ViT-L/14 architecture of the CLIP arm. So this arm
separates "supervised vs contrastive" while scale and patch size also differ — it is a partial,
not perfect, isolation of the pretraining factor. Reported as such (P3b §8 honesty guardrail).
Protocol + resume live in ft_common.py. Run: python3 scripts/arm_vitl_supervised_kshot.py --k 5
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

import torch
import torch.nn as nn
import torchvision.models as TVM

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from ft_common import NC, DEVICE, run_arm, EPOCH_GRID_DEFAULT  # noqa: E402
from dataset import TRAIN_TRANSFORM, EVAL_TRANSFORM            # noqa: E402  (ImageNet normalization)

HEAD_LR = 1e-3
# 3 backbone LRs (equal SIZE to the CLIP grid per P3b §5; supervised ViTs tolerate higher LR).
LR_GRID = [1e-5, 3e-5, 1e-4]


class ArmViTLSupervised:
    name = "vitl_supervised"
    lr_grid = LR_GRID
    epoch_grid = EPOCH_GRID_DEFAULT
    wd = 0.01
    train_transform = TRAIN_TRANSFORM
    eval_transform = EVAL_TRANSFORM
    meta = {"backbone": "torchvision vit_l_16 (ImageNet-1k supervised)", "params_M": 102,
            "patch": "/16", "purpose": "M2 pretraining arm (supervised vs contrastive)",
            "caveat": "ViT-L/16 102M, not the 304M ViT-L/14 CLIP arch; scale/patch also differ"}

    def describe(self):
        return "torchvision vit_l_16 (ImageNet-1k supervised) full FT + 16-class head"

    def build(self):
        m = TVM.vit_l_16(weights=TVM.ViT_L_16_Weights.IMAGENET1K_V1).to(DEVICE)
        # torchvision ViT classifier head is nn.Sequential(Dropout, Linear); grab the final Linear
        last = m.heads[-1] if isinstance(m.heads, nn.Sequential) else m.heads
        dim = last.in_features
        m.heads = nn.Linear(dim, NC).to(DEVICE)
        self.model = m
        # pretrained snapshot of the BODY only (heads are scratch), for the independent-seed guard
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
        # restore the body to its ImageNet init; heads are re-initialised by reset_scratch()
        self.model.load_state_dict(self._pre, strict=False)

    def forward(self, img):
        return self.model(img)

    def trainable_params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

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
    run_arm(ArmViTLSupervised(), a.k, batch=a.batch, out=a.out, ckpt_path=a.ckpt, canary=a.canary)
