"""
arm_swin_b_kshot.py — P0.2 breadth arm: torchvision swin_b (IN-1k), K-shot full FT.

Family breadth (P02 D4 / A2): hierarchical ViT (Swin-B, 88M) — the strong ViT-family
baseline under the identical P3b matched-budget protocol. NOTE: in torchvision 0.15.2 the
classification head is `model.head` (nn.Linear), NOT `model.heads` as in the ViT-B/16 arm.
Grid: repo supervised-ViT convention [1e-5, 3e-5, 1e-4] (same as the vit_l_16 supervised arm).
Protocol + resume live in ft_common.py.
Run: python3 scripts/arm_swin_b_kshot.py --k 5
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
LR_GRID = [1e-5, 3e-5, 1e-4]   # repo supervised-ViT convention (vit_l_16 supervised arm)


class ArmSwinB:
    name = "swin_b_in"
    lr_grid = LR_GRID
    epoch_grid = EPOCH_GRID_DEFAULT
    wd = 0.01
    train_transform = TRAIN_TRANSFORM
    eval_transform = EVAL_TRANSFORM
    meta = {"backbone": "torchvision swin_b (IMAGENET1K_V1)", "params_M": 88,
            "purpose": "P0.2 breadth: hierarchical ViT baseline (P02 D4/A2)",
            "note": "head attr is `head` (Linear) in torchvision 0.15.2"}

    def describe(self):
        return "torchvision swin_b (ImageNet-1k supervised) full FT + 16-class head"

    def build(self):
        m = TVM.swin_b(weights=TVM.Swin_B_Weights.IMAGENET1K_V1).to(DEVICE)
        dim = m.head.in_features
        m.head = nn.Linear(dim, NC).to(DEVICE)
        self.model = m
        self._pre = {k: v.detach().cpu().clone()
                     for k, v in m.state_dict().items() if not k.startswith("head.")}

    def param_groups(self, lr):
        body = [p for n, p in self.model.named_parameters() if not n.startswith("head.")]
        return [{"params": body, "lr": lr},
                {"params": [self.model.head.weight, self.model.head.bias],
                 "lr": HEAD_LR, "weight_decay": 0.0}]

    def reset_scratch(self):
        nn.init.kaiming_uniform_(self.model.head.weight, a=5)
        nn.init.zeros_(self.model.head.bias)

    def restore_pretrained(self):
        self.model.load_state_dict(self._pre, strict=False)

    def forward(self, img):
        return self.model(img)

    def trainable_params(self):
        return [p for n, p in self.model.named_parameters()
                if not n.startswith("head.")] + [self.model.head.weight, self.model.head.bias]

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
    run_arm(ArmSwinB(), a.k, batch=a.batch, out=a.out, ckpt_path=a.ckpt, canary=a.canary)
