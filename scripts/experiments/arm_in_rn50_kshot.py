"""
arm_in_rn50_kshot.py — P0.2 CNN-side supervised arm: torchvision resnet50 (IN-1k), K-shot full FT.

Paired with arm_clip_rn50 (CLIP RN50, contrastive) for P02 pre-registration C1:
same ResNet-50 architecture, only the pretraining objective differs (supervised ImageNet-1k
vs contrastive). Grid follows the repo's supervised-ResNet convention (resnet50/resnet18 arms).
Protocol + resume live in ft_common.py.
Run: python3 scripts/arm_in_rn50_kshot.py --k 5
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
# Supervised-CNN grid, same convention as the resnet18/resnet50 arms.
LR_GRID = [3e-4, 1e-3, 3e-3]


class ArmInRN50:
    name = "in_rn50"
    lr_grid = LR_GRID
    epoch_grid = EPOCH_GRID_DEFAULT
    wd = 0.01
    train_transform = TRAIN_TRANSFORM
    eval_transform = EVAL_TRANSFORM
    meta = {"backbone": "torchvision resnet50 (IMAGENET1K_V1)", "params_M": 25,
            "purpose": "P02 C1 supervised side (CNN-side pretraining objective)"}

    def describe(self):
        return "torchvision resnet50 (ImageNet-1k supervised) full FT + 16-class head"

    def build(self):
        m = TVM.resnet50(weights=TVM.ResNet50_Weights.IMAGENET1K_V1).to(DEVICE)
        dim = m.fc.in_features
        m.fc = nn.Linear(dim, NC).to(DEVICE)
        self.model = m
        self._pre = {k: v.detach().cpu().clone()
                     for k, v in m.state_dict().items() if not k.startswith("fc.")}

    def param_groups(self, lr):
        body = [p for n, p in self.model.named_parameters() if not n.startswith("fc.")]
        return [{"params": body, "lr": lr},
                {"params": [self.model.fc.weight, self.model.fc.bias],
                 "lr": HEAD_LR, "weight_decay": 0.0}]

    def reset_scratch(self):
        nn.init.kaiming_uniform_(self.model.fc.weight, a=5)
        nn.init.zeros_(self.model.fc.bias)

    def restore_pretrained(self):
        # restore the body to its ImageNet init; fc is re-initialised by reset_scratch()
        self.model.load_state_dict(self._pre, strict=False)

    def forward(self, img):
        return self.model(img)

    def trainable_params(self):
        return [p for n, p in self.model.named_parameters()
                if not n.startswith("fc.")] + [self.model.fc.weight, self.model.fc.bias]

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
    run_arm(ArmInRN50(), a.k, batch=a.batch, out=a.out, ckpt_path=a.ckpt, canary=a.canary)
