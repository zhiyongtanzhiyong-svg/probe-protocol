"""
arm_convnext_base_kshot.py — P0.2 breadth arm: torchvision convnext_base (IN-1k), K-shot full FT.

Family breadth (P02 D4 / A2): how fine-tuned CLIP compares against a strong modern CNN
(ConvNeXt-B, 89M) under the identical P3b matched-budget protocol. Not load-bearing for
C1/C2; context for the "baseline-dependent" grouped finding (ConvNeXt-tiny tie, 2026-12-11).
Grid: repo CNN convention [3e-4, 1e-3, 3e-3] (same as in_rn50 / ResNet arms).
Protocol + resume live in ft_common.py.
Run: python3 scripts/arm_convnext_base_kshot.py --k 5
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
LR_GRID = [3e-4, 1e-3, 3e-3]   # repo CNN convention (in_rn50 / ResNet arms)


class ArmConvNeXtBase:
    name = "convnext_base_in"
    lr_grid = LR_GRID
    epoch_grid = EPOCH_GRID_DEFAULT
    wd = 0.01
    train_transform = TRAIN_TRANSFORM
    eval_transform = EVAL_TRANSFORM
    meta = {"backbone": "torchvision convnext_base (IMAGENET1K_V1)", "params_M": 89,
            "purpose": "P0.2 breadth: strong modern CNN baseline (P02 D4/A2)"}

    def describe(self):
        return "torchvision convnext_base (ImageNet-1k supervised) full FT + 16-class head"

    def build(self):
        m = TVM.convnext_base(weights=TVM.ConvNeXt_Base_Weights.IMAGENET1K_V1).to(DEVICE)
        # WALKTHROUGH FIX: in torchvision 0.15.2 the classifier is
        # Sequential(LayerNorm2d, Flatten, Linear) and receives 4-D (N,C,1,1) input —
        # replacing it with a bare Linear breaks the forward (F.linear on 4-D).
        # Keep the non-Linear modules, replace ONLY the final Linear; head keys are
        # tracked by exact name (not prefix) so the LayerNorm2d params stay in the body.
        dim = m.classifier[-1].in_features
        m.classifier = nn.Sequential(*[mod for mod in m.classifier if not isinstance(mod, nn.Linear)],
                                     nn.Linear(dim, NC).to(DEVICE))
        head = m.classifier[-1]
        # WALKTHROUGH FIX #2: submodule.named_parameters() yields LOCAL names ("weight"/"bias"),
        # which never match state_dict keys — the partition filter was a no-op and the head
        # would land in BOTH param groups (double-optimized). Match by tensor identity.
        self.head_keys = {n for n, p in m.named_parameters() if p is head.weight or p is head.bias}
        assert len(self.head_keys) == 2, self.head_keys
        self.model = m
        self._pre = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()
                     if k not in self.head_keys}

    def param_groups(self, lr):
        body = [p for n, p in self.model.named_parameters() if n not in self.head_keys]
        head = self.model.classifier[-1]
        assert all(p is not head.weight and p is not head.bias for p in body), "head leaked into body group"
        return [{"params": body, "lr": lr},
                {"params": [head.weight, head.bias], "lr": HEAD_LR, "weight_decay": 0.0}]

    def reset_scratch(self):
        head = self.model.classifier[-1]
        nn.init.kaiming_uniform_(head.weight, a=5)
        nn.init.zeros_(head.bias)

    def restore_pretrained(self):
        self.model.load_state_dict(self._pre, strict=False)

    def forward(self, img):
        return self.model(img)

    def trainable_params(self):
        head = self.model.classifier[-1]
        return [p for n, p in self.model.named_parameters() if n not in self.head_keys] + [head.weight, head.bias]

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
    run_arm(ArmConvNeXtBase(), a.k, batch=a.batch, out=a.out, ckpt_path=a.ckpt, canary=a.canary)
