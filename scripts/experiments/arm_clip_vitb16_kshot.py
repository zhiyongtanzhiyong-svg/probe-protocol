"""
arm_clip_vitb16_kshot.py — P0.2 ViT-side contrastive arm: CLIP ViT-B/16 (laion2b_s34b_b88k).

Paired with arm_in_vitb16 (torchvision vit_b_16, IN-1k supervised) for P02 C2: same /16-patch
ViT-B architecture (removes the /14-vs-/16 patch confound of the M2 supervised arm), only the
pretraining objective differs. CLIP grid per the contrastive-arm convention.
Protocol + resume live in ft_common.py.
Run: python3 scripts/arm_clip_vitb16_kshot.py --k 5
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
import torchvision.transforms as T
import open_clip

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from ft_common import NC, DEVICE, run_arm, EPOCH_GRID_DEFAULT  # noqa: E402

PRETRAINED = "laion2b_s34b_b88k"   # LAION-2B family, same family as the existing laion2b arms
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
HEAD_LR = 1e-3
# Same CLIP grid as the other contrastive arms (P3b §5 equal-size contract).
VIS_LR_GRID = [5e-6, 2e-5, 5e-5]

TRAIN_TF = T.Compose([
    T.Resize(256), T.RandomResizedCrop(224, scale=(0.85, 1.0)), T.RandomHorizontalFlip(0.5),
    T.RandomRotation(15), T.ColorJitter(0.2, 0.2, 0.2, 0.05), T.ToTensor(),
    T.Normalize(CLIP_MEAN, CLIP_STD)])
EVAL_TF = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])


class ArmClipViTB16:
    name = "clip_vitb16_laion"
    lr_grid = VIS_LR_GRID
    epoch_grid = EPOCH_GRID_DEFAULT
    wd = 0.01
    train_transform = TRAIN_TF
    eval_transform = EVAL_TF
    meta = {"backbone": "CLIP ViT-B/16 (open_clip laion2b_s34b_b88k)", "pretrained": PRETRAINED,
            "params_M": 150, "patch": "/16",
            "purpose": "P0.2 C2 contrastive side (ViT-side pretraining objective)"}

    def describe(self):
        return f"CLIP ViT-B/16 ({PRETRAINED}) image-encoder FT + linear head {NC}"

    def build(self):
        self.model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=PRETRAINED)
        self.model = self.model.to(DEVICE)
        for p in self.model.parameters():
            p.requires_grad = False
        for p in self.model.visual.parameters():
            p.requires_grad = True
        if hasattr(self.model.visual, "set_grad_checkpointing"):
            self.model.visual.set_grad_checkpointing(True)
        self.head = nn.Linear(self.model.visual.output_dim, NC).to(DEVICE)
        self._pre = {k: v.detach().cpu().clone()
                     for k, v in self.model.visual.state_dict().items()}

    def param_groups(self, lr):
        return [{"params": [p for p in self.model.visual.parameters() if p.requires_grad], "lr": lr},
                {"params": [self.head.weight, self.head.bias], "lr": HEAD_LR, "weight_decay": 0.0}]

    def reset_scratch(self):
        nn.init.kaiming_uniform_(self.head.weight, a=5)
        nn.init.zeros_(self.head.bias)

    def restore_pretrained(self):
        self.model.visual.load_state_dict(self._pre)

    def forward(self, img):
        return self.head(self.model.visual(img))

    def trainable_params(self):
        return [p for p in self.model.visual.parameters() if p.requires_grad] + [self.head.weight, self.head.bias]

    def train_mode(self):
        self.model.train(); self.head.train()

    def eval_mode(self):
        self.model.eval(); self.head.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--canary", action="store_true", help="1 config x 1 seed smoke test")
    a = ap.parse_args()
    run_arm(ArmClipViTB16(), a.k, batch=a.batch, out=a.out, ckpt_path=a.ckpt, canary=a.canary)
