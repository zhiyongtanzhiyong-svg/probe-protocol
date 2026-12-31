"""Batch=1 single-image inference latency (R1-4), measured on the available
Tesla T4 (16 GB) -- NOT the RTX 4070 Ti used for the batch-138 Table tab:cost
figures and NOT edge hardware. FP32, no_grad/inference_mode, CUDA events per
image, 10 warmup + 100 timed single images (real TPDD test images, each
model's own preprocessing), plus a batch-138 throughput cross-check.

Models: ResNet-18, ConvNeXt-tiny (torchvision IMAGENET1K_V1, cached weights),
CLIP ViT-L/14 (DFN checkpoint, local file). LoRA adds <3% adapter overhead
(archived cost_bench_20261202.json) and is reported as the CLIP value, not re-run.
"""
import os, sys, json, time
import numpy as np
import torch
from PIL import Image

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for d in (os.path.join(REPO, "scripts"), HERE,
          os.path.join(REPO, "scripts", "common"),
          os.path.join(REPO, "scripts", "experiments")):
    if d not in sys.path:
        sys.path.insert(0, d)

import open_clip
from torchvision import models
from torchvision.models import ResNet18_Weights, ConvNeXt_Tiny_Weights
from dataset import TPDDDataset, EVAL_TRANSFORM

OUT = os.environ.get("BATCH1_OUT", os.path.join(REPO, "results", "batch1_latency_20261225.json"))
DEVICE = torch.device("cuda")
WARMUP, REPS = 10, 100

test_ds = TPDDDataset(split="test", transform=EVAL_TRANSFORM)  # 138 test images
paths = [str(p) for p in test_ds.images]
print(f"test images: {len(paths)} | device: {torch.cuda.get_device_name(0)}", flush=True)


def timed_batch1(model, make_input, label):
    """make_input(i) -> tensor on device. Returns per-image CUDA-event ms list."""
    with torch.inference_mode():
        for i in range(WARMUP):
            _ = model(make_input(i % len(paths)))
        torch.cuda.synchronize()
        lat = []
        for i in range(REPS):
            x = make_input(i % len(paths))
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); _ = model(x); e.record(); e.synchronize()
            lat.append(s.elapsed_time(e))
    lat = np.array(lat)
    return {"n": REPS, "warmup": WARMUP, "median_ms": round(float(np.median(lat)), 2),
            "mean_ms": round(float(lat.mean()), 2), "p90_ms": round(float(np.percentile(lat, 90)), 2),
            "min_ms": round(float(lat.min()), 2), "max_ms": round(float(lat.max()), 2),
            "label": label}


def batch138(model, make_input, label):
    with torch.inference_mode():
        for _ in range(2):
            _ = model(make_input(0))
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            _ = model(make_input(0))
        torch.cuda.synchronize()
        return {"label": label, "reps": 5, "imgs_per_s": round(len(paths) / ((time.time() - t0) / 5), 1)}


results = {}
# ResNet-18 / ConvNeXt-tiny: ImageNet-style preprocessing via EVAL_TRANSFORM (224px)
tv = models.get_model("resnet18", weights=ResNet18_Weights.IMAGENET1K_V1).to(DEVICE).eval()
results["resnet18"] = timed_batch1(tv, lambda i: EVAL_TRANSFORM(Image.open(paths[i])).unsqueeze(0).to(DEVICE), "batch=1, 224px EVAL_TRANSFORM")
results["resnet18"]["batch138"] = batch138(tv, lambda i: torch.stack([EVAL_TRANSFORM(Image.open(p)) for p in paths]).to(DEVICE), "batch=138")
del tv; torch.cuda.empty_cache()

cn = models.get_model("convnext_tiny", weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1).to(DEVICE).eval()
results["convnext_tiny"] = timed_batch1(cn, lambda i: EVAL_TRANSFORM(Image.open(paths[i])).unsqueeze(0).to(DEVICE), "batch=1, 224px EVAL_TRANSFORM")
results["convnext_tiny"]["batch138"] = batch138(cn, lambda i: torch.stack([EVAL_TRANSFORM(Image.open(p)) for p in paths]).to(DEVICE), "batch=138")
del cn; torch.cuda.empty_cache()

clip, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained=os.path.join(REPO, "checkpoints", "dfn_clip_vitl14", "open_clip_pytorch_model.bin"))
clip = clip.to(DEVICE).eval()
results["clip_vitl14_dfn"] = timed_batch1(clip, lambda i: preprocess(Image.open(paths[i])).unsqueeze(0).to(DEVICE), "batch=1, open_clip preprocess (224px)")
results["clip_vitl14_dfn"]["batch138"] = batch138(clip, lambda i: torch.stack([preprocess(Image.open(p)) for p in paths]).to(DEVICE), "batch=138")
del clip; torch.cuda.empty_cache()

out = {
    "date": "2026-12-25",
    "purpose": "Batch=1 single-image latency to close R1-4 (Table tab:cost note: 'edge throughput not measured'). Measured on the available GPU; this is a desktop/server accelerator, not edge hardware.",
    "gpu": torch.cuda.get_device_name(0), "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
    "torch": torch.__version__, "fp32_no_grad": True, "timing": "CUDA events per image, 10 warmup, 100 timed, real TPDD test images",
    "weights": {"resnet18": "torchvision ResNet18_Weights.IMAGENET1K_V1", "convnext_tiny": "torchvision ConvNeXt_Tiny_Weights.IMAGENET1K_V1", "clip_vitl14_dfn": "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin"},
    "script": "scripts/experiments/batch1_latency_20261225.py",
    "results": results,
}
json.dump(out, open(OUT, "w"), indent=2)
for k, v in results.items():
    print(f"{k}: batch=1 median {v['median_ms']} ms (p90 {v['p90_ms']}) | batch138 {v['batch138']['imgs_per_s']} img/s", flush=True)
print(f"-> {OUT}", flush=True)
