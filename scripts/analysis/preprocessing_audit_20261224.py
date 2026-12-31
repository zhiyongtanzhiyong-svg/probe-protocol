"""Preprocessing component audit:
"the two preprocessing variants on p6 have mean feature cosine 0.90 and a 2.2 pp
accuracy gap; check crop, interpolation, normalization, and cache version step by step".

The canonical store path is a three-stage chain:
  PIL --EVAL_TRANSFORM(square Resize(256,256) bilinear -> CenterCrop(224) -> ToTensor
       -> ImageNet norm)--> tensor_to_pil (inverse ImageNet norm, clip, uint8)
       --> open_clip preprocess (aspect-preserving Resize(224) bicubic -> CenterCrop(224)
       -> [0,1] -> CLIP norm) --> encoder.
The "direct OpenCLIP" comparison path is PIL --open_clip preprocess--> encoder.

This script decomposes the difference into named components on the 138 test images:
  G1 crop/geometry FOV: square-resize+crop (distorts aspect, keeps whole image) vs
     aspect-preserving resize+crop (keeps full short side, cuts the long side).
  G2 interpolation: bilinear vs bicubic in the square-resize step.
  N  normalization: inverse-ImageNet + uint8 quantization round-trip error.
  V  cache version: fresh canonical recomputation vs the archived feature store.
Encoder-level mean cosines on the test split attribute the observed 0.90; a
mismatched-fit probe (fit on cached canonical TRAIN features, evaluated on each
variant's TEST features) bounds the accuracy impact and is labelled indicative.
CPU-only; ~4 encoder variants x 138 images.
Writes results/preprocessing_audit_20261224.json.
"""
import os, sys, json
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "common"))
from dataset import TPDDDataset, EVAL_TRANSFORM  # noqa: E402
import open_clip  # noqa: E402

torch.set_num_threads(6)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

ds = TPDDDataset(split="test", transform=EVAL_TRANSFORM)
files = [ds.images[i].name for i in range(len(ds))]
pils = [Image.open(ds.images[i]).convert("RGB") for i in range(len(ds))]
print(f"test images: {len(pils)}", flush=True)

m, _, pp = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained=os.path.join(ROOT, "checkpoints/dfn_clip_vitl14/open_clip_pytorch_model.bin"))
m.eval()

def tensor_to_pil(t):
    a = t.permute(1, 2, 0).numpy() * IMAGENET_STD.view(3).numpy() + IMAGENET_MEAN.view(3).numpy()
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))

def clip_norm(t):  # t in [0,1] -> CLIP-normalized
    return (t - torch.tensor(CLIP_MEAN).view(3, 1, 1)) / torch.tensor(CLIP_STD).view(3, 1, 1)

def unimagenet(t):  # ImageNet-normalized -> [0,1]
    return t * IMAGENET_STD + IMAGENET_MEAN

SQ_BICUB = transforms.Compose([transforms.Resize((256, 256), transforms.InterpolationMode.BICUBIC),
                               transforms.CenterCrop(224), transforms.ToTensor()])

TCACHE = "/tmp/verify_cache/preproc_tensors.npz"
tensors = {"X0_direct_pp": [], "X1_canon_roundtrip": [], "X2_canon_no_roundtrip": [],
           "X3_square_bicubic": []}
fov_keep_direct, fov_keep_canon = [], []
for pil in pils:
    w, h = pil.size
    # G1: crop FOV retention of each geometry chain
    # canonical: square resize keeps the WHOLE image (distorted), crop takes central 224/256 of it
    fov_keep_canon.append(1.0)
    # direct: aspect-preserving resize (short side -> 224), center crop 224 on the long side;
    # retained fraction of the original long side = 224 / (long_side * 224 / short_side) = short/long
    short, long_ = min(w, h), max(w, h)
    fov_keep_direct.append(short / long_ if long_ > short else 1.0)

    t_eval = EVAL_TRANSFORM(pil)                      # ImageNet-normalized 224x224
    p1 = tensor_to_pil(t_eval)
    tensors["X1_canon_roundtrip"].append(pp(p1))
    tensors["X2_canon_no_roundtrip"].append(clip_norm(unimagenet(t_eval)))
    tensors["X0_direct_pp"].append(pp(pil))
    t_bic = SQ_BICUB(pil)  # already [0,1] after ToTensor
    tensors["X3_square_bicubic"].append(clip_norm(t_bic))

def stack(d):
    return torch.stack([t if t.dim() == 3 else t for t in d])

if os.path.exists(TCACHE):
    z = np.load(TCACHE)
    T = {k: torch.tensor(z[k]) for k in ("X0_direct_pp", "X1_canon_roundtrip",
                                         "X2_canon_no_roundtrip", "X3_square_bicubic")}
    print("tensors from cache", flush=True)
else:
    T = {k: stack(v) for k, v in tensors.items()}
    np.savez_compressed(TCACHE, **{k: v.numpy() for k, v in T.items()})
    print("tensors cached", flush=True)

def cos_rows(a, b):
    a = a.flatten(1); b = b.flatten(1)
    return ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))).numpy()

comp = {}
for (ka, kb), name in [(("X1_canon_roundtrip", "X2_canon_no_roundtrip"), "N_roundtrip_uint8"),
                       (("X2_canon_no_roundtrip", "X3_square_bicubic"), "G2_interp_bilin_vs_bicubic"),
                       (("X2_canon_no_roundtrip", "X0_direct_pp"), "G1_geometry_square_vs_aspect"),
                       (("X3_square_bicubic", "X0_direct_pp"), "G12_combined_square_bicubic_vs_direct")]:
    c = cos_rows(T[ka], T[kb])
    comp[name] = {"mean_cos": round(float(c.mean()), 4), "min_cos": round(float(c.min()), 4)}
    print(name, comp[name], flush=True)
comp["G1_crop_FOV_retention"] = {"mean_direct": round(float(np.mean(fov_keep_direct)), 4),
                                 "mean_canonical_square": 1.0,
                                 "note": "canonical square-resize keeps the whole (aspect-distorted) image; "
                                         "direct aspect-preserving chain keeps full short side and cuts the long side"}

@torch.no_grad()
def feats(ts):
    outs = []
    for i in range(0, len(ts), 16):
        f = m.encode_image(ts[i:i + 16]); f = f / f.norm(dim=-1, keepdim=True)
        outs.append(f)
    return torch.cat(outs).numpy()

F = {k: feats(v) for k, v in T.items()}
z = np.load(os.path.join(ROOT, "data", "canonical_clip_features_dfn.npz"))
cache = z["test"]
enc = {}
c = cos_rows(torch.tensor(F["X1_canon_roundtrip"]), torch.tensor(cache))
enc["cache_version_fresh_vs_archived"] = round(float(c.mean()), 4)
print("cache_version_fresh_vs_archived", enc["cache_version_fresh_vs_archived"], flush=True)
allv = list(F.keys())
enc["pairwise_mean_cos"] = {}
for i in range(len(allv)):
    for j in range(i + 1, len(allv)):
        c = cos_rows(torch.tensor(F[allv[i]]), torch.tensor(F[allv[j]]))
        enc["pairwise_mean_cos"][f"{allv[i]}_vs_{allv[j]}"] = round(float(c.mean()), 4)

# indicative probe: fit on cached canonical train, evaluate on each variant's test features
from sklearn.linear_model import LogisticRegression
tr = z["train"]; ytr = z["train_y"]; yte = z["test_y"]
probe = {}
for k in F:
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(tr, ytr)
    probe[k] = round(float((lr.predict(F[k]) == yte).mean()) * 100, 2)
probe["cached_store"] = round(float((LogisticRegression(C=1.0, max_iter=2000).fit(tr, ytr)
                                      .predict(cache) == yte).mean()) * 100, 2)
out = {"components_tensor_level": comp, "encoder_level": enc,
       "indicative_probe_test_acc_pct_mismatched_fit": probe,
       "note": "probe fit on cached canonical TRAIN features, evaluated per variant on TEST "
               "features (mismatched fit; indicative bound only). Paired original numbers "
               "(76.8 vs 74.6) remain in the manuscript."}
json.dump(out, open(os.path.join(ROOT, "results", "preprocessing_audit_20261224.json"), "w"), indent=1)
print(json.dumps(out, indent=1))