"""LP++ re-run with the CORRECTED 11-template prompt set (the archived LP++ used the superseded 14-template text branch,
so the fine-tuning-vs-LP++ margin conflated encoder adaptation with prompt protocol).

Faithful reuse: imports lp_plus_plus and monkey-patches only (a) the text-side
embedding builder (corrected 11 templates, same per-class-mean convention, no
renormalization) and (b) the output path. All training/protocol code is the
original module, so the comparison old-vs-new is paired.
Writes results/lp_plus_plus_fixed_20261224.json.
"""
import os, sys, json
_PP_HERE = os.path.abspath(os.path.dirname(__file__))
_PP_SCRIPTS = os.path.abspath(os.path.join(_PP_HERE, ".."))
for _pp_d in (_PP_SCRIPTS, _PP_HERE, os.path.join(_PP_SCRIPTS, "common")):
    if _pp_d not in sys.path:
        sys.path.insert(0, _pp_d)
import numpy as np
import torch
import open_clip
import lp_plus_plus as lpp
import zero_shot_fixed_20261204 as zsf

def text_embeddings_corrected(model, tok, class_names):
    """Per-class mean of the 11 corrected normalized template embeddings
    (NOT renormalized) - same convention as the original, corrected prompt set."""
    E = []
    for name in class_names:
        vecs = []
        for t in zsf.TEMPLATES:
            p = zsf.make_prompt(t, name)
            with torch.no_grad():
                e = model.encode_text(tok([p]))
                e = e / e.norm(dim=-1, keepdim=True)
            vecs.append(e[0].cpu().numpy())
        E.append(np.mean(vecs, axis=0))
    return np.stack(E)

lpp.text_embeddings = text_embeddings_corrected
OUT = os.path.join(_PP_SCRIPTS, "..", "results", "lp_plus_plus_fixed_20261224.json")
lpp.OUT = os.path.abspath(OUT)
lpp.main()
# post-fix the protocol description (original module text says 14-template)
d = json.load(open(lpp.OUT))
d["protocol"] = ("LP++ official-code port, text side = CORRECTED 11-template set "
                 "(EN/CN natural-language class names; per-class mean of normalized "
                 "template embeddings, not renormalized). All training/protocol code "
                 "identical to lp_plus_plus.py (paired comparison).")
json.dump(d, open(lpp.OUT, "w"), indent=1)
print("saved", lpp.OUT)