# Change Log — Round 5 (2026-12-04)

## Commits
- `7cdf8ed` — Text fixes (Cost Table, abstract, CV, ablation)
- `f72136f` — CLIP symmetric extended-LR experiment + paper update

## File changes

### manuscript/probe-protocol.tex
| Location | Change |
|----------|--------|
| Abstract (L37) | real-only range 7.2–9.7 → 4.3–9.7 pp; "changes ordering" → "narrows gap"; remove "operational rule"; "large-ViT in general" → "rather than CLIP-specific"; "decision-rule mismatch" → "mechanism is not identified"; add TPDD scope |
| Cost Table | Remove fabricated CLIP Probe K=5 "38.8/41.5" and K=10 "50.1/53.0"; remove LoRA K=5 75.8% / K=10 80.6% |
| Pareto Table | "Best few-shot" row: +14.7 pp → +7.8 pp (extended-LR) |
| Pareto reading | "CLIP+LoRA leads by 14.7 pp" → "fine-tuned CLIP leads by 7.8 pp" |
| CV section (L420, L425) | Remove p=0.002, p=0.12, p=0.03; add "no p-value reported" disclaimer |
| Ablation (L200) | Clarify "legacy single-config protocol, not matched 9-config" |
| Fairness control (L363) | Add CLIP symmetric verification sentence |
| Limitation 10 (L681) | Add CLIP symmetric extended-LR results (4/4 winners maintained) |

### New files
| File | Description |
|------|-------------|
| `scripts/clip_ext_lr_fast_20261204.py` | CLIP symmetric extended-LR experiment script |
| `scripts/clip_kshot_extended_lr_20261204.py` | (earlier version, superseded) |
| `data/clip_ext_lr_k5_20261204.json` | K=5 results: DFN 71.5%, LAION 73.9% (both < original 75.6%) |
| `data/clip_ext_lr_k10_20261204.json` | K=10 results: DFN 77.1%, LAION 77.8% (both < original 82.1%) |
| `manuscript/reviews/response_letter_2026-12-04_r5.md` | Round 5 Response Letter |
| `manuscript/reviews/change_log_2026-12-04_r5.md` | This file |

### Review reports saved
| File | Source |
|------|--------|
| `manuscript/reviews/review_chatglm_2026-12-04.md` | ChatGLM |
| `manuscript/reviews/review_chatgpt_2026-12-04.md` | ChatGPT |
| `manuscript/reviews/review_deepseek_2026-12-04.md` | DeepSeek |

## Verification
- Code walkthrough: 10/10 protocol aspects match original (support draw, optimizer, scheduler, grad clip, validation, preprocessing, mixed precision, batch size, NC, seed handling)
- Compilation: 34 pages, 0 warnings
- GPU: RTX 4070 Ti 12 GB, PyTorch 2.4.1+cu121, open_clip 2.32.0
