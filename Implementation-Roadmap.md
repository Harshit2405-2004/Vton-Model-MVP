# Implementation Roadmap
## Open-Source VTO Model — Complete End-to-End Execution Plan

**Version:** 1.0  
**Date:** February 2026  

---

## 1. Roadmap Philosophy

This roadmap integrates every document in this project into a single, sequenced execution plan. It answers the question: "If I start from zero today, what do I do, in what order, and how do I know when I'm done?"

The roadmap is divided into **Milestones** (major capability gates) and **Sprints** (2-week work blocks). Each sprint has a primary deliverable and clear pass/fail criteria. No sprint begins until the previous one passes.

---

## 2. High-Level Timeline

```
Month 1          Month 2          Month 3          Month 4          Month 5          Month 6
│────────────────│────────────────│────────────────│────────────────│────────────────│
│  Foundation    │  Data + Arch   │  Train MVP     │  Evaluate +    │  Scale-Up      │  Release
│  & Setup       │  Validation    │  SD1.5         │  v1.1 Train    │  SDXL          │  v1.0 Public
│                │                │                │                │                │
│  M0: Env ✓     │  M1: Data ✓    │  M2: MVP ✓     │  M3: v1.1 ✓   │  M4: SDXL ✓   │  M5: Launch ✓
└────────────────┴────────────────┴────────────────┴────────────────┴────────────────┴
```

---

## 3. Milestone 0: Foundation (Weeks 1–2)

**Objective:** Working development environment. All tools confirmed functional. Zero VTO-specific code written yet.

### Sprint 0.1 — Environment Setup (Week 1)

| Task | Owner | Effort | Reference Doc |
|---|---|---|---|
| Setup conda environment with all dependencies | Dev | 0.5 days | Environment-and-DevOps.md §2.1 |
| Verify CUDA, PyTorch, xformers installation | Dev | 0.5 days | Environment-and-DevOps.md §2.1 |
| Run SD1.5 inpainting inference smoke test | Dev | 0.5 days | Development-Phase.md Phase 0 |
| Confirm Detectron2 DensePose on test image | Dev | 0.5 days | Development-Phase.md Phase 0 |
| Confirm SCHP on test image | Dev | 0.5 days | Development-Phase.md Phase 0 |
| Download all pretrained weights | Dev | 1 day | Weights-Sources.md §7 |
| Run `tests/test_environment.py` — all pass | Dev | 0.5 days | Testing.md §3 |

**Exit Criteria:** `test_environment.py` passes. SD1.5 inference produces output. DensePose and SCHP produce correct visualizations.

### Sprint 0.2 — Licensing Audit (Week 2)

| Task | Owner | Effort | Reference Doc |
|---|---|---|---|
| Document all weights licenses in `LICENSES.md` | Dev | 1 day | Weights-Sources.md §8 |
| Request VITON-HD dataset access | Dev | 0.5 days | Dataset-Sources.md §2.1 |
| Request DressCode dataset access | Dev | 0.5 days | Dataset-Sources.md §2.2 |
| Confirm RAIL-M license allows commercial distribution | Dev | 1 day | Weights-Sources.md §2.1 |
| Initialize GitHub repo with LICENSE, README skeleton | Dev | 0.5 days | Public-Release-Setup.md §4 |

**Exit Criteria:** All weights licenses documented. Dataset access requested. Repository initialized.

---

## 4. Milestone 1: Data Pipeline (Weeks 3–6)

**Objective:** Complete, validated, preprocessed VITON-HD dataset ready for training.

### Sprint 1.1 — Dataset Download & Organization (Week 3)

| Task | Reference |
|---|---|
| Download VITON-HD upon approval | Dataset-Sources.md §2.1 |
| Organize directory structure per spec | System-Design.md §3.1 |
| Run `verify_dataset.py` on raw downloads | System-Design.md §3.2 |
| Set up NVMe/SSD storage (200GB+) | Training-Requirements.md §4.2 |

**Exit Criteria:** Raw VITON-HD present, `verify_dataset.py` passes on raw files.

### Sprint 1.2 — Mask & DensePose Generation (Weeks 3–4)

| Task | Reference |
|---|---|
| Implement `generate_masks.py` with SCHP | Development-Phase.md Phase 1 |
| Implement `generate_densepose.py` with Detectron2 | Development-Phase.md Phase 1 |
| Run on full VITON-HD train set | Development-Phase.md Phase 1 |
| Visual spot-check of 50 masks and 20 DensePose maps | Testing.md §3.4 |

**Exit Criteria:** All 11,647 training pairs have valid masks and DensePose maps.

### Sprint 1.3 — Caption Generation & Dataset Class (Weeks 5–6)

| Task | Reference |
|---|---|
| Implement `generate_captions.py` with BLIP-2 | Development-Phase.md Phase 1 |
| Review 100 captions for quality | Development-Phase.md Phase 1 |
| Implement `VITONHDDataset` class | System-Design.md §3.2 |
| Implement augmentation pipeline | System-Design.md §3.3 |
| Run DataLoader validation tests | Development-Phase.md Phase 1 §1.6 |
| Pass all dataset unit tests | Testing.md §3.3 |

**Exit Criteria:** `verify_dataset.py` passes on full preprocessed training set. DataLoader unit tests all pass.

---

## 5. Milestone 2: MVP Training (Weeks 5–12)

### Sprint 2.1 — Architecture Implementation (Weeks 5–7)

| Task | Reference |
|---|---|
| Implement `expand_unet_channels()` (9→13ch) | Architecture.md §3.4 |
| Write + pass `test_unet_modification.py` | Testing.md §3.1 |
| Implement `IPAdapterImageProjection` | Architecture.md §3.3 |
| Implement `IPAdapterAttnProcessor` | MVP-TECH-Doc.md §5 |
| Write + pass `test_ip_adapter.py` | Testing.md §3.2 |
| Implement full 13-channel forward pass | MVP-TECH-Doc.md §4 |
| Implement untrained inference pipeline | System-Design.md §5.1 |
| Pass all architecture tests | Testing.md §3.1, §3.2 |

**Exit Criteria:** All architecture unit tests pass. End-to-end forward pass runs without error.

### Sprint 2.2 — Training Loop Implementation (Weeks 7–8)

| Task | Reference |
|---|---|
| Implement `compute_training_loss()` | Training-Phase.md §3 |
| Implement EMA | Training-Phase.md §3 |
| Implement `train.py` with `accelerate` | Training-Phase.md §4.1 |
| Integrate W&B logging | Environment-and-DevOps.md §5.1 |
| Configure Accelerate for available hardware | Environment-and-DevOps.md §3 |
| **Run overfit test — MUST PASS** | Training-Phase.md Phase 0 |
| **Run 5,000-step sanity run** | Training-Phase.md Phase 1 |
| Pass all training unit tests | Testing.md §5.1 |

**Exit Criteria:** Overfit test passes (loss < 0.01). 5,000-step run completes, loss decreasing.

### Sprint 2.3 — Full MVP Training Run (Weeks 8–12)

| Task | Reference |
|---|---|
| Run pre-training checklist | Training-Requirements.md §7 |
| Launch 50,000-step training on full VITON-HD | Training-Phase.md §5 |
| Monitor W&B dashboard daily | Training-Phase.md §7.1 |
| Evaluate checkpoints at 10k, 20k, 30k, 40k, 50k | Training-Phase.md §5.5 |
| Tune guidance scale and IP-Adapter scale | Training-Phase.md §6.1, §6.2 |
| **Run full evaluation — must meet all targets** | Testing.md §6.2 |
| Manual review of 200 sample outputs | Final-Product.md §3.2 |

**Exit Criteria:** SSIM ≥ 0.80, LPIPS ≤ 0.10, FID ≤ 15.0. All qualitative scores ≥ minimum.

---

## 6. Milestone 3: v1.1 — GarmentNet (Weeks 11–14)

Begins after MVP training evaluation passes. Can overlap with final MVP evaluation.

| Sprint | Task | Reference |
|---|---|---|
| 3.1 | Implement GarmentNet feature injection | Architecture.md §3.5 |
| 3.1 | Write + pass garment injection tests | Testing.md §3.1 |
| 3.2 | Run extended training (+30k steps) with GarmentNet | Extended-Training.md §3 |
| 3.2 | Evaluate: expect SSIM +0.02, LPIPS -0.02 | Testing.md §6.2 |
| 3.2 | Run regression test vs. v1.0 | Testing.md §7 |

**Exit Criteria:** SSIM ≥ 0.83, LPIPS ≤ 0.08. No regression vs. v1.0 on any metric.

---

## 7. Milestone 4: SDXL Scale-Up (Weeks 13–20)

Run after v1.1 quality targets are met.

| Sprint | Task | Reference |
|---|---|---|
| 4.1 | Port architecture to SDXL UNet | Scale-Up.md §4 |
| 4.1 | Update IP-Adapter projection for 2048-dim SDXL cross-attn | Scale-Up.md §4.3 |
| 4.1 | Implement aspect ratio bucketing | Scale-Up.md §4.6 |
| 4.1 | Run forward pass tests on SDXL | Testing.md §3.1 |
| 4.2 | Configure DeepSpeed ZeRO-2 for 8-GPU training | Environment-and-DevOps.md §3.3 |
| 4.2 | Run 80,000-step SDXL training | Scale-Up.md §4.4 |
| 4.3 | Evaluate at 768×768 resolution | Testing.md §6 |
| 4.3 | Benchmark: expect clearly superior visual quality vs. v1.1 | Final-Product.md §3.1 |

**Exit Criteria:** SDXL model visibly outperforms SD1.5 model on qualitative review. FID improvement ≥ 3.0 points.

---

## 8. Milestone 5: DressCode Expansion (Weeks 18–22)

Can run in parallel with SDXL scale-up on separate infrastructure.

| Sprint | Task | Reference |
|---|---|---|
| 5.1 | Download DressCode upon approval | Dataset-Sources.md §2.2 |
| 5.1 | Preprocess DressCode (category-specific masks) | Dataset-Sources.md §5 |
| 5.1 | Implement multi-dataset sampler | Extended-Training.md §4.1 |
| 5.2 | Run DressCode expansion training | Extended-Training.md §4.3 |
| 5.2 | Evaluate per-category (upper, lower, dress) | Extended-Training.md §7.1 |
| 5.2 | Confirm no regression on VITON-HD | Extended-Training.md §7.2 |

**Exit Criteria:** All three garment categories (upper, lower, dresses) achieve SSIM ≥ 0.79.

---

## 9. Milestone 6: Public Release (Weeks 23–26)

### Sprint 6.1 — Release Preparation (Week 23–24)

| Task | Reference |
|---|---|
| Export final model in safetensors format | Public-Release-Setup.md §2.1 |
| Run final full evaluation on release candidate | Public-Release-Setup.md §2.2 |
| Complete all documentation checklist items | Final-Product.md §5.2 |
| Write complete README.md | Final-Product.md §4 |
| Write model card | Final-Product.md §4 |
| Complete API documentation | System-Design.md §5.1 |
| Legal review: confirm all licenses in order | Weights-Sources.md §8 |

### Sprint 6.2 — Publishing (Week 25)

| Task | Reference |
|---|---|
| Upload model to Hugging Face Hub | Public-Release-Setup.md §3.2 |
| Deploy Gradio Space | Public-Release-Setup.md §3.3 |
| Push GitHub repo public | Public-Release-Setup.md §4.1 |
| Create GitHub release v1.0.0 | Public-Release-Setup.md §4.1 |
| Add to Papers With Code | Public-Release-Setup.md §5.2 |
| Complete community infrastructure (issue templates, CI/CD) | Public-Release-Setup.md §4.2–4.4 |

### Sprint 6.3 — Launch (Week 25–26)

| Task | Reference |
|---|---|
| Publish HF blog post | Public-Release-Setup.md §5.1 |
| Post to r/MachineLearning and r/StableDiffusion | Public-Release-Setup.md §5.2 |
| Announce on AI Twitter/X with visual examples | Public-Release-Setup.md §5.3 |
| Post in SD Discord and HF Discord | Public-Release-Setup.md §5.2 |
| Monitor and respond to first-week issues | Public-Release-Setup.md §6.1 |

**Exit Criteria:** Model publicly accessible on HF Hub. Demo live on HF Spaces. Repository public with complete documentation. First 10 GitHub issues acknowledged within 48 hours.

---

## 10. Full Roadmap Summary

| Milestone | Weeks | Cost Est. | Key Deliverable |
|---|---|---|---|
| M0: Foundation | 1–2 | ~$0 | Environment, licenses, tools |
| M1: Data Pipeline | 3–6 | ~$50 (cloud) | Preprocessed VITON-HD |
| M2: MVP Training | 5–12 | ~$450 | v1.0 model, SSIM ≥ 0.80 |
| M3: v1.1 GarmentNet | 11–14 | ~$250 | v1.1 model, SSIM ≥ 0.83 |
| M4: SDXL Scale-Up | 13–20 | ~$1,600 | v1.5 model, 768px quality |
| M5: DressCode | 18–22 | ~$350 | v2.0 multi-category |
| M6: Public Release | 23–26 | ~$100 | Live model, demo, community |
| **Total** | **26 weeks** | **~$2,800** | **Fully open VTO ecosystem** |

---

## 11. Risk Register & Mitigations

| Risk | Probability | Impact | Mitigation |
|---|---|---|---|
| Dataset access denied | Low | High | Start DressCode request early; use VITON-HD alone for MVP |
| Training diverges | Medium | High | Overfit test + sanity run catch this before full training |
| Quality targets not met after 50k steps | Medium | Medium | Add 20k more steps; tune IP-Adapter scale |
| Cloud GPU unavailability | Low | Medium | Have backup provider (RunPod + Vast.ai as alternates) |
| SDXL training too expensive | Medium | Low | Pause at v1.1; SDXL is stretch goal not MVP |
| License issue discovered | Low | High | Legal audit at M0 catches this before any training |
| Low community adoption at launch | Low | Medium | Strong documentation + HF Space + social outreach |
| Compute budget overrun | Medium | Medium | LoRA track as fallback if full fine-tuning too expensive |

---

## 12. Success Definition

The project is considered fully successful when:

1. ✅ v1.0 model is live on Hugging Face Hub under open license.
2. ✅ Training code is fully public and reproducible.
3. ✅ Demo is live on HF Spaces and accessible without login.
4. ✅ SSIM ≥ 0.82 on VITON-HD test set.
5. ✅ 500+ GitHub stars within 60 days.
6. ✅ 3+ independent developers successfully run the model.
7. ✅ At least 1 community contribution (PR or issue that led to improvement).

When all seven are true, version 1.0 is a success. Everything after that — SDXL, DressCode, FLUX — is building on a proven foundation.
