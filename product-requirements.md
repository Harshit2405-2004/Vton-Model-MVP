# Product Requirements Document (PRD)
## Open-Source Virtual Try-On (VTO) Model

**Version:** 1.0  
**Date:** February 2026  
**Status:** Draft  

---

## 1. Executive Summary

This document defines the product requirements for an open-source, commercially unrestricted Virtual Try-On (VTO) deep learning model. The goal is to train and release a production-quality VTO model under a fully permissive open-source license, making it freely usable by individuals, researchers, and commercial entities alike — something currently unavailable in the public domain.

---

## 2. Problem Statement

The VTO space is currently fragmented and restrictive:

- **IDM-VTON**, the current state of the art, is licensed under CC BY-NC-SA 4.0 — prohibiting commercial use entirely.
- **CatVTON** and similar models carry derivative licensing restrictions.
- Commercially licensed VTO APIs are expensive, opaque, and lock users into proprietary ecosystems.
- No high-quality, fully open VTO model exists that developers can freely integrate into commercial products.

There is a clear and unmet demand for a model that is both technically competitive and legally unencumbered.

---

## 3. Product Vision

Train a Virtual Try-On diffusion model — architecturally inspired by IDM-VTON's published methodology — initialized from openly licensed base weights, trained on openly licensed datasets, and released under **Apache 2.0** or equivalent license. The model must be capable of generating photorealistic garment try-on results for upper-body garments as a minimum viable scope.

---

## 4. Goals and Non-Goals

### Goals
- Achieve SSIM > 0.80 and LPIPS < 0.10 on the VITON-HD benchmark.
- Support upper-body garment try-on as MVP scope.
- Release all training code, model weights, preprocessing scripts, and inference pipelines publicly.
- Ensure the entire dependency chain (base model, datasets, tools) is commercially permissible.
- Provide a simple Gradio or Streamlit inference demo.
- Publish model to Hugging Face Hub under an open license.

### Non-Goals (for MVP)
- Full-body or lower-body try-on (deferred to v2).
- Real-time inference optimization (deferred to v2).
- Mobile deployment (deferred to v3).
- 3D garment simulation.
- Multi-person try-on.

---

## 5. Target Users

| User Group | Use Case |
|---|---|
| Independent Developers | Integrate VTO into e-commerce apps without API costs |
| Fashion Startups | Build try-on features without restrictive licensing |
| Researchers | Build and publish on top of an open baseline |
| E-commerce Platforms | Reduce return rates via virtual fitting rooms |
| Open-Source Community | Study, improve, and extend the model freely |

---

## 6. Functional Requirements

### 6.1 Core Model Capability
- Accept a person image (full body or upper body, 512×512 or 768×768 minimum resolution) and a flat-lay garment image as inputs.
- Generate a photorealistic output image of the person wearing the garment.
- Preserve the person's face, body shape, skin tone, background, and non-garment clothing (e.g., pants, shoes).
- Handle a variety of poses — frontal, slight side angles, seated — within MVP scope.
- Handle common upper-body garment categories: t-shirts, shirts, blouses, hoodies, jackets.

### 6.2 Input Requirements
- Person image: RGB, minimum 512×512, clear full or upper-body visibility.
- Garment image: RGB flat-lay or on-mannequin, white/neutral background preferred.
- Optional: Text prompt describing the garment for improved conditioning.

### 6.3 Output Requirements
- Output image matching input person image dimensions.
- Photorealistic garment rendering with texture, fold, and shadow preservation.
- Inference time: under 30 seconds on a single A100 GPU (MVP target).

### 6.4 Preprocessing Pipeline
- Automatic agnostic mask generation (removing original clothing region).
- DensePose map generation for pose conditioning.
- Caption generation for both person and garment images.
- All preprocessing must run without manual intervention given a paired dataset.

### 6.5 Inference Interface
- Python API callable via `pipeline(person_image, garment_image)`.
- Gradio web demo for non-technical users.
- Hugging Face `diffusers`-compatible pipeline class.

---

## 7. Non-Functional Requirements

| Requirement | Target |
|---|---|
| License | Apache 2.0 (all code and weights) |
| Base model dependency | SD1.5 Inpainting or SDXL (permissive license) |
| Inference VRAM | ≤ 16GB for SD1.5-based model |
| Training reproducibility | Full training config published, seed-deterministic |
| Documentation | README, model card, training guide, inference guide |
| Community support | GitHub Issues enabled, contribution guide provided |

---

## 8. Success Metrics

| Metric | MVP Target | Stretch Goal |
|---|---|---|
| SSIM on VITON-HD test set | > 0.80 | > 0.85 |
| LPIPS on VITON-HD test set | < 0.10 | < 0.07 |
| FID on VITON-HD test set | < 15.0 | < 10.0 |
| GitHub stars at 3 months | 500+ | 2,000+ |
| Hugging Face downloads at 3 months | 1,000+ | 5,000+ |
| Community contributions | 5+ | 20+ |

---

## 9. Constraints

- **Licensing**: Every component of the pipeline — base model, datasets, tools, dependencies — must be verified as commercially permissive before inclusion.
- **Compute budget**: Training must be achievable on ≤ 4× A100 80GB GPUs (approx. $500–$1,500 total cloud cost for MVP).
- **No IDM-VTON weights**: Architecture is re-implemented from the published paper. No weight copying or code copying from NC-licensed repositories.
- **Dataset access**: VITON-HD and DressCode require academic registration. Usage must comply with their respective terms.

---

## 10. Release Plan

| Phase | Deliverable | Timeline |
|---|---|---|
| Alpha | SD1.5-based model, VITON-HD upper-body only | Month 3 |
| Beta | SDXL-based model, DressCode multi-category | Month 5 |
| v1.0 | Fully documented, benchmarked, community-ready release | Month 6 |

---

## 11. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Insufficient training compute | Medium | Start with SD1.5 + LoRA to reduce cost |
| Dataset access denied | Low | Use synthetic augmentation as fallback |
| Quality below benchmark targets | Medium | Iterative architecture improvements, longer training |
| License compliance issue discovered | Low | Thorough legal review of all dependencies pre-training |
| Community adoption low | Low | Strong documentation, Hugging Face demo, social outreach |
