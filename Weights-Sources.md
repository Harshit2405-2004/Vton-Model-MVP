# Weights Sources Document
## Open-Source VTO Model — Pre-trained Weights, Licenses & Compliance

**Version:** 1.0  
**Date:** February 2026  

---

## 1. Overview

The VTO model is built by fine-tuning on top of several pre-trained model weights. Each weight source carries its own license that governs how those weights — and derivative models trained from them — may be used and distributed. This document catalogs every pre-trained weight used in the project, its license, its commercial use status, and the compliance action required.

**This document is a legal compliance record, not just a technical reference.** Every weight listed here must be reviewed before the final model is released publicly.

---

## 2. Core Base Model Weights

### 2.1 Stable Diffusion 1.5 Inpainting

| Field | Detail |
|---|---|
| Model ID | `runwayml/stable-diffusion-inpainting` |
| Provider | RunwayML (originally) / now Stability AI managed |
| HuggingFace Hub | https://huggingface.co/runwayml/stable-diffusion-inpainting |
| Architecture | UNet2DConditionModel, VAE, CLIP Text Encoder |
| Params | ~860M (UNet) + ~84M (VAE) + ~123M (CLIP) |
| Download Size | ~4.2 GB |
| License | **CreativeML Open RAIL-M** |

**License Summary — CreativeML Open RAIL-M:**
- ✅ Commercial use: **Permitted**
- ✅ Fine-tuning: **Permitted**
- ✅ Distribution of fine-tuned weights: **Permitted**
- ✅ Research use: **Permitted**
- ⚠️ Restrictions: Cannot use to generate CSAM, cannot use to defame real people, cannot use for targeted harm. Must include the RAIL-M use restrictions in any redistribution.
- ✅ **Conclusion: Safe to use as base for commercially distributed model. Must carry RAIL-M restrictions forward.**

**Download Command:**
```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="runwayml/stable-diffusion-inpainting",
    local_dir="pretrained/sd15-inpainting",
    ignore_patterns=["*.msgpack", "*.h5"],  # Skip non-PyTorch formats
)
```

---

### 2.2 Stable Diffusion XL Inpainting (v1.5 Scale-Up)

| Field | Detail |
|---|---|
| Model ID | `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` |
| Provider | Stability AI / diffusers team |
| HuggingFace Hub | https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1 |
| Architecture | SDXL UNet (2.6B params), dual text encoders, improved VAE |
| Download Size | ~14 GB |
| License | **CreativeML Open RAIL++-M** |

**License Summary — CreativeML Open RAIL++-M:**
- ✅ Commercial use: **Permitted**
- ✅ Fine-tuning and distribution: **Permitted**
- ⚠️ Same use restrictions as RAIL-M (no harmful content generation).
- ✅ **Conclusion: Safe to use as SDXL base. Carry RAIL++ restrictions forward.**

---

### 2.3 SD VAE Fine-Tuned (MSE)

| Field | Detail |
|---|---|
| Model ID | `stabilityai/sd-vae-ft-mse` |
| Purpose | Higher-quality VAE alternative to SD1.5 built-in VAE |
| License | **CreativeML Open RAIL-M** |
| Download Size | ~335 MB |

**Use Case:** Optionally replace the SD1.5 inpainting model's VAE with this fine-tuned version for improved image reconstruction fidelity, particularly for faces and sharp edges.

---

## 3. Vision and Language Encoder Weights

### 3.1 CLIP ViT-L/14

| Field | Detail |
|---|---|
| Model ID | `openai/clip-vit-large-patch14` |
| Provider | OpenAI |
| Purpose | CLIP vision encoder for IP-Adapter; CLIP text encoder for SD1.5 |
| Params | ~307M |
| Download Size | ~890 MB |
| License | **MIT License** |

**License Summary — MIT:**
- ✅ Commercial use: **Permitted (unrestricted)**
- ✅ Distribution: **Permitted**
- ✅ Modification: **Permitted**
- ✅ **Conclusion: Fully permissive. No restrictions.**

---

### 3.2 OpenCLIP ViT-bigG (SDXL only)

| Field | Detail |
|---|---|
| Model ID | `laion/CLIP-ViT-bigG-14-laion2B-39B-b160k` |
| Provider | LAION / Open CLIP |
| Purpose | Second text encoder for SDXL (1280-dim embeddings) |
| License | **MIT License** |

- ✅ **Conclusion: Fully permissive.**

---

### 3.3 BLIP-2 (Caption Generation)

| Field | Detail |
|---|---|
| Model ID | `Salesforce/blip2-opt-2.7b` |
| Provider | Salesforce Research |
| Purpose | Automatic caption generation for person and garment images during preprocessing |
| License | **BSD-3-Clause** |

**License Summary — BSD-3-Clause:**
- ✅ Commercial use: **Permitted**
- ✅ Distribution: **Permitted**
- ✅ **Conclusion: Fully permissive. Used only during preprocessing; not included in released model.**

**Alternative: LLaVA-1.5**
| Model ID | `llava-hf/llava-1.5-7b-hf` |
| License | Apache 2.0 | ✅ Fully permissive |

---

## 4. Preprocessing Tool Weights

### 4.1 DensePose R50-FPN-s1x

| Field | Detail |
|---|---|
| File | `model_final_162be9.pkl` |
| Provider | Facebook AI Research (FAIR) |
| Purpose | DensePose body surface estimation — preprocessing only |
| License | **Apache 2.0** |
| Download | https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl |

- ✅ **Conclusion: Fully permissive. Used only during preprocessing; not in released model.**

**Alternative (Higher Quality):**
| Model | DensePose R101-FPN-s1x | More accurate, slower |
| License | Apache 2.0 | ✅ |

```bash
# Download DensePose weights
wget -P pretrained/densepose/ \
  https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl
```

### 4.2 SCHP — Self-Correction Human Parsing

| Field | Detail |
|---|---|
| Repository | `GoGoDuck912/Self-Correction-Human-Parsing` |
| Checkpoint | `exp-schp-201908301523-atr.pth` |
| Provider | SenseTime Research |
| Purpose | Human body part segmentation for agnostic mask generation |
| License | **Apache 2.0** |

- ✅ **Conclusion: Fully permissive. Used only during preprocessing; not in released model.**

**Download:**
```bash
# SCHP checkpoint available from their Google Drive:
# https://drive.google.com/file/d/1ruJg4lqR_jgQPj-9K0AL-NAbbey2P-uDm/view
# Save to: pretrained/schp/exp-schp-201908301523-atr.pth
```

---

## 5. IP-Adapter Weights

### 5.1 IP-Adapter SD1.5 (for reference / initialization)

| Field | Detail |
|---|---|
| Model ID | `h94/IP-Adapter` |
| Provider | Tencent AI Lab |
| Relevant File | `ip-adapter_sd15.bin` or `ip-adapter_sd15.safetensors` |
| License | **Apache 2.0** |

**Important note:** While the IP-Adapter code and pre-trained weights are Apache 2.0, the VTO project trains its **own IP-Adapter projection weights from scratch**. We do not initialize from the existing IP-Adapter weights — we only use the IP-Adapter architectural pattern as described in the paper.

- ✅ The architectural concept (IP-Adapter cross-attention injection) is described in a public paper and is implementable independently.
- ✅ **Conclusion: No IP-Adapter weight copying needed. Architecture re-implemented from paper.**

---

## 6. Weights NOT Used (License-Restricted)

The following weights were evaluated but excluded due to non-commercial licensing:

| Model | License | Reason Excluded |
|---|---|---|
| IDM-VTON weights | CC BY-NC-SA 4.0 | Non-commercial only |
| CatVTON weights | CC BY-NC-SA 4.0 | Non-commercial only (verify current) |
| OmniTry weights | Unknown / TBD | License not yet confirmed |
| LaDI-VTON | CC BY-NC-SA 4.0 | Non-commercial only |
| HR-VITON | CC BY-NC-SA 4.0 | Non-commercial only |

**Our approach:** All of the above models published research papers with detailed methodology. The architecture is re-implemented independently from those papers. No weight files are copied, loaded, or initialized from NC-licensed sources.

---

## 7. Complete Weights Download Script

```python
# scripts/download_all_weights.py
"""
Downloads all pre-trained weights required for the Open-VTO project.
Run once before any preprocessing or training.
"""

import os
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download
import urllib.request

WEIGHTS_DIR = Path("pretrained")

def download_all():
    
    # 1. SD1.5 Inpainting (base model)
    print("Downloading SD1.5 Inpainting...")
    snapshot_download(
        "runwayml/stable-diffusion-inpainting",
        local_dir=WEIGHTS_DIR / "sd15-inpainting",
        ignore_patterns=["*.msgpack", "*.h5", "flax_model*"],
    )
    
    # 2. CLIP ViT-L/14
    print("Downloading CLIP ViT-L/14...")
    snapshot_download(
        "openai/clip-vit-large-patch14",
        local_dir=WEIGHTS_DIR / "clip-vit-l14",
    )
    
    # 3. BLIP-2 for captioning
    print("Downloading BLIP-2...")
    snapshot_download(
        "Salesforce/blip2-opt-2.7b",
        local_dir=WEIGHTS_DIR / "blip2",
    )
    
    # 4. DensePose
    print("Downloading DensePose...")
    os.makedirs(WEIGHTS_DIR / "densepose", exist_ok=True)
    urllib.request.urlretrieve(
        "https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/"
        "165712039/model_final_162be9.pkl",
        WEIGHTS_DIR / "densepose" / "model_final.pkl"
    )
    
    # 5. SCHP (manual download required)
    print("\n⚠️  SCHP checkpoint requires manual download:")
    print("   1. Visit: https://drive.google.com/file/d/1ruJg4lqR_jgQPj-9K0AL-NAbbey2P-uDm")
    print("   2. Save to: pretrained/schp/exp-schp-201908301523-atr.pth")
    
    print("\nAll weights downloaded (except SCHP — see above).")
    _verify_downloads()

def _verify_downloads():
    required = [
        WEIGHTS_DIR / "sd15-inpainting" / "unet" / "config.json",
        WEIGHTS_DIR / "clip-vit-l14" / "config.json",
        WEIGHTS_DIR / "blip2" / "config.json",
        WEIGHTS_DIR / "densepose" / "model_final.pkl",
    ]
    for path in required:
        status = "✓" if path.exists() else "✗ MISSING"
        print(f"  {status} {path}")

if __name__ == "__main__":
    download_all()
```

---

## 8. License Compliance Summary

| Component | Weight Source | License | Commercial OK | In Released Model |
|---|---|---|---|---|
| TryonNet (UNet) | SD1.5 Inpainting (fine-tuned) | RAIL-M | ✅ (with restrictions) | ✅ Yes |
| VAE | SD1.5 Inpainting | RAIL-M | ✅ | ✅ Yes |
| Text Encoder | CLIP ViT-L/14 | MIT | ✅ | ✅ Yes |
| Vision Encoder | CLIP ViT-L/14 | MIT | ✅ | ✅ Yes |
| IP-Adapter Projection | Trained from scratch | Apache 2.0 (our code) | ✅ | ✅ Yes |
| GarmentNet | SD1.5 Inpainting (fine-tuned) | RAIL-M | ✅ | ✅ Yes (v1.1+) |
| BLIP-2 | Salesforce/blip2 | BSD-3 | ✅ | ❌ Preprocessing only |
| DensePose | FAIR | Apache 2.0 | ✅ | ❌ Preprocessing only |
| SCHP | SenseTime | Apache 2.0 | ✅ | ❌ Preprocessing only |

**Final Conclusion:** The released model weights are derived entirely from RAIL-M licensed bases (SD1.5) and MIT licensed encoders (CLIP). The released model must include the CreativeML Open RAIL-M use restrictions. All other licenses are either more permissive or apply to preprocessing-only tools not included in the released model.
