# Training Requirements Document
## Open-Source VTO Model — Compute, Data, and Resource Requirements

**Version:** 1.0  
**Date:** February 2026  

---

## 1. Overview

This document specifies all resources required to train the Open-Source VTO model from scratch — hardware, software, data, and estimated costs — for each training phase from MVP through SDXL scale-up.

---

## 2. Compute Requirements

### 2.1 GPU Requirements by Phase

| Phase | Model | Min GPU Config | Recommended Config | Est. Training Time |
|---|---|---|---|---|
| Overfit Test | SD1.5 | 1× RTX 3090 (24GB) | 1× A100 40GB | 10 min |
| Sanity Run | SD1.5 | 1× A100 40GB | 2× A100 40GB | 1–2 hrs |
| MVP Training | SD1.5 | 2× A100 40GB | 4× A100 80GB | 60–80 hrs |
| Extended Training | SD1.5 | 4× A100 80GB | 4× A100 80GB | 40–50 hrs |
| SDXL Scale-Up | SDXL | 4× A100 80GB | 8× A100 80GB | 120–160 hrs |

### 2.2 VRAM Consumption (SD1.5 MVP, per GPU)

| Component | VRAM |
|---|---|
| UNet weights (BF16) | ~3.2 GB |
| UNet optimizer state (8-bit Adam) | ~1.6 GB |
| UNet gradients (BF16) | ~3.2 GB |
| VAE (FP16, frozen) | ~0.2 GB |
| CLIP text encoder (frozen) | ~0.4 GB |
| CLIP vision encoder (frozen) | ~0.4 GB |
| IP-Adapter projection (trainable) | ~0.05 GB |
| Activations (gradient checkpointing ON) | ~4.0 GB |
| Batch data (4 samples, BF16 latents) | ~0.5 GB |
| CUDA overhead + buffers | ~2.0 GB |
| **Total (approx)** | **~15.5 GB** |

With gradient checkpointing enabled, fits on 24GB GPUs with some headroom. 40GB/80GB GPUs provide comfortable margin.

### 2.3 VRAM Consumption (SDXL v1.5, per GPU)

| Component | VRAM |
|---|---|
| SDXL UNet weights (BF16) | ~5.4 GB |
| SDXL UNet optimizer state | ~2.7 GB |
| SDXL UNet gradients | ~5.4 GB |
| VAE + dual text encoders | ~2.5 GB |
| Activations (gradient checkpointing) | ~8.0 GB |
| Batch + overhead | ~3.0 GB |
| **Total (approx)** | **~27 GB** |

Requires 40GB GPUs minimum. 80GB recommended for larger batch sizes.

---

## 3. Cost Estimates

### 3.1 Cloud GPU Pricing Reference (February 2026)

| Provider | GPU Config | Price/hr | Notes |
|---|---|---|---|
| Lambda Labs | 4× A100 80GB | ~$5.60/hr | Best value, reserve in advance |
| Vast.ai | 4× A100 80GB | ~$4–7/hr | Variable availability, cheapest |
| RunPod | 4× A100 80GB | ~$6.00/hr | Reliable, good support |
| CoreWeave | 4× A100 80GB | ~$7.20/hr | Enterprise SLA available |
| AWS (p4d.24xlarge) | 8× A100 40GB | ~$32/hr | Most expensive, not recommended |

### 3.2 Training Cost by Phase (4× A100 80GB)

| Phase | Duration | Cost (Lambda Labs) | Cost (Vast.ai) |
|---|---|---|---|
| Sanity Run | 2 hrs | ~$11 | ~$8–14 |
| MVP Training (50k steps) | 70 hrs | ~$392 | ~$280–490 |
| Extended Training (80k steps) | 110 hrs | ~$616 | ~$440–770 |
| SDXL Scale-Up (8× A100) | 160 hrs | ~$1,800 | ~$1,300–2,200 |

### 3.3 Recommended Budget Allocation

| Item | Cost |
|---|---|
| Development & smoke tests | ~$50 |
| Sanity run (×3 iterations) | ~$35 |
| MVP training run | ~$400 |
| Retraining iterations (×2) | ~$800 |
| Extended training | ~$400 |
| Evaluation compute | ~$50 |
| Buffer (unexpected costs) | ~$265 |
| **Total MVP Budget** | **~$2,000** |

---

## 4. Data Requirements

### 4.1 Dataset Overview

| Dataset | Pairs | Split | Size (raw) | Garment Categories | Access |
|---|---|---|---|---|---|
| VITON-HD | 13,679 | 11,647 train / 2,032 test | ~15 GB | Upper body | Academic request |
| DressCode | 53,792 | ~48k train / ~5k test | ~50 GB | Upper, lower, dresses | Academic request |
| Synthetic (augmented) | Unlimited | N/A | Varies | Any | Self-generated |

### 4.2 Preprocessed Dataset Size

| Dataset | Raw | + Masks | + DensePose | + Captions | Total |
|---|---|---|---|---|---|
| VITON-HD | ~15 GB | +3 GB | +5 GB | +0.1 GB | ~23 GB |
| DressCode | ~50 GB | +10 GB | +18 GB | +0.3 GB | ~78 GB |

**Recommended storage:** NVMe SSD with at least 200 GB free. Random access speed is critical — mechanical HDD will bottleneck DataLoader workers significantly.

### 4.3 Preprocessing Time Estimates (Single A100)

| Task | Dataset | Time | Parallelizable? |
|---|---|---|---|
| SCHP mask generation | VITON-HD | ~4 hrs | Yes (16 CPU workers) |
| DensePose generation | VITON-HD | ~3 hrs | Yes (GPU batch) |
| Caption generation (BLIP-2) | VITON-HD | ~6 hrs | Yes (GPU batch) |
| Mask generation | DressCode | ~14 hrs | Yes |
| DensePose generation | DressCode | ~10 hrs | Yes |
| Caption generation | DressCode | ~20 hrs | Yes |

Run all preprocessing before any training. Store preprocessed data on persistent cloud storage (S3/GCS) to avoid repeating this across training runs.

### 4.4 Dataset Acquisition Process

**VITON-HD:**
1. Visit the official VITON-HD GitHub repository.
2. Fill out the data request form (usually approved within 24–48 hours).
3. Download via the provided Google Drive link.
4. License: Academic/research use. Verify commercial usability before including in final release.

**DressCode:**
1. Visit the DressCode official repository.
2. Submit request form.
3. Download from the provided link.
4. License: Academic/research use. Same commercial use caution applies.

**Important:** If commercial licensing of VITON-HD or DressCode data is unclear, the model trained on this data may inherit restrictions. Investigate this before public release. If necessary, train a final release model on synthetic data only.

---

## 5. Software & Model Dependencies

### 5.1 Pre-trained Models Required

| Model | Source | Size | License | Commercial Use |
|---|---|---|---|---|
| SD1.5 Inpainting | HuggingFace Hub | ~4 GB | CreativeML Open RAIL-M | Yes (with restrictions) |
| CLIP ViT-L/14 | HuggingFace Hub | ~0.9 GB | MIT | Yes |
| BLIP-2 (captioning) | HuggingFace Hub | ~3–7 GB | BSD-3-Clause | Yes |
| DensePose R50-FPN | FAIR/Detectron2 | ~0.4 GB | Apache 2.0 | Yes |
| SCHP (ATR model) | GitHub | ~0.4 GB | Apache 2.0 | Yes |
| VAE ft-mse | HuggingFace Hub | ~0.3 GB | CreativeML Open RAIL-M | Yes |

All base model dependencies are commercially permissible under their stated licenses.

### 5.2 Disk Space Requirements (Training Node)

| Item | Size |
|---|---|
| VITON-HD preprocessed | ~23 GB |
| DressCode preprocessed (optional) | ~78 GB |
| Pre-trained model downloads | ~10 GB |
| Training checkpoints (×10 saves) | ~50 GB |
| Conda environment | ~15 GB |
| Misc / logs / evaluation outputs | ~10 GB |
| **Total recommended** | **~200 GB** |

### 5.3 Downloading All Required Models

```bash
# scripts/download_models.py
from huggingface_hub import snapshot_download

# SD1.5 Inpainting
snapshot_download("runwayml/stable-diffusion-inpainting",
                  local_dir="pretrained/sd15-inpainting")

# CLIP Vision encoder
snapshot_download("openai/clip-vit-large-patch14",
                  local_dir="pretrained/clip-vit-l14")

# BLIP-2 for captioning
snapshot_download("Salesforce/blip2-opt-2.7b",
                  local_dir="pretrained/blip2")

# DensePose weights (from Detectron2)
import urllib.request
urllib.request.urlretrieve(
    "https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl",
    "pretrained/densepose/model_final.pkl"
)

# SCHP
# Clone and download manually:
# git clone https://github.com/GoGoDuck912/Self-Correction-Human-Parsing
# Download ATR checkpoint from their Google Drive link
```

---

## 6. System Performance Benchmarks

### 6.1 Expected Training Throughput

| Config | Batch/GPU | GPUs | Eff. Batch | Steps/hr | Steps to 50k |
|---|---|---|---|---|---|
| 1× RTX 3090 | 2 | 1 | 8 (grad accum ×4) | ~180 | ~278 hrs |
| 2× A100 40GB | 4 | 2 | 32 (grad accum ×4) | ~520 | ~96 hrs |
| 4× A100 80GB | 4 | 4 | 64 (grad accum ×4) | ~900 | ~56 hrs |
| 8× A100 80GB | 4 | 8 | 128 (grad accum ×4) | ~1,600 | ~31 hrs |

### 6.2 DataLoader Performance Requirements

- Target: DataLoader must deliver batches faster than GPU can consume them.
- Recommended: 8 worker processes per GPU.
- Storage: NVMe SSD strongly preferred. HDD may bottleneck at 4+ GPUs.
- Prefetch factor: 2 (default) — increase to 4 if GPU utilization < 90%.

```python
DataLoader(
    dataset,
    batch_size=4,
    num_workers=8,       # Per GPU
    prefetch_factor=2,
    pin_memory=True,     # Faster CPU→GPU transfer
    persistent_workers=True  # Keep workers alive between epochs
)
```

---

## 7. Training Run Checklist

Before starting any training run, verify:

- [ ] All preprocessed data present and verified by `verify_dataset.py`
- [ ] All pre-trained model weights downloaded
- [ ] Accelerate config matches available hardware
- [ ] W&B (or equivalent) logging configured and authenticated
- [ ] Checkpoint output directory has sufficient disk space
- [ ] Cloud instance has persistent volume mounted (don't lose checkpoints on instance termination)
- [ ] `screen` or `tmux` session active so training survives SSH disconnect
- [ ] Overfit test passed
- [ ] Sanity run (5k steps) completed successfully
- [ ] GPU utilization confirms > 90% across all GPUs

```bash
# Run pre-training checklist script
python scripts/pretraining_checklist.py --config configs/train_sd15.yaml

# Expected output:
# ✓ Dataset: 11,647 training pairs verified
# ✓ Models: All pretrained weights present
# ✓ Accelerate: 4 GPUs configured, bf16
# ✓ W&B: Authenticated, project "open-vto"
# ✓ Checkpoints: /checkpoints/mvp_run_01 (186GB free)
# ✓ Overfit test: PASSED (loss 1.042 → 0.008)
# All checks passed. Ready to train.
```
