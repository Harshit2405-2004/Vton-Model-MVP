# Environment & DevOps Document
## Open-Source VTO Model — Infrastructure, Environment, and Operations

**Version:** 1.0  
**Date:** February 2026  

---

## 1. Development Environment

### 1.1 Hardware Requirements

| Environment | Minimum | Recommended |
|---|---|---|
| Local development | RTX 3090 (24GB) | RTX 4090 (24GB) |
| MVP training | 2× A100 40GB | 4× A100 80GB |
| SDXL training (v1.5) | 4× A100 80GB | 8× A100 80GB |
| Inference | RTX 3060 (12GB) | A10G (24GB) |

### 1.2 Software Stack

| Component | Version | Notes |
|---|---|---|
| Python | 3.10.x | 3.11 also compatible |
| CUDA | 12.1 | 11.8 minimum |
| cuDNN | 8.9.x | Bundled with CUDA 12.1 |
| PyTorch | 2.1.0 | 2.0+ required for torch.compile |
| diffusers | 0.25.0 | Pin this — API changes between versions |
| transformers | 4.36.0 | Pin this |
| accelerate | 0.26.0 | For distributed training |
| xformers | 0.0.23 | Memory-efficient attention |
| bitsandbytes | 0.41.0 | 8-bit Adam optimizer |
| detectron2 | 0.6 | DensePose preprocessing |
| SCHP | Latest from GitHub | Human parsing |

---

## 2. Environment Setup

### 2.1 Conda Environment

```yaml
# environment.yml
name: open-vto
channels:
  - pytorch
  - nvidia
  - conda-forge
  - defaults

dependencies:
  - python=3.10.12
  - cuda-toolkit=12.1.0
  - cudnn=8.9.7.29
  - pip

  - pip:
    - torch==2.1.0+cu121
    - torchvision==0.16.0+cu121
    - diffusers==0.25.0
    - transformers==4.36.0
    - accelerate==0.26.0
    - peft==0.7.0
    - xformers==0.0.23.post1
    - bitsandbytes==0.41.3
    - einops==0.7.0
    - gradio==4.12.0
    - Pillow==10.1.0
    - numpy==1.24.4
    - scipy==1.11.4
    - scikit-image==0.22.0
    - lpips==0.1.4
    - pytorch-fid==0.3.0
    - wandb==0.16.1
    - omegaconf==2.3.0
    - tqdm==4.66.1
    - huggingface-hub==0.20.1
    - safetensors==0.4.1
    - opencv-python==4.8.1.78
```

```bash
# Setup script
conda env create -f environment.yml
conda activate open-vto

# Install Detectron2 separately (CUDA-specific build)
pip install detectron2 \
  --extra-index-url https://dl.fbaipublicfiles.com/detectron2/wheels/cu121/torch2.1/index.html

# Download SCHP
git clone https://github.com/GoGoDuck912/Self-Correction-Human-Parsing.git
cd Self-Correction-Human-Parsing && pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import diffusers; print(f'diffusers: {diffusers.__version__}')"
```

### 2.2 Docker Container (for Training)

```dockerfile
# Dockerfile
FROM nvcr.io/nvidia/pytorch:23.12-py3

WORKDIR /workspace

# System dependencies
RUN apt-get update && apt-get install -y \
    git curl wget libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install Detectron2
RUN pip install detectron2 \
    --extra-index-url https://dl.fbaipublicfiles.com/detectron2/wheels/cu121/torch2.1/index.html

# Copy project
COPY . .

# Default command
CMD ["accelerate", "launch", "training/train.py", "--config", "configs/train_sd15.yaml"]
```

```bash
# Build and run training container
docker build -t open-vto:latest .

docker run --gpus all \
  -v /path/to/data:/workspace/data \
  -v /path/to/checkpoints:/workspace/checkpoints \
  open-vto:latest
```

---

## 3. Accelerate Configuration

### 3.1 Single GPU (Development)
```yaml
# configs/accelerate/single_gpu.yaml
compute_environment: LOCAL_MACHINE
distributed_type: NO
mixed_precision: bf16
num_processes: 1
```

### 3.2 Multi-GPU (MVP Training — 4× A100)
```yaml
# configs/accelerate/multi_gpu_4x.yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
num_processes: 4
num_machines: 1
mixed_precision: bf16
gradient_accumulation_steps: 4
dynamo_backend: 'NO'
main_training_function: main
```

### 3.3 DeepSpeed (Large Scale — SDXL v1.5)
```yaml
# configs/accelerate/deepspeed_zero2.yaml
compute_environment: LOCAL_MACHINE
distributed_type: DEEPSPEED
deepspeed_config:
  zero_optimization:
    stage: 2
    allgather_partitions: true
    reduce_scatter: true
    overlap_comm: true
  bf16:
    enabled: true
  train_micro_batch_size_per_gpu: 2
  gradient_accumulation_steps: 8
mixed_precision: bf16
num_processes: 8
```

---

## 4. Cloud Infrastructure

### 4.1 Recommended Cloud Providers

| Provider | Instance | VRAM | Cost/hr | Notes |
|---|---|---|---|---|
| Lambda Labs | 4× A100 80GB | 320GB | ~$5.60 | Best value, consistent availability |
| Vast.ai | 4× A100 80GB | 320GB | ~$4-7 | Cheapest, variable availability |
| RunPod | 4× A100 80GB | 320GB | ~$6.00 | Good reliability, easy setup |
| AWS | p4d.24xlarge | 320GB | ~$32 | Enterprise-grade, very expensive |
| GCP | a2-megagpu-16g | 640GB | ~$22 | Good for large-scale |

**Recommendation for MVP:** Lambda Labs 4× A100 80GB at ~$5.60/hr. Estimated training time: 60–80 hours. **Total cost: ~$350–$450.**

### 4.2 Cloud Setup Script

```bash
#!/bin/bash
# scripts/cloud_setup.sh — run on fresh cloud instance

# Update system
apt-get update -y

# Clone repository
git clone https://github.com/your-org/open-vto.git
cd open-vto

# Setup environment
conda env create -f environment.yml
conda activate open-vto

# Install additional tools
pip install detectron2 --extra-index-url ...

# Download base model
python scripts/download_models.py --model sd15-inpainting

# Mount dataset (assumes already uploaded to cloud storage)
# Or download directly
# python scripts/download_vitonhd.sh

# Verify setup
python tests/test_environment.py

echo "Setup complete. Ready to train."
```

### 4.3 Dataset Transfer

For efficient dataset transfer to cloud instances:

```bash
# Upload preprocessed dataset to S3/GCS once, reuse across runs
aws s3 sync data/vitonhd s3://your-bucket/vitonhd/ --storage-class STANDARD_IA

# Download on cloud instance
aws s3 sync s3://your-bucket/vitonhd/ data/vitonhd/ --no-progress
```

---

## 5. Experiment Tracking

### 5.1 Weights & Biases Integration

```python
import wandb

# Initialize at start of training
wandb.init(
    project="open-vto",
    name=f"sd15-vitonhd-{datetime.now().strftime('%Y%m%d-%H%M')}",
    config={
        "base_model": "sd15-inpainting",
        "dataset": "vitonhd",
        "batch_size": 16,
        "lr": 1e-5,
        "steps": 50000,
        "resolution": 512,
    }
)

# Log during training
wandb.log({
    "train/loss": loss.item(),
    "train/lr": lr_scheduler.get_last_lr()[0],
    "train/step": global_step,
})

# Log sample images every 1000 steps
if global_step % 1000 == 0:
    sample_images = run_validation_inference(val_batch)
    wandb.log({"samples": [wandb.Image(img) for img in sample_images]})
```

---

## 6. CI/CD Pipeline

### 6.1 GitHub Actions — Code Quality

```yaml
# .github/workflows/ci.yml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.10'
    
    - name: Install dependencies (CPU only for CI)
      run: |
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
        pip install diffusers transformers accelerate peft
        pip install pytest black isort flake8
    
    - name: Lint
      run: |
        black --check .
        isort --check .
        flake8 . --max-line-length 120
    
    - name: Run unit tests (CPU)
      run: pytest tests/ -v --ignore=tests/test_training.py
```

### 6.2 Model Release Workflow

```yaml
# .github/workflows/release.yml
name: Release Model

on:
  push:
    tags:
      - 'v*'

jobs:
  publish-to-hub:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    
    - name: Upload to Hugging Face Hub
      env:
        HF_TOKEN: ${{ secrets.HF_TOKEN }}
      run: |
        python scripts/upload_to_hub.py \
          --checkpoint checkpoints/final \
          --repo your-org/open-vto \
          --token $HF_TOKEN
```

---

## 7. Code Quality Standards

### 7.1 Formatting

```bash
# Black for formatting
black . --line-length 120

# isort for import sorting
isort . --profile black

# flake8 for linting
flake8 . --max-line-length 120 --ignore E203,W503
```

### 7.2 Type Hints

All public functions must have type hints:

```python
from typing import Optional, Tuple
import torch
from PIL import Image

def preprocess_person_image(
    image: Image.Image,
    target_size: Tuple[int, int] = (512, 512),
    normalize: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Preprocess a person image for VTO inference.
    
    Returns:
        person_tensor: Normalized person image tensor (C, H, W)
        mask_tensor: Binary mask tensor (1, H, W)
        densepose_tensor: DensePose IUV tensor (3, H, W)
    """
    ...
```

---

## 8. Monitoring & Alerting

### 8.1 Training Health Checks

The training script automatically monitors and alerts on:

- **Loss divergence**: If loss > 2× running average, log warning and save checkpoint.
- **NaN detection**: If loss is NaN, stop training immediately and save state.
- **GPU utilization**: Log if GPU utilization drops below 80% (indicates data loading bottleneck).
- **Memory**: Log peak VRAM usage per step.

```python
# In training loop
if torch.isnan(loss):
    logger.error("NaN loss detected at step {step}. Saving checkpoint and stopping.")
    save_checkpoint(unet, step, suffix="nan_emergency")
    raise RuntimeError("NaN loss")

if loss.item() > running_loss_avg * 2:
    logger.warning(f"Loss spike at step {step}: {loss.item():.4f} vs avg {running_loss_avg:.4f}")
```
