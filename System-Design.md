# System Design Document
## Open-Source VTO Model — End-to-End System Design

**Version:** 1.0  
**Date:** February 2026  

---

## 1. System Overview

This document covers the full system design — from raw dataset storage through preprocessing, training infrastructure, model serving, and community distribution. The system is designed to be reproducible, modular, and runnable on both cloud GPU instances and local workstations.

---

## 2. Repository Structure

```
open-vto/
├── configs/
│   ├── train_sd15.yaml          # SD1.5 training config
│   ├── train_sdxl.yaml          # SDXL training config
│   └── inference_default.yaml   # Inference defaults
│
├── data/
│   ├── preprocessing/
│   │   ├── generate_masks.py     # SCHP agnostic mask generation
│   │   ├── generate_densepose.py # Detectron2 DensePose generation
│   │   ├── generate_captions.py  # BLIP/CogVLM caption generation
│   │   └── verify_dataset.py     # Dataset integrity checker
│   └── datasets/
│       ├── vitonhd.py            # VITON-HD PyTorch Dataset class
│       └── dresscode.py          # DressCode PyTorch Dataset class
│
├── models/
│   ├── unet_modification.py      # 13-channel UNet expansion
│   ├── ip_adapter.py             # IP-Adapter attention processors
│   ├── garment_net.py            # Parallel GarmentNet (v1.1+)
│   └── pipeline.py               # Full VTO inference pipeline class
│
├── training/
│   ├── train.py                  # Main training entry point
│   ├── trainer.py                # Training loop logic
│   ├── loss.py                   # Loss functions
│   └── ema.py                    # Exponential moving average
│
├── evaluation/
│   ├── evaluate.py               # SSIM, LPIPS, FID computation
│   └── visualize.py              # Side-by-side comparison grids
│
├── inference/
│   ├── run_inference.py          # CLI inference script
│   └── gradio_demo.py            # Gradio web demo
│
├── scripts/
│   ├── download_vitonhd.sh       # Dataset download helper
│   └── setup_environment.sh      # Environment setup script
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_model_forward.py
│   └── test_inference.py
│
├── requirements.txt
├── environment.yml               # Conda environment
├── README.md
└── model_card.md
```

---

## 3. Data System Design

### 3.1 Dataset Storage Structure

```
data/
└── vitonhd/
    ├── train/
    │   ├── image/           # Person images (256×192 original, upscaled to 512×384)
    │   ├── cloth/           # Garment flat-lay images
    │   ├── image-parse-v3/  # SCHP parsing output (raw labels)
    │   ├── agnostic-v3.2/   # Pre-generated agnostic person images
    │   ├── agnostic-mask/   # Binary masks (0/255 PNG)
    │   ├── densepose/       # DensePose IUV maps (3-channel PNG)
    │   └── captions/        # JSON files: {image_id: {person: "...", garment: "..."}}
    │
    └── test/
        └── [same structure]

data/
└── dresscode/
    ├── upper_body/
    │   └── [same structure]
    ├── lower_body/
    │   └── [same structure]
    └── dresses/
        └── [same structure]
```

### 3.2 Dataset Class Design

```python
class VITONHDDataset(torch.utils.data.Dataset):
    """
    Unified dataset class for VITON-HD.
    Returns all modalities needed for VTO training in a single dict.
    """
    
    def __init__(self, root: str, split: str = "train", 
                 image_size: int = 512, augment: bool = True):
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.augment = augment
        
        # Load paired image lists
        with open(self.root / f"{split}_pairs.txt") as f:
            self.pairs = [line.strip().split() for line in f]
        
        # Load captions
        with open(self.root / split / "captions" / "all.json") as f:
            self.captions = json.load(f)
    
    def __getitem__(self, idx) -> dict:
        person_id, garment_id = self.pairs[idx]
        return {
            "person": self._load_image(f"image/{person_id}"),
            "garment": self._load_image(f"cloth/{garment_id}"),
            "masked_person": self._load_image(f"agnostic-v3.2/{person_id}"),
            "mask": self._load_mask(f"agnostic-mask/{person_id}"),
            "densepose": self._load_image(f"densepose/{person_id}"),
            "person_caption": self.captions[person_id]["person"],
            "garment_caption": self.captions[garment_id]["garment"],
        }
```

### 3.3 Data Augmentation

Applied during training to reduce overfitting:

| Augmentation | Probability | Note |
|---|---|---|
| Horizontal flip | 0.5 | Applied consistently to ALL modalities |
| Color jitter on garment | 0.3 | Slight brightness/contrast variation |
| Random crop + resize | 0.2 | Stay within ±10% of target size |
| Gaussian blur on garment | 0.1 | Encourages robustness to image quality |

**Critical:** All augmentations must be applied identically to person, masked_person, mask, and densepose to maintain geometric consistency.

---

## 4. Training System Design

### 4.1 Training Infrastructure

```
┌─────────────────────────────────────────────────────────┐
│                   Training Node                          │
├─────────────────────────────────────────────────────────┤
│  GPU 0 (A100 80GB)  │  GPU 1 (A100 80GB)               │
│  ┌───────────────┐  │  ┌───────────────┐               │
│  │ TryonNet      │  │  │ TryonNet      │               │
│  │ Shard 0       │  │  │ Shard 1       │               │
│  └───────────────┘  │  └───────────────┘               │
│                     │                                   │
│  DDP: AllReduce gradients across GPUs                    │
├─────────────────────────────────────────────────────────┤
│  CPU RAM: DataLoader workers (8 per GPU)                 │
│  NVMe SSD: Dataset storage (fast random access)          │
└─────────────────────────────────────────────────────────┘
```

### 4.2 Distributed Training Setup

Using HuggingFace `accelerate` for transparent DDP:

```yaml
# accelerate_config.yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
num_processes: 4
mixed_precision: bf16
gradient_accumulation_steps: 4
dynamo_backend: 'NO'
```

```bash
accelerate launch --config_file accelerate_config.yaml training/train.py \
  --config configs/train_sd15.yaml
```

### 4.3 Memory Management Strategy

| Technique | Memory Saving | Impact on Speed |
|---|---|---|
| Gradient checkpointing (UNet) | ~40% VRAM | ~20% slower |
| 8-bit Adam optimizer | ~50% optimizer state | Negligible |
| BF16 mixed precision | ~50% model weights | Faster on A100 |
| VAE in FP16 | Minor | None |
| xFormers attention | ~30% attention VRAM | Slightly faster |
| Frozen encoders (no grad) | Significant | Faster |

### 4.4 Checkpoint Strategy

```python
# Save checkpoint every N steps
checkpoint = {
    "step": global_step,
    "unet_state_dict": accelerator.unwrap_model(unet).state_dict(),
    "garment_net_state_dict": ...,  # v1.1+
    "ip_adapter_state_dict": ip_projection.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": lr_scheduler.state_dict(),
    "ema_state_dict": ema.state_dict(),
    "config": training_config,
}
# Also save EMA weights separately for inference
ema_checkpoint = {"ema_unet": ema.averaged_model.state_dict()}
```

---

## 5. Inference System Design

### 5.1 Pipeline Class

```python
from diffusers import DiffusionPipeline

class OpenVTOPipeline(DiffusionPipeline):
    """
    Hugging Face-compatible VTO inference pipeline.
    Usage:
        pipe = OpenVTOPipeline.from_pretrained("your-org/open-vto")
        result = pipe(person_image=img1, garment_image=img2)
    """
    
    def __call__(
        self,
        person_image: PIL.Image,
        garment_image: PIL.Image,
        person_prompt: str = "",
        garment_prompt: str = "",
        num_inference_steps: int = 50,
        guidance_scale: float = 2.5,
        ip_adapter_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> PIL.Image:
        # 1. Auto-preprocess (SCHP + DensePose)
        mask, masked_person, densepose = self.preprocess(person_image)
        
        # 2. Auto-generate captions if not provided
        if not garment_prompt:
            garment_prompt = self.caption_generator(garment_image)
        
        # 3. Run denoising loop
        # 4. Decode and return
```

### 5.2 Gradio Demo Design

```
┌──────────────────────────────────────────────────────────┐
│                   Open VTO Demo                          │
├─────────────────────┬────────────────────────────────────┤
│  Upload Person      │  Upload Garment                    │
│  [Image Drop Zone]  │  [Image Drop Zone]                 │
├─────────────────────┴────────────────────────────────────┤
│  Garment Description (optional, auto-filled if blank):   │
│  [Text Input]                                            │
├──────────────────────────────────────────────────────────┤
│  Inference Steps: [Slider 20-50]  Guidance: [Slider 1-5] │
├──────────────────────────────────────────────────────────┤
│  [Generate Try-On]                                       │
├──────────────────────────────────────────────────────────┤
│  Result:                                                 │
│  [Output Image]           [Download]                     │
└──────────────────────────────────────────────────────────┘
```

---

## 6. Model Distribution System

### 6.1 Hugging Face Hub Structure

```
your-org/open-vto/
├── README.md (model card)
├── config.json
├── model_index.json
├── unet/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
├── vae/  (linked, not stored — uses SD1.5 VAE)
├── text_encoder/  (linked)
├── tokenizer/  (linked)
├── ip_adapter/
│   └── ip_adapter_weights.safetensors
└── feature_extractor/
```

### 6.2 Versioning Strategy

| Tag | Description |
|---|---|
| `v1.0-vitonhd` | SD1.5, VITON-HD trained, upper-body |
| `v1.1-garmentnet` | + GarmentNet, improved texture |
| `v1.5-sdxl` | SDXL base, 768×768 |
| `v2.0-dresscode` | Full garment categories |

---

## 7. Preprocessing Pipeline System Design

```
Raw Dataset
     │
     ├──→ SCHP Model
     │         │
     │         └──→ Parsing Maps ──→ Mask Generation ──→ agnostic-mask/
     │                                                  → agnostic-v3.2/
     │
     ├──→ Detectron2 DensePose
     │         │
     │         └──→ IUV Maps ──→ densepose/
     │
     └──→ Caption Generator (BLIP-2 / CogVLM)
               │
               ├──→ Person descriptions ──→ captions/person/
               └──→ Garment descriptions ──→ captions/garment/
```

All preprocessing steps are embarrassingly parallel and can be distributed across multiple CPU cores using Python multiprocessing or a job scheduler (SLURM/Ray).

```bash
# Run all preprocessing
python data/preprocessing/generate_masks.py --data_dir data/vitonhd --workers 16
python data/preprocessing/generate_densepose.py --data_dir data/vitonhd --gpu 0
python data/preprocessing/generate_captions.py --data_dir data/vitonhd --gpu 0
python data/preprocessing/verify_dataset.py --data_dir data/vitonhd  # Sanity check
```
