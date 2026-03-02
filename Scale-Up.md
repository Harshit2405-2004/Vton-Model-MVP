# Scale-Up Document
## Open-Source VTO Model — Scaling from SD1.5 to SDXL and Beyond

**Version:** 1.0  
**Date:** February 2026  

---

## 1. Overview

Scale-up refers to the deliberate progression from the MVP SD1.5 model (512×512) to higher-capacity architectures — SDXL (768×1024), and eventually FLUX-based models. Each scale-up phase introduces substantially higher compute costs and architectural complexity. This document defines the technical changes, cost projections, and decision criteria for each jump.

The guiding principle is **validate before scaling**. Never commit to a scale-up until the previous tier meets all quality targets. A well-trained small model is always more useful than a poorly-trained large one.

---

## 2. Scale-Up Progression

```
MVP (v1.0)                v1.1                    v1.5                    v2.0+
SD1.5 Inpainting    →    SD1.5 + GarmentNet   →   SDXL Inpainting    →   FLUX-based
512 × 512                512 × 512                768 × 1024              1024 × 1024
IP-Adapter only          Dual UNet                Dual UNet + IP          Next-gen arch
VITON-HD only            VITON-HD                 VITON-HD + DressCode    Synthetic data
~860M params             ~1.7B params             ~3.5B params            ~12B params
~24GB VRAM               ~40GB VRAM               ~80GB VRAM (per GPU)    ~160GB+ VRAM
```

---

## 3. v1.1 Scale-Up: Adding GarmentNet

### 3.1 What Changes

The only architectural addition is the **parallel GarmentNet UNet**. Everything else (base model, resolution, dataset) stays the same. This is a targeted improvement to texture fidelity without the cost of moving to SDXL.

**Expected improvement:** SSIM +0.02–0.04, LPIPS -0.02–0.03. Noticeable improvement on garments with fine patterns, logos, and complex textures.

### 3.2 Architecture Changes

```python
# v1.1 change: Initialize GarmentNet from the same SD1.5 weights
garment_net = UNet2DConditionModel.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    subfolder="unet"
)
# GarmentNet does NOT need the 13-channel expansion
# It operates on standard 4-channel garment latents

# Feature injection: modify TryonNet's self-attention layers
class GarmentAugmentedSelfAttention(nn.Module):
    """
    Replaces standard self-attention in TryonNet.
    Concatenates GarmentNet feature maps to K and V before attention.
    """
    def __init__(self, original_attn: Attention, inject_scale: float = 1.0):
        super().__init__()
        self.attn = original_attn
        self.inject_scale = inject_scale
        self.garment_features = None  # Set externally before each forward pass
    
    def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
        query = self.attn.to_q(hidden_states)
        
        if self.garment_features is not None:
            # Concatenate garment features to keys and values
            combined = torch.cat([hidden_states, 
                                  self.garment_features * self.inject_scale], dim=1)
            key = self.attn.to_k(combined)
            value = self.attn.to_v(combined)
        else:
            key = self.attn.to_k(hidden_states)
            value = self.attn.to_v(hidden_states)
        
        return self.attn.scaled_dot_product_attention(query, key, value)
```

### 3.3 Training Configuration Changes

```yaml
# configs/train_sd15_v11.yaml — changes from v1.0
model:
  use_garment_net: true
  garment_net_pretrained: "runwayml/stable-diffusion-inpainting"
  garment_inject_scale: 1.0     # Tune between 0.5–1.5
  garment_inject_layers: "all"  # or specify layers: [3, 4, 5, 6, 7, 8]

training:
  # Resume from v1.0 checkpoint
  resume_from: "checkpoints/mvp_v1.0/final"
  max_train_steps: 80000        # 30k additional steps
  learning_rate: 3e-6           # Reduced for fine-tuning
  
  trainable_modules:
    - unet                      # TryonNet (continue training)
    - garment_net               # New — train from scratch
    - ip_adapter_projection     # Continue training
```

### 3.4 Compute Requirements (v1.1)

| Item | Requirement |
|---|---|
| Min VRAM | 40GB per GPU (dual UNet doubles model memory) |
| Recommended | 4× A100 80GB |
| Additional training steps | ~30,000 |
| Additional compute cost | ~$190–250 |
| Expected training time | ~35 hours on 4× A100 |

---

## 4. v1.5 Scale-Up: SDXL Base

### 4.1 Why SDXL

SDXL offers substantially better image quality at native 768–1024px resolution. The UNet is approximately 3× larger with improved cross-attention and more sophisticated VAE. For VTO, this means cleaner garment edges, better face/skin preservation, and more realistic fabric rendering.

**Trade-off:** SDXL requires 3–4× more VRAM and training compute. This is not a trivial upgrade.

### 4.2 Key Architectural Differences — SD1.5 vs SDXL

| Feature | SD1.5 | SDXL |
|---|---|---|
| UNet size | ~860M params | ~2.6B params |
| Default resolution | 512×512 | 768×768 to 1024×1024 |
| Text encoders | 1 (CLIP ViT-L) | 2 (CLIP ViT-L + OpenCLIP ViT-bigG) |
| Cross-attention dim | 768 | 2048 (concatenated from both encoders) |
| VAE | SD1.5 VAE | Improved VAE (better color fidelity) |
| Latent channels | 4 | 4 (same) |
| Latent compression | 8× (512→64) | 8× (1024→128) |

### 4.3 Architecture Migration

```python
# Load SDXL inpainting base
from diffusers import StableDiffusionXLInpaintPipeline

sdxl_pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
)
unet_sdxl = sdxl_pipe.unet

# SDXL inpainting UNet already has 9 input channels
# Expand to 13 exactly as with SD1.5
unet_sdxl = expand_unet_channels(unet_sdxl)  # Same function works

# SDXL has two text encoders — both must be used
text_encoder_1 = sdxl_pipe.text_encoder     # CLIP ViT-L, 768-dim
text_encoder_2 = sdxl_pipe.text_encoder_2   # OpenCLIP ViT-bigG, 1280-dim

# Text embeddings are concatenated: 768 + 1280 = 2048-dim
# IP-Adapter projection must output 2048-dim tokens for SDXL
ip_projection_sdxl = IPAdapterImageProjection(
    clip_dim=1024,           # CLIP ViT-L/14 image embed dim
    unet_cross_dim=2048,     # SDXL cross-attention dimension
    num_tokens=4
)

# SDXL also requires "add_time_ids" and "add_text_embeds" 
# for micro-conditioning — handle in the forward pass
```

### 4.4 SDXL Training Configuration

```yaml
# configs/train_sdxl_v15.yaml
model:
  pretrained_model: "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
  unet_in_channels: 13
  ip_adapter_num_tokens: 4
  ip_adapter_cross_dim: 2048      # SDXL cross-attention dim
  use_garment_net: true
  
data:
  resolution: 768                 # SDXL native resolution
  # Aspect ratio bucketing for variable-size training
  aspect_ratio_buckets:
    - [768, 768]
    - [832, 704]
    - [896, 640]
    - [1024, 576]

training:
  max_train_steps: 80000
  train_batch_size: 2             # Reduced from 4 — SDXL is much larger
  gradient_accumulation_steps: 8  # Effective batch = 16
  learning_rate: 8e-6
  
  # DeepSpeed ZeRO-2 required for SDXL with GarmentNet
  deepspeed: true
  deepspeed_stage: 2
  
  trainable_modules:
    - unet
    - garment_net
    - ip_adapter_projection
```

### 4.5 Compute Requirements (v1.5 SDXL)

| Item | Requirement |
|---|---|
| Min VRAM per GPU | 40GB (barely, with all optimizations) |
| Recommended | 8× A100 80GB |
| Training steps | 80,000 |
| Estimated compute cost | $1,200–$1,800 |
| Expected training time | ~100 hours on 8× A100 |

### 4.6 SDXL-Specific Optimizations

```python
# Aspect ratio bucketing — critical for SDXL quality
# SDXL was trained on variable aspect ratios; square-only training degrades quality
class AspectRatioBucketSampler(torch.utils.data.Sampler):
    """
    Groups images by aspect ratio for efficient batching.
    Avoids padding waste and preserves SDXL's multi-resolution training distribution.
    """
    BUCKETS = [(768, 768), (832, 704), (704, 832), (896, 640), (640, 896)]
    
    def __init__(self, dataset, batch_size: int):
        self.dataset = dataset
        self.batch_size = batch_size
        self.buckets = self._assign_buckets()
    
    def _assign_buckets(self):
        buckets = defaultdict(list)
        for idx, item in enumerate(self.dataset):
            w, h = item["original_size"]
            best_bucket = min(self.BUCKETS, key=lambda b: abs(b[0]/b[1] - w/h))
            buckets[best_bucket].append(idx)
        return buckets

# torch.compile for SDXL speed improvement (~15%)
if torch.__version__ >= "2.0":
    unet = torch.compile(unet, mode="reduce-overhead")
```

---

## 5. v2.0+ Scale-Up: FLUX and Beyond

### 5.1 FLUX Architecture Considerations

FLUX (Black Forest Labs) represents a fundamentally different architecture from SD — it uses a **Diffusion Transformer (DiT)** rather than a UNet. The architectural approach to conditioning will need to be rethought:

- No UNet self/cross-attention layers to inject into directly.
- Conditioning through sequence concatenation in the transformer.
- GarmentNet-style injection must be reimplemented for transformer blocks.
- Current VTO adaptations for FLUX are in early research (OmniTry being a leading example).

### 5.2 FLUX Migration Strategy

```
Don't migrate to FLUX until:
1. SDXL model meets all v1.5 quality targets
2. At least one peer-reviewed FLUX VTO paper is published
3. The FLUX model's commercial license is confirmed permissive
4. Community implementations of FLUX VTO conditioning are available
```

Monitor: OmniTry (FLUX-based VTO), any new FLUX VTO papers on arXiv.

---

## 6. Scale-Up Decision Framework

Before committing to each scale-up, answer these questions:

```
Gate: MVP → v1.1 (Add GarmentNet)
  ✓ SSIM > 0.80 on VITON-HD test?
  ✓ Training stable with no recurring NaN/divergence issues?
  ✓ Compute budget available for 30k additional steps?
  → If all YES: proceed to v1.1

Gate: v1.1 → v1.5 (Move to SDXL)
  ✓ SSIM > 0.83 on VITON-HD test?
  ✓ LPIPS < 0.08?
  ✓ Community engagement positive (GitHub stars, issues)?
  ✓ Compute budget ~$1,500+ available?
  ✓ DressCode dataset access confirmed?
  → If all YES: proceed to v1.5

Gate: v1.5 → v2.0 (FLUX or next-gen)
  ✓ v1.5 meets all release targets?
  ✓ FLUX VTO methodology is proven and documented?
  ✓ FLUX license confirmed for commercial open-source use?
  → If all YES: begin v2.0 exploration
```
