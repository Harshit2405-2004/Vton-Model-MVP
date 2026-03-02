# MVP Technical Document
## Open-Source VTO Model — Minimum Viable Product Specification

**Version:** 1.0  
**Date:** February 2026  
**Status:** Draft  

---

## 1. MVP Scope Definition

The MVP targets a single, well-defined capability: **upper-body garment try-on using an SD1.5-inpainting base model**, trained on VITON-HD, with IP-Adapter garment conditioning and DensePose pose guidance. This scope is chosen to validate the full pipeline end-to-end at manageable compute cost before scaling.

### What MVP Includes
- SD1.5 Inpainting UNet expanded to 13 input channels (+ DensePose).
- IP-Adapter for garment semantic conditioning.
- Full preprocessing pipeline (masking, DensePose, captioning).
- Training loop with gradient checkpointing and mixed precision.
- Inference Python API + Gradio demo.
- Evaluation on VITON-HD test set with SSIM, LPIPS, FID metrics.

### What MVP Defers
- GarmentNet parallel UNet (added in v1.1 for texture fidelity).
- SDXL base (scaled to in v1.5).
- DressCode full-body categories (added in v2.0).
- LoRA-only training variant (prototyped in parallel track).

---

## 2. Base Model Selection

**Selected: `runwayml/stable-diffusion-inpainting` (SD1.5 Inpainting)**

Rationale:
- CreativeML Open RAIL-M license — commercially permissible.
- 9-channel UNet input (already handles mask + masked image) — minimal architecture modification needed to reach 13 channels.
- 512×512 native resolution — appropriate for VITON-HD.
- Well-supported in `diffusers` — extensive training examples available.
- Lower VRAM requirement than SDXL — feasible on 24GB GPUs.

Alternative considered: `stabilityai/stable-diffusion-xl-base-1.0` — deferred to v1.5 due to higher compute cost.

---

## 3. MVP Architecture

```
Input Side:
  Person Image (512×512) ──→ VAE Encode ──→ Person Latents (4ch)
  Masked Person Image ──────→ VAE Encode ──→ Masked Latents (4ch)
  Agnostic Mask ────────────→ Downsample ──→ Mask Latent (1ch)
  DensePose Map ────────────→ VAE Encode ──→ DensePose Latents (4ch)

  ↓ Concatenate along channel dim
  UNet Input: 13 channels

Conditioning Side:
  Garment Image ──→ CLIP Vision Encoder ──→ IP-Adapter Projection ──→ Cross-Attention
  Person Caption ─→ CLIP Text Encoder ──────────────────────────────→ Cross-Attention
  Garment Caption → CLIP Text Encoder ──────────────────────────────→ Cross-Attention

Core:
  13ch UNet Input + Conditioning ──→ SD1.5 UNet (Modified) ──→ Predicted Noise

Output Side:
  DDPM/DDIM Denoising Loop ──→ VAE Decode ──→ Output Person Image (512×512)
```

---

## 4. UNet Modification — Channel Expansion

The SD1.5 inpainting UNet has 9 input channels. We expand to 13 by adding 4 DensePose latent channels.

```python
import torch
from diffusers import UNet2DConditionModel

def expand_unet_channels(unet: UNet2DConditionModel) -> UNet2DConditionModel:
    """
    Expand SD1.5 inpainting UNet from 9 to 13 input channels.
    New channels (DensePose) are zero-initialized to preserve pretrained behavior.
    """
    old_conv = unet.conv_in  # (320, 9, 3, 3)
    
    new_conv = torch.nn.Conv2d(
        in_channels=13,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        padding=old_conv.padding
    )
    
    # Copy pretrained weights for original 9 channels
    with torch.no_grad():
        new_conv.weight[:, :9, :, :] = old_conv.weight
        new_conv.weight[:, 9:, :, :] = 0.0  # Zero-init new channels
        new_conv.bias = old_conv.bias
    
    unet.conv_in = new_conv
    unet.config.in_channels = 13
    return unet
```

---

## 5. IP-Adapter Integration

IP-Adapter replaces the standard cross-attention processors in the UNet with dual cross-attention processors that accept both text and image embeddings.

```python
from transformers import CLIPVisionModelWithProjection
import torch.nn as nn

class IPAdapterImageProjection(nn.Module):
    """Projects CLIP image features to IP-Adapter token space."""
    def __init__(self, clip_dim: int = 1024, unet_cross_dim: int = 768, num_tokens: int = 4):
        super().__init__()
        self.proj = nn.Linear(clip_dim, num_tokens * unet_cross_dim)
        self.norm = nn.LayerNorm(unet_cross_dim)
        self.num_tokens = num_tokens
        self.unet_cross_dim = unet_cross_dim
    
    def forward(self, clip_embeds):
        # clip_embeds: (B, clip_dim)
        tokens = self.proj(clip_embeds)
        tokens = tokens.view(-1, self.num_tokens, self.unet_cross_dim)
        return self.norm(tokens)

# CLIP Vision Encoder
image_encoder = CLIPVisionModelWithProjection.from_pretrained(
    "openai/clip-vit-large-patch14"
)
ip_projection = IPAdapterImageProjection(clip_dim=768, unet_cross_dim=768, num_tokens=4)
```

---

## 6. Training Objective

Standard denoising diffusion training with MSE loss on noise prediction:

```python
def compute_loss(batch, unet, vae, noise_scheduler, text_encoder, image_encoder, ip_proj):
    B = batch["person"].shape[0]
    
    with torch.no_grad():
        # Encode all images to latent space
        p_lat = encode(vae, batch["person"])           # (B, 4, 64, 64)
        g_lat = encode(vae, batch["garment"])          # (B, 4, 64, 64)
        mp_lat = encode(vae, batch["masked_person"])   # (B, 4, 64, 64)
        dp_lat = encode(vae, batch["densepose"])       # (B, 4, 64, 64)
        mask_lat = downsample_mask(batch["mask"])      # (B, 1, 64, 64)
        
        # Get garment IP-Adapter tokens
        g_clip = image_encoder(batch["garment"]).image_embeds
        ip_tokens = ip_proj(g_clip)                    # (B, 4, 768)
        
        # Get text embeddings (concatenate person + garment captions)
        txt_emb = get_text_embeddings(text_encoder, batch)  # (B, 154, 768)
    
    # Sample timestep and add noise
    t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (B,))
    noise = torch.randn_like(p_lat)
    noisy = noise_scheduler.add_noise(p_lat, noise, t)
    
    # Build 13-channel UNet input
    unet_in = torch.cat([noisy, mask_lat, mp_lat, dp_lat], dim=1)
    
    # Predict noise
    noise_pred = unet(unet_in, t, encoder_hidden_states=txt_emb,
                      ip_adapter_image_embeds=ip_tokens).sample
    
    return F.mse_loss(noise_pred, noise)
```

---

## 7. MVP Training Configuration

| Parameter | Value | Rationale |
|---|---|---|
| Base model | SD1.5 Inpainting | Open license, lower VRAM |
| Resolution | 512 × 512 | VITON-HD native |
| Batch size | 4 per GPU | Fits 24GB VRAM with gradient checkpointing |
| Gradient accumulation | 4 steps | Effective batch = 16 |
| Learning rate | 1e-5 | Standard for fine-tuning diffusion models |
| LR scheduler | Cosine with warmup (500 steps) | Prevents early instability |
| Optimizer | AdamW 8-bit | Halves optimizer memory |
| Mixed precision | BF16 | A100 native, more stable than FP16 |
| Training steps | 50,000 | Baseline; extend if metrics plateau |
| Gradient checkpointing | Enabled | ~30% memory reduction |
| EMA | 0.9999, update every 10 steps | Smoother weights for inference |
| Dataset | VITON-HD training split (~11,000 pairs) | Standard benchmark |
| Checkpoint frequency | Every 5,000 steps | Recovery + intermediate eval |

---

## 8. Evaluation Protocol

Test on the VITON-HD test split (2,032 pairs). Metrics computed on generated vs. ground-truth images:

| Metric | Tool | Target |
|---|---|---|
| SSIM | `skimage.metrics.structural_similarity` | > 0.80 |
| LPIPS | `lpips` library (AlexNet backbone) | < 0.10 |
| FID | `pytorch_fid` | < 15.0 |

Qualitative evaluation: Visual inspection of 100 randomly sampled test pairs, rated on garment texture fidelity, body preservation, and edge sharpness.

---

## 9. MVP Deliverables Checklist

- [ ] `preprocess.py` — full preprocessing pipeline (mask, densepose, captions)
- [ ] `dataset.py` — PyTorch Dataset class for VITON-HD
- [ ] `model.py` — UNet modification + IP-Adapter integration
- [ ] `train.py` — accelerate-based training script
- [ ] `evaluate.py` — SSIM/LPIPS/FID evaluation
- [ ] `inference.py` — single-image try-on inference API
- [ ] `demo.py` — Gradio web interface
- [ ] `README.md` — setup, training, inference instructions
- [ ] `model_card.md` — Hugging Face model card
- [ ] Trained checkpoint published to Hugging Face Hub

---

## 10. Known MVP Limitations

- **Pose range**: MVP performs best on frontal standing poses; extreme angles may produce artifacts.
- **Texture detail**: Without GarmentNet, very fine patterns (small text, intricate prints) may be slightly blurred.
- **Background complexity**: Very complex or unusual backgrounds may show slight bleed at garment edges.
- **Garment type**: Optimized for upper-body. Lower-body and full-body garments are outside MVP scope.
- **Resolution**: 512×512 output; higher-resolution output requires SDXL upgrade.
