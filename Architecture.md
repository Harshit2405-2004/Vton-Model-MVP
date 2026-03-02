# Architecture Document
## Open-Source VTO Model — System Architecture

**Version:** 1.0  
**Date:** February 2026  

---

## 1. Architectural Overview

The VTO model is a **conditional latent diffusion model** that generates a photorealistic image of a person wearing a specified garment. It extends Stable Diffusion's inpainting architecture with three additional conditioning mechanisms: DensePose for geometric body understanding, IP-Adapter for garment semantic conditioning, and (in v1.1+) a parallel GarmentNet for texture fidelity.

The architecture follows a dual-path design inspired by IDM-VTON's published methodology, re-implemented from scratch on commercially permissive base weights.

---

## 2. High-Level Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         VTO MODEL PIPELINE                               │
├─────────────────────┬───────────────────────┬───────────────────────────┤
│   INPUT PROCESSING  │   CONDITIONING ENGINE │   GENERATION ENGINE       │
├─────────────────────┼───────────────────────┼───────────────────────────┤
│                     │                       │                           │
│  Person Image ──────┼─→ CLIP Vision ──────→ IP-Adapter Cross-Attn      │
│       ↓             │                       │           ↓               │
│  SCHP Segmentation  │  Garment Caption ──→ CLIP Text ──→ Cross-Attn    │
│       ↓             │  Person Caption ───→ CLIP Text ──→ Cross-Attn    │
│  Agnostic Mask      │                       │           ↓               │
│       ↓             │  (v1.1+) GarmentNet ──────────→ Self-Attn Inject │
│  DensePose ─────────┼───────────────────────→  13ch UNet (TryonNet)    │
│       ↓             │                       │           ↓               │
│  VAE Encode ────────┼─→ 13-channel concat ──┼──→ Noise Prediction      │
│                     │                       │           ↓               │
│  Garment Image ─────┼─→ VAE Encode ─────────┼──→ DDIM Denoising Loop   │
│                     │                       │           ↓               │
│                     │                       │    VAE Decode             │
│                     │                       │           ↓               │
│                     │                       │   Output Person Image     │
└─────────────────────┴───────────────────────┴───────────────────────────┘
```

---

## 3. Component Architecture

### 3.1 Variational Autoencoder (VAE)

**Purpose:** Compress images from pixel space (512×512×3) to latent space (64×64×4).

- **Source:** Pre-trained `stabilityai/sd-vae-ft-mse` (SD1.5 compatible).
- **Role:** Encodes person image, masked person image, garment image, and DensePose map into latent representations. Decodes final latents back to pixel space.
- **Training behavior:** Frozen during VTO training — VAE weights are never updated.
- **Scaling factor:** `0.18215` — multiply by this after encoding, divide before decoding.

```
Image (3, 512, 512) ──→ VAE Encoder ──→ Latent (4, 64, 64) × 0.18215
Latent (4, 64, 64) ÷ 0.18215 ──→ VAE Decoder ──→ Image (3, 512, 512)
```

### 3.2 CLIP Text Encoder

**Purpose:** Encode text captions describing the person and garment into embeddings for cross-attention conditioning.

- **Source:** `openai/clip-vit-large-patch14` (ViT-L/14).
- **Embedding dimension:** 768.
- **Concatenation strategy:** Person caption and garment caption are both encoded and concatenated along the sequence dimension before being passed to the UNet. This doubles the context length but gives the UNet access to both descriptions simultaneously.
- **Training behavior:** Frozen.

```
Person Caption (str) ──→ CLIP Tokenizer ──→ CLIP Text Encoder ──→ (B, 77, 768)
Garment Caption (str) ─→ CLIP Tokenizer ──→ CLIP Text Encoder ──→ (B, 77, 768)
                                                         Concat ──→ (B, 154, 768)
```

### 3.3 CLIP Vision Encoder (for IP-Adapter)

**Purpose:** Extract high-level semantic features from the garment image for image-level cross-attention conditioning.

- **Source:** `openai/clip-vit-large-patch14` (ViT-L/14).
- **Output:** `image_embeds` — global image embedding (B, 768).
- **IP-Adapter Projection:** A trainable linear layer projects this to `(B, num_tokens, 768)` where `num_tokens=4`. These tokens attend to the UNet's cross-attention layers alongside text tokens.
- **Training behavior:** CLIP encoder frozen; IP-Adapter projection layer is trained.

### 3.4 TryonNet (Main UNet)

**Purpose:** Core denoising network. Takes the noisy 13-channel latent input and iteratively denoises it to produce the final person-with-garment latents.

- **Base:** `runwayml/stable-diffusion-inpainting` UNet (SD1.5).
- **Architecture modification:** Input `conv_in` layer expanded from 9→13 channels. New 4 channels (DensePose) are zero-initialized.
- **Input channels (13):**

| Channels | Source | Description |
|---|---|---|
| 4 | Noisy person latents | The signal being denoised |
| 4 | Masked person latents | Person with clothing region zeroed out |
| 1 | Downsampled binary mask | Indicates where to synthesize clothing |
| 4 | DensePose latents | Body surface UV map for geometric guidance |

- **Cross-attention layers:** Receive concatenated text + IP-Adapter garment tokens.
- **Self-attention layers (v1.1+):** Receive injected GarmentNet feature maps.
- **Training behavior:** All UNet weights are fine-tuned. In parameter-efficient variants, only LoRA adapters are trained.

### 3.5 GarmentNet (Parallel UNet — v1.1+)

**Purpose:** Encode the clean garment image independently to extract low-level texture, pattern, and structural features. These are injected into TryonNet's self-attention layers to preserve fine-grained garment detail.

- **Base:** Same UNet architecture as TryonNet, initialized from the same SD1.5 weights.
- **Input:** Clean garment image latents (4 channels, no noise, timestep-conditioned).
- **Feature injection:** At each UNet resolution block, intermediate feature maps from GarmentNet are concatenated with TryonNet's key and value tensors in self-attention:

```
TryonNet Self-Attention (at each block):
  Q = from TryonNet features
  K = concat(TryonNet features, GarmentNet features)  ← garment injected here
  V = concat(TryonNet features, GarmentNet features)  ← and here
  Output = Attention(Q, K, V)
```

- **Training behavior:** All GarmentNet weights are fine-tuned jointly with TryonNet.

### 3.6 Noise Scheduler

- **Type:** `DDPMScheduler` (training), `DDIMScheduler` (inference).
- **Timesteps:** 1000 (training), 50 (inference DDIM).
- **Beta schedule:** `scaled_linear` (same as SD1.5).
- **Prediction type:** `epsilon` (predict noise, not x0).

### 3.7 DensePose Preprocessor

**Purpose:** Generate a UV coordinate map of the person's body surface to provide geometric pose information to TryonNet.

- **Tool:** Detectron2 with DensePose R-RCNN (ResNet-50, FPN).
- **Output:** 3-channel IUV image — Index (body part), U coordinate, V coordinate — encoded as an RGB image, then VAE-encoded to 4-channel latent.
- **Significance:** Enables the model to correctly warp and position the garment regardless of body pose.

### 3.8 SCHP (Self-Correction Human Parsing)

**Purpose:** Generate the agnostic mask — a binary mask indicating which pixels of the person image are occupied by the original garment.

- **Tool:** SCHP segmentation model (`exp-schp-201908301523-atr.pth`).
- **Output:** Parsing map with labeled body segments. Upper-body clothing labels (5, 6, 7: upper-clothes, dress, coat) are combined into the binary mask.
- **The mask tells TryonNet:** "Generate new clothing in these regions; preserve everything else."

---

## 4. Data Flow (Training)

```
Step 1 — Load batch
  person_img, garment_img, mask, masked_person, densepose, 
  person_caption, garment_caption

Step 2 — Encode to latent space (frozen VAE)
  p_lat (4, 64, 64) = VAE.encode(person_img)
  g_lat (4, 64, 64) = VAE.encode(garment_img)
  mp_lat (4, 64, 64) = VAE.encode(masked_person)
  dp_lat (4, 64, 64) = VAE.encode(densepose)
  m_lat (1, 64, 64) = interpolate(mask, 64)

Step 3 — Get conditioning signals (frozen encoders)
  txt_emb (B, 154, 768) = CLIP_text(person_caption ⊕ garment_caption)
  ip_tokens (B, 4, 768) = IPProj(CLIP_vision(garment_img))

Step 4 — Add noise
  t ~ Uniform(0, 999)
  noise ~ N(0, I)
  noisy_lat = scheduler.add_noise(p_lat, noise, t)

Step 5 — Build UNet input
  unet_in (13, 64, 64) = cat[noisy_lat, m_lat, mp_lat, dp_lat]

Step 6 — Forward pass (trained UNet)
  noise_pred = TryonNet(unet_in, t, txt_emb, ip_tokens)

Step 7 — Loss and backprop
  loss = MSE(noise_pred, noise)
  loss.backward()
  optimizer.step()
```

---

## 5. Data Flow (Inference)

```
Step 1 — Preprocess inputs
  mask = SCHP(person_img)
  masked_person = person_img * (1 - mask)
  densepose = DensePose(person_img)

Step 2 — Encode all to latents (VAE)

Step 3 — Initialize noise
  latents = randn(4, 64, 64)  # Start from pure noise

Step 4 — Get conditioning
  ip_tokens = IPProj(CLIP_vision(garment_img))
  txt_emb = CLIP_text(person_caption ⊕ garment_caption)

Step 5 — DDIM Denoising Loop (50 steps)
  for t in reversed(timesteps):
    unet_in = cat[latents, m_lat, mp_lat, dp_lat]
    noise_pred = TryonNet(unet_in, t, txt_emb, ip_tokens)
    latents = scheduler.step(noise_pred, t, latents).prev_sample

Step 6 — Decode output
  output_image = VAE.decode(latents / 0.18215)
```

---

## 6. Version Roadmap

| Version | Architecture Delta | Target |
|---|---|---|
| MVP (v1.0) | SD1.5 + 13ch UNet + IP-Adapter | SSIM > 0.80 |
| v1.1 | + GarmentNet parallel UNet | SSIM > 0.83, better texture |
| v1.5 | SDXL base, 768×768 resolution | Higher quality output |
| v2.0 | DressCode training, full-body garments | Broader garment coverage |
| v3.0 | FLUX base exploration, real-time optimization | Next-gen quality |
