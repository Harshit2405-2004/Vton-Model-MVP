# Training Phase Document
## Open-Source VTO Model — Training Protocol & Execution Guide

**Version:** 1.0  
**Date:** February 2026  

---

## 1. Training Philosophy

Training a VTO diffusion model is not a single event — it is a structured process of progressive refinement. Each training phase builds on the last, with explicit checkpoints where you evaluate quality and decide whether to proceed, tune, or debug. Never run a 50,000-step training run without first validating a 1,000-step run. GPU time is expensive; debugging time is more expensive.

---

## 2. Training Phases Overview

| Phase | Steps | Dataset | Purpose | Expected Outcome |
|---|---|---|---|---|
| 0: Overfit Test | 500 | 1 batch | Validate training loop | Loss < 0.01 on single batch |
| 1: Sanity Training | 5,000 | 1,000 pairs | Validate pipeline | Visible (rough) try-on results |
| 2: MVP Training | 50,000 | VITON-HD full | Achieve quality targets | SSIM > 0.80 |
| 3: Extended Training | +30,000 | VITON-HD + aug | Improve robustness | SSIM > 0.83 |
| 4: DressCode Expansion | 80,000 | VITON-HD + DressCode | Broader coverage | Multi-category support |

---

## 3. Phase 0: Overfit Test

**Purpose:** Confirm training loop is implemented correctly before spending GPU time.  
**Duration:** ~10 minutes on 1 GPU.

```python
# scripts/overfit_test.py
def run_overfit_test():
    # Load all components
    vae, unet, ip_proj, text_encoder, image_encoder, scheduler = load_all_components()
    
    # Load exactly ONE batch and cache it
    dataset = VITONHDDataset("data/vitonhd", split="train")
    single_batch = next(iter(DataLoader(dataset, batch_size=4)))
    
    optimizer = AdamW8bit(get_trainable_params(unet, ip_proj), lr=1e-4)
    
    losses = []
    for step in range(500):
        loss = compute_training_loss(single_batch, vae, unet, ip_proj, 
                                     text_encoder, image_encoder, scheduler)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        if step % 50 == 0:
            print(f"Step {step:4d} | Loss: {loss.item():.4f}")
    
    final_loss = losses[-1]
    assert final_loss < 0.01, f"Overfit test FAILED: final loss {final_loss:.4f} > 0.01"
    print(f"Overfit test PASSED: {losses[0]:.4f} → {final_loss:.6f}")
```

**Pass criteria:** Loss drops from ~1.0 to < 0.01 within 500 steps.  
**If failing:** Check that VAE is frozen, gradients are flowing to UNet, timestep sampling is correct.

---

## 4. Phase 1: Sanity Training Run

**Purpose:** Validate full data pipeline, logging, checkpointing, and multi-GPU setup.  
**Duration:** ~1–2 hours on 4× A100.  
**Dataset:** 1,000 randomly sampled training pairs.

```bash
accelerate launch --config_file configs/accelerate/multi_gpu_4x.yaml training/train.py \
  --config configs/train_sd15.yaml \
  --max_train_steps 5000 \
  --train_data_dir data/vitonhd/train \
  --train_subset 1000 \
  --output_dir checkpoints/sanity \
  --validation_steps 500 \
  --checkpointing_steps 1000 \
  --learning_rate 1e-5 \
  --report_to wandb \
  --run_name "sanity-run-1k"
```

**What to check:**
- Loss curve is smoothly decreasing (no spikes or flat regions).
- Validation samples at step 500 show rough garment shape placement (will be blurry).
- Validation samples at step 5,000 show clearer garment outlines.
- No OOM errors.
- Checkpoint saves correctly and reloads.

**Pass criteria:** No crashes, decreasing loss, visible try-on structure in validation samples.

---

## 5. Phase 2: MVP Full Training

**Purpose:** Train to quality targets on the full VITON-HD dataset.  
**Duration:** ~60–80 hours on 4× A100 80GB.  
**Expected compute cost:** ~$350–$450 on Lambda Labs.

### 5.1 Training Command

```bash
accelerate launch --config_file configs/accelerate/multi_gpu_4x.yaml training/train.py \
  --config configs/train_sd15.yaml \
  --pretrained_model_name "runwayml/stable-diffusion-inpainting" \
  --max_train_steps 50000 \
  --train_data_dir data/vitonhd/train \
  --output_dir checkpoints/mvp_run_01 \
  --resolution 512 \
  --train_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --learning_rate 1e-5 \
  --lr_scheduler cosine_with_restarts \
  --lr_warmup_steps 500 \
  --validation_steps 2000 \
  --checkpointing_steps 5000 \
  --use_8bit_adam \
  --gradient_checkpointing \
  --mixed_precision bf16 \
  --enable_xformers_memory_efficient_attention \
  --use_ema \
  --ema_decay 0.9999 \
  --report_to wandb \
  --run_name "mvp-vitonhd-full"
```

### 5.2 Training Configuration File

```yaml
# configs/train_sd15.yaml
model:
  pretrained_model: "runwayml/stable-diffusion-inpainting"
  unet_in_channels: 13          # 4 (noisy) + 1 (mask) + 4 (masked) + 4 (densepose)
  ip_adapter_num_tokens: 4
  ip_adapter_scale: 1.0

training:
  max_train_steps: 50000
  resolution: 512
  train_batch_size: 4
  gradient_accumulation_steps: 4  # Effective batch = 16
  
  # Optimizer
  optimizer: adamw_8bit
  learning_rate: 1e-5
  weight_decay: 1e-2
  adam_beta1: 0.9
  adam_beta2: 0.999
  adam_epsilon: 1e-8
  max_grad_norm: 1.0
  
  # Scheduler
  lr_scheduler: cosine_with_restarts
  lr_warmup_steps: 500
  lr_num_cycles: 1
  
  # Memory
  gradient_checkpointing: true
  mixed_precision: bf16
  xformers: true
  
  # What to train (everything else is frozen)
  trainable_modules:
    - unet
    - ip_adapter_projection
  
  # EMA
  use_ema: true
  ema_decay: 0.9999
  ema_update_every: 10

noise_scheduler:
  type: DDPMScheduler
  num_train_timesteps: 1000
  beta_schedule: scaled_linear
  prediction_type: epsilon

logging:
  report_to: wandb
  validation_steps: 2000
  checkpointing_steps: 5000
  num_validation_images: 8
```

### 5.3 Frozen vs. Trainable Components

```python
# Exact freeze specification
def setup_model_for_training(components):
    # FREEZE: Never update these
    components["vae"].requires_grad_(False)
    components["text_encoder"].requires_grad_(False)
    components["image_encoder"].requires_grad_(False)  # CLIP vision
    
    # TRAIN: Update these
    components["unet"].requires_grad_(True)
    components["ip_projection"].requires_grad_(True)
    
    # Enable gradient checkpointing on trained components
    components["unet"].enable_gradient_checkpointing()
    
    # Count parameters
    trainable = sum(p.numel() for p in components["unet"].parameters() if p.requires_grad)
    trainable += sum(p.numel() for p in components["ip_projection"].parameters())
    total = sum(p.numel() for p in components["unet"].parameters())
    
    print(f"Trainable: {trainable/1e6:.1f}M / Total UNet: {total/1e6:.1f}M "
          f"({100*trainable/total:.1f}%)")
```

### 5.4 Expected Training Dynamics

| Step Range | Expected Loss | Expected Visual Quality |
|---|---|---|
| 0 – 2,000 | 0.08 – 0.15 | Blurry garment shape, wrong colors |
| 2,000 – 10,000 | 0.06 – 0.09 | Rough garment placement, colors improving |
| 10,000 – 25,000 | 0.04 – 0.07 | Clear garment with some texture |
| 25,000 – 50,000 | 0.03 – 0.05 | Good texture, correct fit, minor artifacts |

If loss is significantly outside these ranges at any stage, pause and investigate before continuing.

### 5.5 Checkpoint Evaluation Schedule

```bash
# Run evaluation at key checkpoints
for STEP in 10000 20000 30000 40000 50000; do
  python evaluation/evaluate.py \
    --checkpoint checkpoints/mvp_run_01/checkpoint-${STEP} \
    --test_data data/vitonhd/test \
    --output_dir evaluation_results/step_${STEP}
done
```

---

## 6. Phase 3: Extended Training & Refinement

Run only if Phase 2 results meet MVP targets but have room for improvement.

### 6.1 IP-Adapter Scale Tuning

The IP-Adapter scale controls how strongly the garment image guides generation vs. text:

```python
# Typical effective range: 0.5 – 1.5
# Higher = garment features dominate
# Lower = more creative freedom, less fidelity

# A/B test at inference time without retraining
for scale in [0.5, 0.75, 1.0, 1.25, 1.5]:
    pipeline.set_ip_adapter_scale(scale)
    results = run_on_val_set(pipeline)
    print(f"Scale {scale}: SSIM={results['ssim']:.3f}, LPIPS={results['lpips']:.3f}")
```

### 6.2 Guidance Scale Tuning

```python
# Classifier-free guidance scale controls adherence to conditioning
# VTO models typically work best at lower CFG (1.5–3.0)
# Higher CFG can cause over-saturation and artifacts

for cfg in [1.5, 2.0, 2.5, 3.0, 4.0]:
    results = evaluate_with_cfg(pipeline, cfg)
    print(f"CFG {cfg}: SSIM={results['ssim']:.3f}, FID={results['fid']:.1f}")
```

### 6.3 Learning Rate Warm Restart (if adding DressCode)

When expanding to DressCode, use a warm restart rather than training from scratch:

```bash
accelerate launch training/train.py \
  --resume_from_checkpoint checkpoints/mvp_run_01/final \
  --train_data_dir data/vitonhd/train:data/dresscode/upper_body/train \
  --max_train_steps 80000 \    # Continue from step 50k
  --learning_rate 3e-6 \       # Reduced LR for fine-tuning
  --output_dir checkpoints/dresscode_expansion
```

---

## 7. Training Monitoring & Intervention Guide

### 7.1 W&B Dashboard — Key Metrics to Watch

- `train/loss` — should decrease smoothly. Spikes > 2× running average warrant investigation.
- `train/grad_norm` — should be in range 0.1–2.0. Values > 10 indicate exploding gradients.
- `train/lr` — confirms scheduler is behaving correctly.
- `val/samples` — visual quality of validation outputs at each checkpoint.
- `system/gpu_memory` — confirm memory is not increasing over time (memory leak).

### 7.2 Intervention Decision Tree

```
Loss increasing for 2,000+ steps?
├── Check learning rate (too high?)
├── Check for data loading bugs (same batch repeating?)
└── Reduce LR by 3× and continue

Loss NaN?
├── Stop immediately, save emergency checkpoint
├── Check for bad data samples (all-black images, corrupted DensePose)
├── Check gradient norm (enable gradient clipping if > 5.0)
└── Reduce LR by 10× and restart from last good checkpoint

Loss stuck / not decreasing after 10k steps?
├── Check that UNet gradients are non-zero
├── Verify frozen components are actually frozen
├── Try increasing LR by 2×
└── Check if IP-Adapter scale is too high (masking UNet training signal)

Validation images look unrealistic (pure noise after 10k steps)?
├── Verify UNet input channels are correct (13, not 9)
├── Verify mask is being applied correctly
└── Check VAE scaling factor (must be 0.18215)
```

---

## 8. Final Model Export

After training, export the model for distribution:

```python
# training/export_model.py
def export_for_distribution(
    unet_checkpoint: str,
    ip_adapter_checkpoint: str,
    output_dir: str
):
    """
    Export trained model in Hugging Face diffusers format.
    Uses EMA weights for all components.
    """
    # Load EMA weights
    unet = load_unet_from_ema_checkpoint(unet_checkpoint)
    ip_adapter = load_ip_adapter(ip_adapter_checkpoint)
    
    # Build pipeline
    pipeline = OpenVTOPipeline(
        vae=AutoencoderKL.from_pretrained("runwayml/stable-diffusion-inpainting", subfolder="vae"),
        text_encoder=CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14"),
        tokenizer=CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14"),
        image_encoder=CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14"),
        unet=unet,
        ip_adapter=ip_adapter,
        scheduler=DDIMScheduler.from_pretrained("runwayml/stable-diffusion-inpainting", 
                                                 subfolder="scheduler"),
    )
    
    # Save in diffusers format
    pipeline.save_pretrained(output_dir)
    
    # Convert to safetensors
    convert_to_safetensors(output_dir)
    
    print(f"Model exported to {output_dir}")
    print(f"Total size: {get_dir_size(output_dir):.1f} GB")
```
