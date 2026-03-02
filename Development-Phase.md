# Development Phase Document
## Open-Source VTO Model — Development Phases & Milestones

**Version:** 1.0  
**Date:** February 2026  

---

## Overview

Development is organized into six phases, each building directly on the last. Each phase has explicit entry criteria (what must be true before you start), deliverables, and exit criteria (what must be true before you proceed). This prevents the common failure mode of building complex architecture on top of an unvalidated foundation.

---

## Phase 0: Foundation & Environment Setup
**Duration:** Week 1–2  
**Goal:** Establish a working development environment and confirm all tools function correctly before writing any VTO-specific code.

### Entry Criteria
- Access to at least one GPU with 24GB+ VRAM (local or cloud).
- Python 3.10+, CUDA 12.1+.

### Tasks

**0.1 Environment setup**
```bash
conda create -n vto python=3.10
conda activate vto
pip install torch==2.1.0 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers==0.25.0 transformers==4.36.0 accelerate==0.26.0
pip install xformers bitsandbytes einops
pip install gradio Pillow numpy scikit-image lpips
pip install detectron2 --extra-index-url https://dl.fbaipublicfiles.com/detectron2/wheels/cu121/torch2.1/index.html
```

**0.2 Smoke test — basic diffusion inference**
- Load SD1.5 inpainting pipeline.
- Run inference on a test image.
- Confirm output resolution, dtype, and visual quality.

**0.3 Confirm DensePose works**
- Run Detectron2 DensePose on a test person image.
- Visualize the IUV output.

**0.4 Confirm SCHP works**
- Run SCHP segmentation on a test person image.
- Verify correct parsing label assignment.

### Deliverables
- `environment.yml` — pinned dependency list.
- `scripts/setup_environment.sh` — automated setup script.
- `tests/test_environment.py` — smoke tests for all tools.

### Exit Criteria
- All smoke tests pass.
- SD1.5 inpainting produces visually correct output.
- DensePose and SCHP produce correct outputs on test images.

---

## Phase 1: Data Pipeline Development
**Duration:** Week 2–4  
**Goal:** Build and validate the complete preprocessing pipeline. This is the most time-intensive phase and must be done thoroughly — garbage data produces garbage models.

### Entry Criteria
- Phase 0 complete.
- VITON-HD dataset downloaded (request at official repo).

### Tasks

**1.1 Dataset download and organization**
- Download VITON-HD (~11k train pairs, ~2k test pairs).
- Organize according to the directory structure in System Design doc.
- Write `verify_dataset.py` to check all files exist and are valid images.

**1.2 Agnostic mask generation**
- Implement `generate_masks.py` using SCHP.
- Target labels for upper-body: `[5: upper-clothes, 6: dress, 7: coat, 11: left arm, 13: right arm]`.
- Dilate mask by 8px to ensure full garment coverage.
- Validate: Overlay mask on person images and spot-check 50 samples.

**1.3 DensePose map generation**
- Implement `generate_densepose.py` using Detectron2.
- Handle failures gracefully (if DensePose fails on a person, log and skip that pair).
- Save as 3-channel PNG (IUV map) at same resolution as person image.
- Validate: Visualize 20 DensePose outputs.

**1.4 Caption generation**
- Implement `generate_captions.py` using BLIP-2 or LLaVA.
- Person caption template: "A [gender] person [pose] [body build], wearing [non-garment clothing visible]".
- Garment caption template: "A [color] [material] [garment type] with [notable features]".
- Save as JSON: `{image_id: {person: str, garment: str}}`.
- Validate: Review 100 generated captions for quality.

**1.5 Dataset class implementation**
- Implement `VITONHDDataset` class (see System Design doc).
- Implement `__len__`, `__getitem__`, proper image transforms.
- Implement augmentation pipeline (consistent across all modalities).

**1.6 DataLoader validation**
```python
# Sanity check — run this before any model training
dataset = VITONHDDataset("data/vitonhd", split="train")
loader = DataLoader(dataset, batch_size=4, num_workers=4)
batch = next(iter(loader))

# Verify shapes
assert batch["person"].shape == (4, 3, 512, 512)
assert batch["garment"].shape == (4, 3, 512, 512)
assert batch["mask"].shape == (4, 1, 512, 512)
assert batch["masked_person"].shape == (4, 3, 512, 512)
assert batch["densepose"].shape == (4, 3, 512, 512)
assert isinstance(batch["person_caption"][0], str)
```

### Deliverables
- Complete preprocessing pipeline scripts.
- `VITONHDDataset` and `DressCodeDataset` classes.
- `data/vitonhd/` preprocessed and verified.

### Exit Criteria
- `verify_dataset.py` passes on full training set with < 1% failure rate.
- DataLoader produces correctly shaped, visually sane batches.
- Caption quality reviewed and acceptable.

---

## Phase 2: Model Architecture Implementation
**Duration:** Week 3–5 (overlaps with Phase 1)  
**Goal:** Implement the modified UNet and IP-Adapter integration. Validate the forward pass without any training.

### Entry Criteria
- Phase 0 complete.
- SD1.5 inpainting model downloaded.

### Tasks

**2.1 UNet channel expansion**
- Implement `expand_unet_channels()` in `models/unet_modification.py`.
- Write unit test: confirm output shape unchanged, new channels zero-initialized.

**2.2 IP-Adapter implementation**
- Implement `IPAdapterImageProjection` module.
- Implement `IPAdapterAttnProcessor` — dual cross-attention processor.
- Replace all `attn2` (cross-attention) processors in the UNet.
- Write unit test: confirm attention output shape unchanged.

**2.3 Full forward pass test**
```python
# Must run without error before any training
unet = expand_unet_channels(load_sd15_unet())
ip_proj = IPAdapterImageProjection()

# Fake data
unet_in = torch.randn(2, 13, 64, 64)
timesteps = torch.tensor([500, 500])
text_emb = torch.randn(2, 154, 768)
ip_tokens = torch.randn(2, 4, 768)

# Forward pass
noise_pred = unet(unet_in, timesteps, encoder_hidden_states=text_emb,
                  ip_adapter_image_embeds=ip_tokens).sample

assert noise_pred.shape == (2, 4, 64, 64)
print("Forward pass: OK")
```

**2.4 Full pipeline test (inference only)**
- Wire together: VAE + CLIP + modified UNet + DDIM scheduler.
- Run 5-step inference on a real person/garment pair.
- Output will look like noise at this stage — that's fine.
- Goal: confirm end-to-end data flow works.

### Deliverables
- `models/unet_modification.py`
- `models/ip_adapter.py`
- `models/pipeline.py` (inference-only, untrained)
- Passing unit tests for all components.

### Exit Criteria
- Forward pass runs without error.
- All tensor shapes match expected dimensions.
- End-to-end inference pipeline runs (results meaningless at this point).

---

## Phase 3: Training Loop Implementation
**Duration:** Week 4–6  
**Goal:** Implement, test, and verify the training loop before committing GPU time.

### Entry Criteria
- Phases 1 and 2 complete.
- Forward pass validated.

### Tasks

**3.1 Loss function**
- Implement `compute_training_loss()` in `training/loss.py`.
- Standard denoising MSE loss.
- Optional: perceptual loss term (add later if needed).

**3.2 EMA implementation**
- Implement `ExponentialMovingAverage` in `training/ema.py`.
- Decay: 0.9999, update every 10 steps.
- EMA weights are used for inference; training weights are for gradient updates.

**3.3 Training script**
- Implement `training/train.py` with `accelerate` for multi-GPU support.
- Include: checkpoint saving, logging, validation inference every N steps.
- Connect to Weights & Biases (W&B) for experiment tracking.

**3.4 Single-batch overfit test**
Before running any real training:
```python
# Overfit on 1 batch — loss should reach near-zero in ~500 steps
# If it doesn't, there's a bug in the training loop
single_batch_data = next(iter(train_loader))
for step in range(500):
    loss = training_step(single_batch_data)
    if step % 50 == 0:
        print(f"Step {step}: loss = {loss.item():.4f}")
# Expected: loss drops from ~1.0 to < 0.01
```

**3.5 Short training run validation**
- Run 1,000 steps on 10% of the dataset.
- Verify: loss decreasing, no NaN/Inf, memory stable, checkpointing working.
- Run evaluation at step 1,000: results will be poor but not garbage.

### Deliverables
- `training/train.py`, `training/trainer.py`, `training/loss.py`, `training/ema.py`.
- W&B integration for experiment tracking.
- Training runs successfully for 1,000+ steps without crashes.

### Exit Criteria
- Single-batch overfit test passes (loss < 0.01).
- 1,000-step run completes without errors.
- Loss curve is monotonically decreasing (no divergence).

---

## Phase 4: Full Training Run (MVP)
**Duration:** Week 6–10  
**Goal:** Train the MVP model to convergence on VITON-HD. See Training Phase document for detailed training protocol.

### Entry Criteria
- Phase 3 complete and validated.
- Full preprocessed VITON-HD dataset ready.
- GPU compute budget secured.

### Tasks
- Run full 50,000-step training on VITON-HD (~11k pairs).
- Monitor loss, sample quality, and evaluation metrics.
- Tune hyperparameters if needed based on initial results.
- Full details in `training-phase.md`.

### Exit Criteria
- SSIM > 0.80 on VITON-HD test set.
- LPIPS < 0.10 on VITON-HD test set.
- FID < 15.0 on VITON-HD test set.

---

## Phase 5: Evaluation, Polish, and Release
**Duration:** Week 10–12  
**Goal:** Evaluate, document, and release the model publicly.

### Tasks
- Run full evaluation suite on VITON-HD test set.
- Generate comparison grids vs. IDM-VTON results (from their paper).
- Write complete README and model card.
- Create Gradio demo and deploy to Hugging Face Spaces.
- Publish model weights to Hugging Face Hub.
- Write and publish a technical blog post.
- Open GitHub repository publicly.

### Deliverables
- Public GitHub repository.
- Hugging Face model (weights + model card).
- Hugging Face Spaces demo.
- Technical blog post.

### Exit Criteria
- All evaluation metrics meet targets.
- Documentation complete and reviewed.
- Model publicly accessible and runnable by a new user in < 10 minutes.

---

## Development Timeline Summary

| Phase | Duration | Key Milestone |
|---|---|---|
| 0: Environment | Week 1–2 | All tools smoke-tested |
| 1: Data Pipeline | Week 2–4 | Full dataset preprocessed |
| 2: Architecture | Week 3–5 | Forward pass validated |
| 3: Training Loop | Week 4–6 | Overfit test passed |
| 4: Full Training | Week 6–10 | Metrics targets met |
| 5: Release | Week 10–12 | Public release live |
