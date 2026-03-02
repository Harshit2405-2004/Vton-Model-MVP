# Extended Training Document
## Open-Source VTO Model — Extended Training, Fine-Tuning & Robustness

**Version:** 1.0  
**Date:** February 2026  

---

## 1. What Is Extended Training?

Extended training refers to everything that happens after the initial MVP training run converges — additional training steps to improve robustness, domain expansion to new garment categories, fine-tuning on specific failure cases, and parameter-efficient adaptations for specialized use cases.

The MVP (50,000 steps on VITON-HD) produces a functional model but one that is limited in garment diversity, pose range, and edge-case robustness. Extended training systematically addresses each limitation.

---

## 2. When to Start Extended Training

Extended training must be earned — don't start it to fix a broken MVP. Start it to refine a working one.

**Pre-conditions for extended training:**
- MVP evaluation: SSIM > 0.80, LPIPS < 0.10, FID < 15.0 — all must pass.
- No recurring training instability (NaN, loss spikes, divergence).
- At least 100 qualitative samples manually reviewed and understood.
- Specific failure modes identified and categorized.

**Common failure modes that extended training should target:**

| Failure Mode | Frequency | Root Cause | Extended Training Fix |
|---|---|---|---|
| Garment edge bleeding into background | Common | Mask imprecision | Train on augmented masks ±10px dilation |
| Sleeve distortion on raised arms | Common | Limited pose diversity | Add DressCode, augment poses |
| Loss of fine text/logo on garment | Common | IP-Adapter limitation | Add GarmentNet (v1.1) |
| Color shift on garment | Occasional | VAE encoding artifacts | Tune IP-Adapter scale |
| Background corruption near neck | Occasional | Mask boundary quality | Improve SCHP preprocessing |
| Face/skin tone change | Rare | Inpainting region too large | Tighten mask boundaries |

---

## 3. Extended Training Run — VITON-HD Full Protocol

### 3.1 Configuration

```yaml
# configs/extended_training_vitonhd.yaml
training:
  resume_from: "checkpoints/mvp_v1.0/final_ema"
  max_train_steps: 80000          # 30k additional steps
  learning_rate: 3e-6             # 3x lower than initial training
  lr_scheduler: cosine            # No warmup needed for continuation
  lr_warmup_steps: 0
  
  # Slightly larger effective batch for stability
  train_batch_size: 4
  gradient_accumulation_steps: 4  # Effective batch = 16 per GPU
  
  # Increased augmentation for robustness
  augmentation:
    horizontal_flip_prob: 0.5
    color_jitter_prob: 0.4         # Increased from 0.3
    mask_dilation_range: [-5, 15]  # Random mask dilation variation
    garment_scale_jitter: 0.1      # ±10% garment resize
    
  # Start evaluating more frequently to catch regressions
  validation_steps: 1000           # Every 1k instead of 2k
  checkpointing_steps: 3000
```

### 3.2 Curriculum Learning — Pose Complexity

Sort training samples by pose complexity (measured by DensePose coverage area) and train progressively harder poses:

```python
class CurriculumVITONHDDataset(VITONHDDataset):
    """
    Progressively introduces harder poses as training progresses.
    Phase 1 (0–20k steps): Only frontal, simple poses (DensePose coverage > 0.7)
    Phase 2 (20k–50k steps): All poses
    Phase 3 (50k+ extended): Difficult poses oversampled 2×
    """
    
    def __init__(self, root, split, curriculum_step: int = 0):
        super().__init__(root, split)
        self.curriculum_step = curriculum_step
        self._compute_pose_difficulty()
    
    def _compute_pose_difficulty(self):
        """Assign difficulty score 0–1 based on DensePose body coverage."""
        self.difficulty_scores = []
        for person_id, _ in self.pairs:
            densepose = self._load_densepose(person_id)
            coverage = (densepose[:, :, 0] > 0).mean()  # Index channel > 0 means body detected
            self.difficulty_scores.append(float(coverage))
    
    def get_curriculum_indices(self) -> list:
        if self.curriculum_step < 20000:
            # Easy only: coverage > 0.7
            return [i for i, s in enumerate(self.difficulty_scores) if s > 0.7]
        elif self.curriculum_step < 50000:
            # All samples
            return list(range(len(self.pairs)))
        else:
            # Oversample difficult (coverage < 0.5)
            hard = [i for i, s in enumerate(self.difficulty_scores) if s < 0.5]
            easy = [i for i, s in enumerate(self.difficulty_scores) if s >= 0.5]
            return easy + hard * 2  # Hard samples appear 2× as often
```

---

## 4. DressCode Domain Expansion Training

### 4.1 Multi-Dataset Training Strategy

Mixing VITON-HD and DressCode requires balancing the datasets to prevent VITON-HD quality regression:

```python
class MixedDatasetSampler(torch.utils.data.Sampler):
    """
    Samples from multiple datasets with configurable ratios.
    Prevents one dataset from dominating training.
    """
    
    def __init__(self, datasets: dict, ratios: dict, total_samples: int):
        """
        Args:
            datasets: {"vitonhd": dataset_obj, "dresscode_upper": dataset_obj, ...}
            ratios:   {"vitonhd": 0.5, "dresscode_upper": 0.3, "dresscode_dresses": 0.2}
            total_samples: total samples per epoch
        """
        self.datasets = datasets
        self.ratios = ratios
        self.total_samples = total_samples
    
    def __iter__(self):
        samples = []
        for name, ratio in self.ratios.items():
            n = int(self.total_samples * ratio)
            dataset_len = len(self.datasets[name])
            indices = torch.randint(0, dataset_len, (n,)).tolist()
            samples.extend([(name, idx) for idx in indices])
        
        random.shuffle(samples)
        return iter(samples)

# Recommended ratios for DressCode expansion training
dataset_ratios = {
    "vitonhd": 0.45,           # Preserve VITON-HD performance
    "dresscode_upper": 0.25,   # Upper body expansion
    "dresscode_lower": 0.15,   # Lower body (new capability)
    "dresscode_dresses": 0.15, # Full dress (new capability)
}
```

### 4.2 Category-Specific Mask Regions

DressCode introduces lower-body and full-dress garments, requiring different mask regions than the upper-body-only VITON-HD:

```python
CATEGORY_MASK_LABELS = {
    "upper_body": {
        "schp_labels": [5, 6, 7, 11, 13],   # upper-clothes, dress, coat, arms
        "dilation_px": 8,
    },
    "lower_body": {
        "schp_labels": [9, 12, 16, 17, 18],  # pants, skirt, left/right leg
        "dilation_px": 8,
    },
    "dresses": {
        "schp_labels": [5, 6, 7, 9, 11, 12, 13, 16, 17, 18],  # All clothing
        "dilation_px": 12,
    },
}

def generate_category_mask(person_image, category: str) -> np.ndarray:
    parsing = schp_predictor.predict(person_image)
    labels = CATEGORY_MASK_LABELS[category]
    mask = np.isin(parsing, labels["schp_labels"]).astype(np.uint8)
    return dilate_mask(mask, labels["dilation_px"])
```

### 4.3 DressCode Expansion Training Configuration

```bash
accelerate launch training/train.py \
  --config configs/dresscode_expansion.yaml \
  --resume_from checkpoints/v1.1/final_ema \
  --train_data_dirs \
      "vitonhd:data/vitonhd/train:0.45" \
      "dresscode_upper:data/dresscode/upper_body/train:0.25" \
      "dresscode_lower:data/dresscode/lower_body/train:0.15" \
      "dresscode_dresses:data/dresscode/dresses/train:0.15" \
  --max_train_steps 130000 \
  --learning_rate 5e-6 \
  --output_dir checkpoints/dresscode_v2 \
  --run_name "dresscode-expansion-v2"
```

---

## 5. Parameter-Efficient Fine-Tuning (LoRA Track)

LoRA training runs in parallel with full fine-tuning as a lower-cost exploration track. LoRA adapters can be trained to specialize the model for specific garment types, photography styles, or demographic groups.

### 5.1 LoRA for Domain Specialization

```python
from peft import LoraConfig, get_peft_model

# Example: LoRA fine-tune for formal/business attire
lora_config = LoraConfig(
    r=32,                           # Higher rank = more capacity
    lora_alpha=64,
    target_modules=[
        "to_q", "to_k", "to_v",    # Attention projections
        "to_out.0",                  # Output projection
        "ff.net.0.proj",             # Feed-forward
        "ff.net.2",
    ],
    lora_dropout=0.05,
    bias="none",
)

unet_lora = get_peft_model(unet, lora_config)
unet_lora.print_trainable_parameters()
# Trainable: ~25M params (2.9%) vs 860M total — massive reduction
```

### 5.2 LoRA Training Cost

| LoRA Config | Trainable Params | Training Time (1× A100) | Cost |
|---|---|---|---|
| r=8, 5k steps | ~6M | 2–3 hrs | ~$6 |
| r=16, 10k steps | ~13M | 5–6 hrs | ~$12 |
| r=32, 20k steps | ~25M | 10–12 hrs | ~$25 |

### 5.3 LoRA Merging

After LoRA training, merge back into the base model for deployment:

```python
def merge_lora_into_base(base_unet, lora_checkpoint: str, alpha: float = 1.0):
    """
    Merge trained LoRA weights into the base UNet.
    alpha controls merge strength: 1.0 = full LoRA, 0.5 = blend
    """
    lora_unet = PeftModel.from_pretrained(base_unet, lora_checkpoint)
    merged = lora_unet.merge_and_unload()
    return merged

# Or use diffusers native LoRA loading
pipeline.load_lora_weights("path/to/lora", adapter_name="formal-attire")
pipeline.set_adapters(["formal-attire"], adapter_weights=[0.8])
```

---

## 6. Synthetic Data Augmentation for Extended Training

When real dataset pairs are exhausted, synthetic data extends training without data collection cost.

### 6.1 Generating Synthetic Pairs

```python
class SyntheticPairGenerator:
    """
    Generate synthetic (person, garment) training pairs from images of clothed people.
    Inspired by the 'Enhancing Virtual Try-On' paper's garment extraction approach.
    """
    
    def __init__(self, garment_extractor_model):
        self.extractor = garment_extractor_model
    
    def generate_pair(self, clothed_person_image: Image.Image) -> dict:
        # 1. Segment the garment from the person
        garment_mask = self.segment_garment(clothed_person_image)
        
        # 2. Extract flat-lay garment (warp to frontal, remove wrinkles)
        flat_garment = self.extractor.warp_to_flat(clothed_person_image, garment_mask)
        
        # 3. Generate agnostic person (original is ground truth)
        agnostic_mask = self.generate_agnostic_mask(clothed_person_image)
        masked_person = clothed_person_image * (1 - agnostic_mask)
        
        # 4. Ground truth = original clothed person image
        return {
            "person": masked_person,           # Input: person without garment
            "garment": flat_garment,            # Input: extracted flat garment
            "ground_truth": clothed_person_image,  # Target: original
            "mask": agnostic_mask,
            "synthetic": True,                  # Flag for loss weighting
        }
```

### 6.2 Synthetic Data Weighting

Synthetic pairs are less reliable than real pairs. Apply a lower loss weight:

```python
def compute_weighted_loss(noise_pred, noise_target, batch):
    base_loss = F.mse_loss(noise_pred, noise_target, reduction="none")
    
    # Downweight synthetic samples
    weights = torch.where(
        batch["synthetic"],
        torch.full_like(base_loss[:, 0, 0, 0], 0.7),  # 70% weight for synthetic
        torch.ones_like(base_loss[:, 0, 0, 0])          # 100% weight for real
    )
    
    return (base_loss.mean(dim=[1, 2, 3]) * weights).mean()
```

---

## 7. Extended Training Monitoring

### 7.1 Category-Wise Metrics (for DressCode expansion)

```python
def evaluate_by_category(pipeline, test_datasets: dict) -> dict:
    results = {}
    for category, dataset in test_datasets.items():
        metrics = evaluate_dataset(pipeline, dataset)
        results[category] = metrics
        print(f"{category}: SSIM={metrics['ssim']:.3f}, LPIPS={metrics['lpips']:.3f}")
    return results

# Expected output after DressCode expansion:
# upper_body:  SSIM=0.832, LPIPS=0.082
# lower_body:  SSIM=0.798, LPIPS=0.101   ← Lower (new category, less training)
# dresses:     SSIM=0.811, LPIPS=0.093
```

### 7.2 Regression Guard During Extended Training

Evaluate on the VITON-HD test set every 5,000 steps to ensure expanded training doesn't degrade original performance:

```python
REGRESSION_THRESHOLDS = {
    "ssim": 0.80,    # Must not fall below MVP target
    "lpips": 0.10,   # Must not rise above MVP target
    "fid": 15.0,
}

def check_regression(current_metrics, thresholds):
    regressions = []
    for metric, threshold in thresholds.items():
        op = operator.lt if metric in ["ssim"] else operator.gt
        if op(current_metrics[metric], threshold):
            regressions.append(f"{metric}: {current_metrics[metric]:.3f} crossed threshold {threshold}")
    
    if regressions:
        logger.warning(f"REGRESSION DETECTED: {regressions}")
        # Stop training and alert
        return False
    return True
```

---

## 8. Extended Training Timeline & Cost Summary

| Phase | Starting Point | Steps | Est. Cost | Improvement |
|---|---|---|---|---|
| VITON-HD Full Extended | v1.0 checkpoint | +30k | ~$190 | Robustness, edge quality |
| GarmentNet Addition (v1.1) | v1.0 checkpoint | +30k | ~$250 | Texture fidelity |
| DressCode Expansion | v1.1 checkpoint | +50k | ~$350 | Multi-category coverage |
| SDXL Extended Training | v1.5 checkpoint | +30k | ~$600 | Resolution, quality |
| LoRA specializations | Any checkpoint | 5–20k each | ~$10–50 each | Domain-specific |
