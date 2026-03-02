# Dataset Sources & Requirements Document
## Open-Source VTO Model — Data Sources, Access, and Compliance

**Version:** 1.0  
**Date:** February 2026  

---

## 1. Overview

Data is the most critical and most underestimated part of training a VTO model. This document catalogs every dataset used across all training phases — primary benchmark datasets, supplementary datasets, and synthetic augmentation — with access procedures, license status, quality expectations, and preprocessing requirements.

**Critical Rule:** Before including any dataset in training, its license must be reviewed and documented. The model's training data lineage is part of its open-source story.

---

## 2. Primary Datasets

### 2.1 VITON-HD

**Status:** Primary dataset for MVP and all SD1.5 training.

| Property | Detail |
|---|---|
| Full Name | High-Resolution Virtual Try-ON dataset |
| Paper | "VITON-HD: High-Resolution Virtual Try-On via Misalignment-Aware Normalization" (CVPR 2021) |
| Total Pairs | 13,679 (11,647 train / 2,032 test) |
| Resolution | 1024×768 (person image) |
| Garment Type | Upper-body only (t-shirts, shirts, dresses, outerwear) |
| Background | Clean, white/neutral background |
| Raw Size | ~15 GB |
| Preprocessed Size | ~23 GB |

**License & Access:**
- License: **Research/non-commercial use only** per original dataset terms.
- Access: Submit request form on the official GitHub repository.
- Typical approval time: 24–72 hours.
- Download: Google Drive link provided on approval.

**Commercial Use Consideration:**  
VITON-HD images are photographs of real people and garments. The dataset license restricts commercial use. If you intend to release a commercially usable model, you must either (1) confirm the dataset terms permit training for commercial model weights, or (2) use only datasets with confirmed commercial-permissive terms.

**Quality Notes:**
- Person images: consistent frontal studio photography — easy for the model to learn.
- Garment images: flat-lay on white background — very clean and consistent.
- Pre-generated agnostic masks are available but low quality — regenerate with SCHP.
- No DensePose included — must generate.
- No captions — must generate.

**Directory Structure After Download:**
```
vitonhd/
├── train/
│   ├── image/          # 11,647 person images (1024×768 JPG)
│   ├── cloth/          # 11,647 garment images (1024×768 JPG)
│   ├── image-parse-v3/ # Human parsing maps (raw SCHP output)
│   ├── agnostic-v3.2/  # Person images with clothing region blanked
│   └── agnostic-mask/  # Binary masks (pre-generated, low quality — redo)
└── test/
    └── [same structure, 2,032 pairs]
```

**Preprocessing Required:**
- Regenerate agnostic masks with SCHP (improved quality).
- Generate DensePose IUV maps with Detectron2.
- Generate captions with BLIP-2.
- Resize to 512×512 for SD1.5 training.

---

### 2.2 DressCode

**Status:** Required for v2.0 multi-category expansion.

| Property | Detail |
|---|---|
| Full Name | DressCode: Agnostic Progressive Parsing for Cloth Virtual Try-On |
| Paper | "DressCode: Agnostic Parsing for Virtual Try-On" (ECCV 2022) |
| Total Pairs | 53,792 across all categories |
| Resolution | 1024×768 |
| Garment Types | Upper body (15,363), Lower body (8,951), Dresses (29,478) |
| Background | Studio, white/neutral |
| Raw Size | ~50 GB |
| Preprocessed Size | ~78 GB |

**License & Access:**
- License: Research use only.
- Access: Google Form request on the DressCode GitHub repository.
- Approval: 24–72 hours typically.
- Download: Google Drive or direct link.

**Key Advantage Over VITON-HD:**
- 4× more pairs.
- Covers lower-body and full dress categories — VITON-HD is upper-body only.
- More varied pose diversity.
- Better dataset for v2.0 robustness.

**Directory Structure:**
```
dresscode/
├── upper_body/
│   ├── images/         # Person images
│   ├── clothes/        # Garment images
│   ├── skeletons/      # Pre-generated skeleton poses
│   └── dense/          # Pre-generated DensePose (verify quality before use)
├── lower_body/
│   └── [same structure]
└── dresses/
    └── [same structure]
```

**Preprocessing Required:**
- Regenerate masks with SCHP using category-specific labels.
- Verify or regenerate DensePose (included but quality may vary).
- Generate captions with BLIP-2 for all images.
- Resize to 512×512 (SD1.5) or 768×768 (SDXL).

---

## 3. Supplementary Datasets

### 3.1 DeepFashion2

| Property | Detail |
|---|---|
| Purpose | Pre-training IP-Adapter garment encoder, additional garment diversity |
| Size | 491,895 garment images with dense annotations |
| Garment Types | 13 categories across clothing types |
| Resolution | Variable (high resolution) |
| License | Non-commercial research |
| Access | Application on official GitHub |

**Use Case:** Not used for VTO pair training, but valuable for pre-training the IP-Adapter's garment understanding on a much larger and more diverse garment image corpus.

### 3.2 iMaterialist Fashion

| Property | Detail |
|---|---|
| Purpose | Garment segmentation training data, caption diversity |
| Size | ~1M images with segmentation annotations |
| License | Kaggle dataset — check current terms |
| Access | Kaggle competition page |

**Use Case:** Improving SCHP-style mask generation for unusual garment types. Also useful as unlabeled garment images for caption diversity augmentation.

### 3.3 Open Fashion Datasets (Permissive License)

For a fully open-source model, these datasets have more permissive licensing:

| Dataset | Pairs | License | Notes |
|---|---|---|---|
| CLOTH3D | ~5k+ | CC BY-NC | 3D garment dataset — useful for synthetic generation |
| Fashionpedia | 48k images | CC BY 4.0 | Garment segmentation, fully open |
| ModaNet | 55k images | CC BY-NC | Street fashion, segmentation |
| LAION-Fashion | Millions | CC BY-4.0 | Web-scraped, less curated, useful for caption diversity |

**Note:** None of these include the paired (person, garment, try-on result) structure needed for direct VTO training. They are valuable for pre-training and augmentation only.

---

## 4. Synthetic Dataset Generation

### 4.1 Why Synthetic Data?

Labeled VTO pairs (person + garment + ground truth try-on) are extremely expensive to create manually. Synthetic generation can produce unlimited pairs but at lower quality. Extended training should mix synthetic and real data.

### 4.2 Synthetic Pair Generation Pipeline

**Method 1: Re-rendering from CLOTH3D**
- Use the CLOTH3D 3D garment dataset.
- Render garments on 3D human body models at various poses.
- Output: photorealistic (if using high-quality renderer) person + flat garment pairs.
- Volume: ~50k–200k pairs possible.

**Method 2: Garment Extraction from Fashion Images**
```
Source image (clothed person)
  ↓ SCHP segmentation
  ↓ Garment region extraction
  ↓ Perspective unwarp to flat-lay
  → Synthetic "flat garment" image

Source image remains as "ground truth"
Agnostic mask removes garment region from source image
→ Synthetic (masked_person, garment) → ground_truth triplet
```

**Method 3: Text-to-Image Garment Generation**
- Use a fine-tuned SD model to generate flat-lay garment images from text descriptions.
- Pair with real person images.
- Limitation: Ground truth (person actually wearing the generated garment) does not exist — can only use for inference validation, not supervised training.

### 4.3 Synthetic Data Quality Control

Not all synthetic pairs are usable. Apply quality filters:

```python
class SyntheticPairQualityFilter:
    """Filter out low-quality synthetic pairs before training."""
    
    QUALITY_CHECKS = {
        "mask_coverage": (0.05, 0.40),    # Mask must cover 5–40% of image
        "garment_aspect_ratio": (0.5, 2.0), # Garment not too wide/narrow
        "person_detection_score": 0.9,     # DensePose confidence > 0.9
        "image_sharpness": 100.0,          # Laplacian variance > 100
    }
    
    def is_valid(self, pair: dict) -> tuple[bool, str]:
        # Check mask coverage
        coverage = pair["mask"].mean()
        lo, hi = self.QUALITY_CHECKS["mask_coverage"]
        if not (lo <= coverage <= hi):
            return False, f"mask_coverage {coverage:.3f} out of range [{lo}, {hi}]"
        
        # Check image sharpness
        sharpness = cv2.Laplacian(np.array(pair["garment"]), cv2.CV_64F).var()
        if sharpness < self.QUALITY_CHECKS["image_sharpness"]:
            return False, f"garment too blurry: sharpness={sharpness:.1f}"
        
        return True, "OK"
    
    def filter_dataset(self, pairs: list) -> tuple[list, dict]:
        valid, stats = [], defaultdict(int)
        for pair in pairs:
            ok, reason = self.is_valid(pair)
            if ok:
                valid.append(pair)
            else:
                stats[reason.split()[0]] += 1
        
        print(f"Kept {len(valid)}/{len(pairs)} pairs ({100*len(valid)/len(pairs):.1f}%)")
        return valid, dict(stats)
```

---

## 5. Dataset Preprocessing Specification

### 5.1 Required Files Per Image Pair

For every (person_id, garment_id) pair in training, these files must exist:

```
person_id.jpg          → Person image (RGB, 512×512)
garment_id.jpg         → Garment flat-lay (RGB, 512×512)
person_id_mask.png     → Binary agnostic mask (grayscale, 0/255)
person_id_masked.jpg   → Person with mask applied (RGB, 512×512)
person_id_densepose.png → DensePose IUV map (RGB, 512×512)
captions.json          → {"person_id": {"person": "...", "garment": "..."}}
```

### 5.2 Preprocessing Validation

```bash
# Run after all preprocessing is complete
python data/preprocessing/verify_dataset.py \
  --data_dir data/vitonhd/train \
  --check_all_files \
  --check_shapes \
  --check_mask_validity \
  --check_densepose_validity \
  --check_captions \
  --report verify_report.json

# Expected output:
# Checking 11,647 pairs...
# ✓ All files present
# ✓ All shapes correct (512×512)
# ✓ Masks valid (binary, coverage 5–40%)
# ✓ DensePose valid (non-zero body detection)
# ✓ Captions present (avg length: 18 words)
# Dataset ready. 0 issues found.
```

---

## 6. Dataset License Summary Table

| Dataset | Training Use | Commercial Use | Distribution Permitted |
|---|---|---|---|
| VITON-HD | ✓ (research) | ✗ (check terms) | ✗ cannot redistribute |
| DressCode | ✓ (research) | ✗ (check terms) | ✗ cannot redistribute |
| DeepFashion2 | ✓ (research) | ✗ | ✗ |
| Fashionpedia | ✓ | ✓ (CC BY 4.0) | ✓ with attribution |
| LAION-Fashion | ✓ | Review per image | ✗ (scraped content) |
| CLOTH3D | ✓ | ✗ (CC BY-NC) | ✗ |
| Synthetic (self-generated) | ✓ | ✓ | ✓ |

**Implication for Model Release:** If the final released model is trained primarily on VITON-HD and DressCode, the weights may carry licensing restrictions from the training data. For a truly commercially open model, investigate whether training on restricted data produces restricted weights under applicable law, or build a synthetic-data training track as a clean-room alternative.
