# Public Release Setup Document
## Open-Source VTO Model — Publishing, Distribution & Community Launch

**Version:** 1.0  
**Date:** February 2026  

---

## 1. Overview

This document covers everything required to go from a trained model on a GPU cluster to a publicly accessible, community-ready open-source release. A technically excellent model released poorly will fail to reach its audience. Release execution matters as much as model quality.

---

## 2. Pre-Release Preparation

### 2.1 Final Model Export

Convert training checkpoints to the distribution-ready format before any publishing steps:

```python
# scripts/prepare_release.py
"""
Converts training checkpoint to distribution-ready format.
Uses EMA weights, converts to safetensors, strips optimizer state.
"""

from safetensors.torch import save_file
from diffusers import UNet2DConditionModel
import torch
from pathlib import Path

def prepare_release(
    ema_checkpoint_path: str,
    output_dir: str,
    version: str = "v1.0.0"
):
    output = Path(output_dir) / version
    output.mkdir(parents=True, exist_ok=True)
    
    print("Loading EMA checkpoint...")
    ema_state = torch.load(ema_checkpoint_path, map_location="cpu")
    
    # Extract UNet from EMA state
    unet_state = ema_state["ema_unet"]
    
    # Load UNet config
    unet = UNet2DConditionModel.from_pretrained(
        "runwayml/stable-diffusion-inpainting", subfolder="unet"
    )
    unet.load_state_dict(unet_state)
    
    # Save in diffusers format as safetensors
    print("Saving UNet in safetensors format...")
    unet.save_pretrained(output / "unet", safe_serialization=True)
    
    # Save IP-Adapter projection weights
    ip_state = ema_state["ip_adapter"]
    save_file(ip_state, output / "ip_adapter" / "ip_adapter.safetensors")
    
    # Copy standard components (VAE, tokenizer, schedulers) by reference
    # These link to the parent SD1.5 model — no need to duplicate 4GB
    _copy_standard_components("runwayml/stable-diffusion-inpainting", output)
    
    # Generate model_index.json
    _generate_model_index(output, version)
    
    print(f"Release prepared at: {output}")
    print(f"Total size: {_get_dir_size_gb(output):.1f} GB")

def _get_dir_size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9
```

### 2.2 Model Validation (Final Check)

Run the full validation suite one last time on the release candidate weights:

```bash
# Final pre-release validation
python evaluation/evaluate.py \
  --model_path release/v1.0.0 \
  --test_data data/vitonhd/test \
  --output_dir evaluation_results/release_v1.0.0 \
  --generate_comparison_grid \
  --n_comparison_samples 20

# Expected output:
# SSIM:  0.823 (threshold: 0.80 ✓)
# LPIPS: 0.091 (threshold: 0.10 ✓)
# FID:   13.8  (threshold: 15.0 ✓)
# Release candidate PASSES all quality gates.
```

---

## 3. Hugging Face Hub Setup

### 3.1 Create Organization and Repository

```bash
# Install HF CLI
pip install huggingface_hub

# Login
huggingface-cli login
# Enter your HF token when prompted

# Create organization (if not exists) at huggingface.co/new-org
# Recommended org name: something memorable and brandable

# Create model repository
python -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(
    repo_id='your-org/open-vto',
    repo_type='model',
    private=False,    # Public release
    exist_ok=True,
)
print('Repository created: https://huggingface.co/your-org/open-vto')
"
```

### 3.2 Upload Model to Hub

```python
# scripts/upload_to_hub.py
from huggingface_hub import HfApi
from pathlib import Path

def upload_model(local_dir: str, repo_id: str, version_tag: str):
    api = HfApi()
    
    print(f"Uploading to {repo_id}...")
    
    # Upload all model files
    api.upload_folder(
        folder_path=local_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Release {version_tag}: Initial public release of Open-VTO",
        ignore_patterns=["*.pyc", "__pycache__", ".git"],
    )
    
    # Create version tag
    api.create_tag(
        repo_id=repo_id,
        tag=version_tag,
        tag_message=f"Open-VTO {version_tag} release",
        repo_type="model",
    )
    
    print(f"Upload complete: https://huggingface.co/{repo_id}")
    print(f"Tagged as: {version_tag}")

if __name__ == "__main__":
    upload_model(
        local_dir="release/v1.0.0",
        repo_id="your-org/open-vto",
        version_tag="v1.0.0"
    )
```

### 3.3 HuggingFace Spaces Setup (Web Demo)

```python
# Create Space
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(
    repo_id="your-org/open-vto-demo",
    repo_type="space",
    space_sdk="gradio",
    private=False,
)

# Upload demo files
api.upload_folder(
    folder_path="demo/",            # Contains app.py, requirements.txt
    repo_id="your-org/open-vto-demo",
    repo_type="space",
)
```

**demo/app.py** — the Gradio Space application:

```python
import gradio as gr
import torch
from PIL import Image
from open_vto import OpenVTOPipeline

# Load model (cached after first load)
pipe = None

def get_pipeline():
    global pipe
    if pipe is None:
        pipe = OpenVTOPipeline.from_pretrained(
            "your-org/open-vto",
            torch_dtype=torch.float16,
        ).to("cuda")
    return pipe

def try_on(person_image, garment_image, steps, guidance_scale, ip_scale):
    if person_image is None or garment_image is None:
        return None, "Please upload both a person image and a garment image."
    
    pipeline = get_pipeline()
    result = pipeline(
        person_image=Image.fromarray(person_image),
        garment_image=Image.fromarray(garment_image),
        num_inference_steps=int(steps),
        guidance_scale=float(guidance_scale),
        ip_adapter_scale=float(ip_scale),
    ).images[0]
    
    return result, "✓ Done"

with gr.Blocks(title="Open-VTO Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 👗 Open-VTO — Free & Open-Source Virtual Try-On")
    gr.Markdown("Upload a person photo and a garment photo to see the try-on result.")
    
    with gr.Row():
        person_input = gr.Image(label="Person Photo", type="numpy")
        garment_input = gr.Image(label="Garment Photo", type="numpy")
        output_image = gr.Image(label="Try-On Result", type="pil")
    
    with gr.Row():
        steps_slider = gr.Slider(20, 50, value=30, step=5, label="Steps")
        cfg_slider = gr.Slider(1.0, 5.0, value=2.5, step=0.5, label="Guidance Scale")
        ip_slider = gr.Slider(0.5, 1.5, value=1.0, step=0.1, label="Garment Influence")
    
    status = gr.Textbox(label="Status", interactive=False)
    btn = gr.Button("👗 Generate Try-On", variant="primary")
    
    btn.click(
        fn=try_on,
        inputs=[person_input, garment_input, steps_slider, cfg_slider, ip_slider],
        outputs=[output_image, status],
    )
    
    gr.Examples(
        examples=[["examples/person1.jpg", "examples/tshirt1.jpg"]],
        inputs=[person_input, garment_input],
    )

demo.launch()
```

---

## 4. GitHub Repository Setup

### 4.1 Repository Configuration

```bash
# Initialize and push
git init
git add .
git commit -m "Initial release: Open-VTO v1.0.0"
git branch -M main
git remote add origin https://github.com/your-org/open-vto.git
git push -u origin main

# Create release tag
git tag -a v1.0.0 -m "Open-VTO v1.0.0 — Initial public release"
git push origin v1.0.0
```

### 4.2 GitHub Repository Settings

Enable in repository Settings:
- **Issues:** On (with templates)
- **Discussions:** On (community Q&A)
- **Sponsorships:** On (allow community support)
- **Projects:** On (roadmap tracking)
- **Wiki:** Off initially (documentation in README)
- **Branch protection on `main`:** Require PR reviews

### 4.3 Issue Templates

```markdown
<!-- .github/ISSUE_TEMPLATE/bug_report.md -->
---
name: Bug Report
about: Something isn't working correctly
labels: bug
---

## Describe the bug
<!-- What went wrong? -->

## To Reproduce
```python
# Minimal code to reproduce the issue
```

## Expected behavior
<!-- What should have happened? -->

## Environment
- OS: 
- GPU: 
- VRAM: 
- Python version: 
- PyTorch version: 
- diffusers version: 
- open-vto version: 

## Sample inputs (if applicable)
<!-- Attach person and garment images if the issue is visual -->
```

```markdown
<!-- .github/ISSUE_TEMPLATE/quality_issue.md -->
---
name: Quality Issue
about: The model produces poor results for specific inputs
labels: quality
---

## Input description
- Person image: [describe or attach]
- Garment image: [describe or attach]
- Garment type: [t-shirt / shirt / hoodie / etc.]
- Pose: [frontal / side / seated / etc.]

## Observed issue
<!-- What's wrong with the output? -->

## Configuration used
```python
pipe(person_image=..., garment_image=..., num_inference_steps=X, guidance_scale=Y)
```
```

### 4.4 GitHub Actions — Automated Testing on PRs

```yaml
# .github/workflows/pr_tests.yml
name: PR Tests

on:
  pull_request:
    branches: [main]

jobs:
  lint-and-test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v4
    
    - name: Setup Python
      uses: actions/setup-python@v5
      with:
        python-version: '3.10'
        cache: 'pip'
    
    - name: Install deps (CPU)
      run: |
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
        pip install -e ".[dev]"
    
    - name: Lint (black + isort + flake8)
      run: make lint
    
    - name: Type check (mypy)
      run: mypy open_vto/ --ignore-missing-imports
    
    - name: Unit tests (no GPU)
      run: pytest tests/unit/ -v --tb=short
```

---

## 5. Launch Communication

### 5.1 Hugging Face Blog Post Outline

Publish on the HuggingFace blog (or your own blog, then submit to HF) at launch:

```
Title: "Open-VTO: A Fully Open-Source Virtual Try-On Model"

Sections:
1. The Problem — Why all VTO models are NC-licensed and what that means
2. Our Approach — Architecture overview (2 diagrams)
3. Results — SSIM/LPIPS/FID comparison table + visual comparison grid (10+ examples)
4. How to Use — 5-line code snippet for instant try-on
5. How We Trained It — Brief training overview, link to training guide
6. Roadmap — v1.1, v1.5 SDXL, v2.0 plans
7. How to Contribute — Link to GitHub
```

### 5.2 Technical Communities to Announce In

| Community | Platform | Announcement Type |
|---|---|---|
| Hugging Face community | HF Forums / Twitter | Blog post + demo link |
| r/MachineLearning | Reddit | Research announcement post |
| r/StableDiffusion | Reddit | Demo + usage guide |
| Papers With Code | PWC | Add model listing |
| AI Twitter/X | Twitter/X | Thread with before/after examples |
| Discord — Stable Diffusion | Discord | #show-and-tell channel |
| Discord — Hugging Face | Discord | #model-releases channel |

### 5.3 Sample Announcement Post

```
🎉 Introducing Open-VTO — the first fully open-source Virtual Try-On model!

✅ Apache 2.0 / RAIL-M license — use it commercially
✅ Full training code published
✅ Works with a 3-line Python API
✅ Live demo on HF Spaces

Every other VTO model (IDM-VTON, CatVTON, HR-VITON) is restricted to 
non-commercial use. We built Open-VTO from scratch on openly licensed 
weights so that anyone — indie devs, startups, researchers — can build 
virtual try-on features without licensing fees or restrictions.

📊 VITON-HD benchmark: SSIM 0.82 | LPIPS 0.09 | FID 13.8
🎯 Approaching state-of-the-art on upper-body garments

Try it now:
🤗 Demo: https://huggingface.co/spaces/your-org/open-vto-demo
💻 Code: https://github.com/your-org/open-vto
📦 Weights: https://huggingface.co/your-org/open-vto
```

---

## 6. Post-Release Operations

### 6.1 First 30 Days — Active Monitoring

- Respond to all GitHub Issues within 48 hours.
- Review and merge community PRs within 1 week.
- Monitor HF Spaces for GPU errors or crashes.
- Log common user issues to inform v1.1 priorities.

### 6.2 Version Update Process

```bash
# For any model update:
# 1. Train and evaluate new checkpoint
# 2. Update CHANGELOG.md
# 3. Update model card with new metrics
# 4. Tag new version in git
# 5. Upload to HF Hub with new commit + tag
# 6. Update Space with any new features
# 7. Announce in GitHub Discussions

git tag -a v1.1.0 -m "v1.1.0: Added GarmentNet for improved texture fidelity"
python scripts/upload_to_hub.py --version v1.1.0
```

### 6.3 Community Contribution Guide

```markdown
# CONTRIBUTING.md

## Ways to Contribute

1. **Report quality issues** — Use the quality issue template to report cases where 
   the model underperforms. Include the input images.

2. **Training data curation** — Help identify and clean poor-quality training pairs.

3. **Training improvements** — PRs with architectural improvements, training tricks, 
   or LoRA specializations are welcome.

4. **Documentation** — Improve guides, add tutorials, translate README.

5. **Evaluation** — Add new evaluation metrics or test categories.

## Development Setup
[...]

## PR Guidelines
- All PRs must pass CI (lint + unit tests).
- Architectural changes require a brief writeup explaining the motivation.
- Model weight changes require evaluation results in the PR description.
```
