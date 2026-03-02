# Testing Document
## Open-Source VTO Model — Testing Strategy & Test Specifications

**Version:** 1.0  
**Date:** February 2026  

---

## 1. Testing Philosophy

The VTO model has two fundamentally different types of things to test: deterministic software (preprocessing code, model architecture code) and stochastic ML systems (training dynamics, model quality). Both require different testing strategies. Deterministic code gets traditional unit and integration tests. ML quality is tested through a structured evaluation protocol with defined quantitative thresholds.

---

## 2. Test Categories

| Category | Scope | When Run |
|---|---|---|
| Unit Tests | Individual functions and modules | Every commit (CI) |
| Integration Tests | End-to-end pipeline flows | Every PR |
| Architecture Tests | Model forward/backward pass correctness | Every model change |
| Training Smoke Tests | Training loop validates in N steps | Before long training runs |
| Evaluation Tests | Model quality against benchmarks | After each training run |
| Regression Tests | New model vs. previous checkpoint | Before releases |

---

## 3. Unit Tests

### 3.1 UNet Modification Tests

```python
# tests/test_unet_modification.py
import torch
import pytest
from models.unet_modification import expand_unet_channels

class TestUNetChannelExpansion:
    
    def test_output_channels_correct(self):
        """Modified UNet must have 13 input channels."""
        unet = load_test_unet()  # Small mock UNet for CI
        modified = expand_unet_channels(unet)
        assert modified.config.in_channels == 13
        assert modified.conv_in.in_channels == 13
    
    def test_pretrained_weights_preserved(self):
        """Original 9 channels must retain pretrained weights exactly."""
        unet = load_test_unet()
        original_weights = unet.conv_in.weight.data.clone()
        modified = expand_unet_channels(unet)
        
        torch.testing.assert_close(
            modified.conv_in.weight.data[:, :9, :, :],
            original_weights
        )
    
    def test_new_channels_zero_initialized(self):
        """New DensePose channels must be zero-initialized."""
        unet = load_test_unet()
        modified = expand_unet_channels(unet)
        
        new_channel_weights = modified.conv_in.weight.data[:, 9:, :, :]
        assert new_channel_weights.abs().max().item() == 0.0
    
    def test_forward_pass_shape(self):
        """Forward pass must produce correct output shape."""
        unet = expand_unet_channels(load_test_unet())
        
        dummy_input = torch.randn(1, 13, 64, 64)
        dummy_timestep = torch.tensor([500])
        dummy_encoder_hidden = torch.randn(1, 77, 768)
        
        output = unet(dummy_input, dummy_timestep, dummy_encoder_hidden).sample
        assert output.shape == (1, 4, 64, 64)
    
    def test_forward_pass_no_nan(self):
        """Forward pass must not produce NaN values."""
        unet = expand_unet_channels(load_test_unet())
        output = unet(torch.randn(1, 13, 64, 64), torch.tensor([500]),
                     torch.randn(1, 77, 768)).sample
        assert not torch.isnan(output).any()
```

### 3.2 IP-Adapter Tests

```python
# tests/test_ip_adapter.py
class TestIPAdapter:
    
    def test_projection_output_shape(self):
        """IP-Adapter projection must output correct token shape."""
        proj = IPAdapterImageProjection(clip_dim=768, unet_cross_dim=768, num_tokens=4)
        clip_embeds = torch.randn(2, 768)
        tokens = proj(clip_embeds)
        assert tokens.shape == (2, 4, 768)
    
    def test_attention_processor_installed(self):
        """All attn2 processors must be replaced with IP-Adapter processors."""
        unet = load_test_unet()
        unet = install_ip_adapter(unet)
        
        for name, proc in unet.attn_processors.items():
            if "attn2" in name:
                assert isinstance(proc, IPAdapterAttnProcessor)
    
    def test_forward_with_ip_tokens(self):
        """Forward pass with IP-Adapter tokens must work correctly."""
        unet = install_ip_adapter(expand_unet_channels(load_test_unet()))
        ip_tokens = torch.randn(1, 4, 768)
        
        output = unet(
            torch.randn(1, 13, 64, 64),
            torch.tensor([500]),
            encoder_hidden_states=torch.randn(1, 77, 768),
            ip_adapter_image_embeds=ip_tokens
        ).sample
        
        assert output.shape == (1, 4, 64, 64)
        assert not torch.isnan(output).any()
```

### 3.3 Dataset Tests

```python
# tests/test_dataset.py
class TestVITONHDDataset:
    
    @pytest.fixture
    def dataset(self, tmp_path):
        """Create a minimal mock dataset for testing."""
        create_mock_vitonhd(tmp_path, n_samples=10)
        return VITONHDDataset(str(tmp_path), split="train")
    
    def test_length(self, dataset):
        assert len(dataset) == 10
    
    def test_item_shapes(self, dataset):
        item = dataset[0]
        assert item["person"].shape == (3, 512, 512)
        assert item["garment"].shape == (3, 512, 512)
        assert item["mask"].shape == (1, 512, 512)
        assert item["masked_person"].shape == (3, 512, 512)
        assert item["densepose"].shape == (3, 512, 512)
    
    def test_item_value_ranges(self, dataset):
        item = dataset[0]
        # Normalized images: [-1, 1]
        assert item["person"].min() >= -1.0
        assert item["person"].max() <= 1.0
        # Mask: binary [0, 1]
        assert set(item["mask"].unique().tolist()).issubset({0.0, 1.0})
    
    def test_captions_are_strings(self, dataset):
        item = dataset[0]
        assert isinstance(item["person_caption"], str)
        assert isinstance(item["garment_caption"], str)
        assert len(item["person_caption"]) > 0
        assert len(item["garment_caption"]) > 0
    
    def test_augmentation_consistency(self, dataset):
        """Augmentations must be applied identically to all spatial modalities."""
        # Request same item twice with fixed seed — should be identical
        torch.manual_seed(42)
        item1 = dataset[0]
        torch.manual_seed(42)
        item2 = dataset[0]
        torch.testing.assert_close(item1["person"], item2["person"])
```

### 3.4 Preprocessing Tests

```python
# tests/test_preprocessing.py
class TestMaskGeneration:
    
    def test_mask_is_binary(self, sample_person_image):
        mask = generate_agnostic_mask(sample_person_image)
        unique_vals = set(np.unique(mask).tolist())
        assert unique_vals.issubset({0, 255})
    
    def test_mask_covers_clothing_region(self, sample_person_with_tshirt):
        mask = generate_agnostic_mask(sample_person_with_tshirt)
        # Mask must cover at least some of the torso area
        h, w = mask.shape
        torso_region = mask[h//4:3*h//4, w//4:3*w//4]
        assert torso_region.sum() > 0, "Mask must cover torso region"
    
    def test_mask_same_size_as_input(self, sample_person_image):
        mask = generate_agnostic_mask(sample_person_image)
        assert mask.shape[:2] == sample_person_image.shape[:2]

class TestDensePoseGeneration:
    
    def test_output_shape(self, sample_person_image):
        densepose = generate_densepose(sample_person_image)
        assert densepose.shape == (*sample_person_image.shape[:2], 3)
    
    def test_output_not_all_zeros(self, sample_person_image):
        densepose = generate_densepose(sample_person_image)
        assert densepose.sum() > 0
```

---

## 4. Integration Tests

### 4.1 End-to-End Pipeline Test

```python
# tests/test_pipeline.py
class TestVTOPipeline:
    
    @pytest.fixture(scope="class")
    def pipeline(self):
        """Load a small test model for integration tests."""
        return OpenVTOPipeline.from_pretrained("test-checkpoints/mini-vto")
    
    def test_pipeline_runs_without_error(self, pipeline, sample_person, sample_garment):
        result = pipeline(person_image=sample_person, garment_image=sample_garment,
                         num_inference_steps=5)
        assert result is not None
    
    def test_output_is_pil_image(self, pipeline, sample_person, sample_garment):
        result = pipeline(person_image=sample_person, garment_image=sample_garment,
                         num_inference_steps=5)
        assert isinstance(result, PIL.Image.Image)
    
    def test_output_dimensions_match_input(self, pipeline, sample_person, sample_garment):
        result = pipeline(person_image=sample_person, garment_image=sample_garment,
                         num_inference_steps=5)
        assert result.size == sample_person.size
    
    def test_deterministic_with_seed(self, pipeline, sample_person, sample_garment):
        gen1 = torch.Generator().manual_seed(42)
        gen2 = torch.Generator().manual_seed(42)
        
        result1 = pipeline(sample_person, sample_garment, generator=gen1, num_inference_steps=5)
        result2 = pipeline(sample_person, sample_garment, generator=gen2, num_inference_steps=5)
        
        arr1 = np.array(result1)
        arr2 = np.array(result2)
        np.testing.assert_array_equal(arr1, arr2)
```

---

## 5. Training Tests

### 5.1 Training Smoke Test

Run before any full training to detect bugs early:

```python
# tests/test_training.py  (requires GPU)
class TestTrainingLoop:
    
    def test_loss_is_scalar(self, mini_batch, model_components):
        loss = compute_training_loss(mini_batch, **model_components)
        assert loss.shape == torch.Size([])
    
    def test_loss_is_finite(self, mini_batch, model_components):
        loss = compute_training_loss(mini_batch, **model_components)
        assert torch.isfinite(loss)
    
    def test_loss_decreases_on_single_batch(self, mini_batch, model_components):
        """Most critical test: model must be able to overfit a single batch."""
        optimizer = torch.optim.AdamW(
            get_trainable_params(model_components), lr=1e-4
        )
        
        losses = []
        for _ in range(100):
            loss = compute_training_loss(mini_batch, **model_components)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        
        # Loss must decrease by at least 50% from start to end
        assert losses[-1] < losses[0] * 0.5, \
            f"Loss did not decrease: {losses[0]:.4f} → {losses[-1]:.4f}"
    
    def test_gradients_flow_to_unet(self, mini_batch, model_components):
        loss = compute_training_loss(mini_batch, **model_components)
        loss.backward()
        
        unet = model_components["unet"]
        grad_norms = [p.grad.norm().item() for p in unet.parameters() if p.grad is not None]
        
        assert len(grad_norms) > 0, "No gradients reached UNet"
        assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms), "NaN gradients"
    
    def test_frozen_components_have_no_gradients(self, mini_batch, model_components):
        loss = compute_training_loss(mini_batch, **model_components)
        loss.backward()
        
        vae = model_components["vae"]
        for p in vae.parameters():
            assert p.grad is None, "VAE should be frozen — no gradients expected"
```

---

## 6. Evaluation Protocol

### 6.1 Quantitative Metrics

All metrics are computed on the VITON-HD test set (2,032 image pairs):

```python
# evaluation/evaluate.py
from skimage.metrics import structural_similarity as ssim
import lpips
from pytorch_fid import fid_score

class VTOEvaluator:
    
    def __init__(self, pipeline: OpenVTOPipeline):
        self.pipeline = pipeline
        self.lpips_fn = lpips.LPIPS(net="alex")
    
    def evaluate_dataset(self, test_dataset: VITONHDDataset) -> dict:
        ssim_scores, lpips_scores = [], []
        generated_dir = Path("eval_outputs/generated")
        ground_truth_dir = Path("eval_outputs/ground_truth")
        
        for item in tqdm(test_dataset):
            output = self.pipeline(item["person_image"], item["garment_image"])
            
            output_arr = np.array(output)
            gt_arr = np.array(item["ground_truth"])
            
            # SSIM
            ssim_val = ssim(output_arr, gt_arr, multichannel=True, data_range=255)
            ssim_scores.append(ssim_val)
            
            # LPIPS
            output_t = to_lpips_tensor(output)
            gt_t = to_lpips_tensor(item["ground_truth"])
            lpips_val = self.lpips_fn(output_t, gt_t).item()
            lpips_scores.append(lpips_val)
            
            # Save for FID calculation
            output.save(generated_dir / f"{item['id']}.png")
            item["ground_truth"].save(ground_truth_dir / f"{item['id']}.png")
        
        # FID (requires directories of images)
        fid_val = fid_score.calculate_fid_given_paths(
            [str(generated_dir), str(ground_truth_dir)],
            batch_size=50, device="cuda", dims=2048
        )
        
        return {
            "ssim_mean": np.mean(ssim_scores),
            "ssim_std": np.std(ssim_scores),
            "lpips_mean": np.mean(lpips_scores),
            "lpips_std": np.std(lpips_scores),
            "fid": fid_val,
        }
```

### 6.2 Quality Gate Thresholds

| Metric | Fail | Pass (MVP) | Pass (Release) |
|---|---|---|---|
| SSIM (mean) | < 0.75 | ≥ 0.80 | ≥ 0.83 |
| LPIPS (mean) | > 0.15 | ≤ 0.10 | ≤ 0.08 |
| FID | > 20.0 | ≤ 15.0 | ≤ 12.0 |

A model that fails any metric at the "Pass (MVP)" threshold must not be released.

### 6.3 Qualitative Evaluation Checklist

For each of 50 randomly sampled test pairs, manually score (1–5):

- **Garment fidelity**: Does the output garment match the input garment? (color, pattern, type)
- **Body preservation**: Is the person's face, skin, and non-garment areas preserved?
- **Edge quality**: Are garment-skin boundaries clean and realistic?
- **Wrinkle realism**: Do fabric folds and wrinkles look physically plausible?
- **Background preservation**: Is the original background unchanged?

A mean score below 3.0 on any category is a release blocker.

---

## 7. Regression Testing

Before every tagged release, run the regression suite:

```bash
python evaluation/regression_test.py \
  --new_checkpoint checkpoints/v1.0 \
  --baseline_checkpoint checkpoints/last_release \
  --test_set data/vitonhd/test \
  --threshold_ssim_delta -0.02 \  # New model must not be > 0.02 SSIM worse
  --threshold_lpips_delta 0.02    # New model must not be > 0.02 LPIPS worse
```

If the new checkpoint regresses beyond these thresholds, the release is blocked.

---

## 8. Running the Full Test Suite

```bash
# Unit and integration tests (no GPU required)
pytest tests/ -v --ignore=tests/test_training.py -k "not gpu"

# Training tests (requires GPU)
pytest tests/test_training.py -v --gpu

# Full evaluation (requires trained model + dataset)
python evaluation/evaluate.py \
  --model_path checkpoints/final \
  --test_data data/vitonhd/test \
  --output_dir evaluation_results/

# Generate evaluation report
python evaluation/generate_report.py \
  --results_dir evaluation_results/ \
  --output evaluation_report.pdf
```
