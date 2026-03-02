# Storage Requirements Document
## Open-Source VTO Model — Block, File, and Object Storage Specification with Cost Quotations

**Version:** 1.0  
**Date:** February 2026  
**Pricing Reference:** All quotes sourced from provider pricing pages and verified third-party analyses as of Q1 2026. Prices are subject to change — always verify on the provider's current pricing page before provisioning.

---

## 1. Storage Architecture Overview

The VTO training project requires three distinct storage tiers, each serving a specific role. Understanding which tier to use for which data is the single most impactful cost decision you can make — the difference between the cheapest and most expensive options for the same 300 GB of data is over $55/month.

```
┌──────────────────────────────────────────────────────────────────────────┐
│                       STORAGE TIERS OVERVIEW                              │
├──────────────────┬───────────────────────────┬───────────────────────────┤
│  TIER 1          │  TIER 2                   │  TIER 3                   │
│  Block Storage   │  Object Storage           │  Model Distribution       │
│  (Training Node) │  (Cloud Backup)           │  (Hugging Face Hub)       │
├──────────────────┼───────────────────────────┼───────────────────────────┤
│  NVMe SSD        │  S3 / GCS / R2            │  HF Hub Git LFS           │
│  attached to GPU │  Persistent, cold         │  Free, managed            │
│  instance        │  backup & archive         │  by HuggingFace           │
├──────────────────┼───────────────────────────┼───────────────────────────┤
│  300 GB          │  300 GB                   │  ~12 GB                   │
│  $15–$60/month   │  $1.20–$4.80/month        │  Free                     │
│  (varies by      │  (S3-IA / GCS Nearline)   │                           │
│  provider)       │                           │                           │
└──────────────────┴───────────────────────────┴───────────────────────────┘
```

---

## 2. Tier 1: Block Storage — Training Node Persistent Volume

This is the most critical storage component. It is directly attached to the GPU training instance and must deliver high random-read IOPS to keep DataLoader workers fed. All training data, preprocessed datasets, pretrained model weights, and checkpoints live here.

### 2.1 Capacity Breakdown

| Data Category | Size | Access Pattern | Priority |
|---|---|---|---|
| VITON-HD (preprocessed, all modalities) | 23 GB | High-frequency random read | Critical |
| DressCode (preprocessed, all modalities) | 78 GB | High-frequency random read | v2.0 only |
| Pretrained model weights (all components) | 10 GB | Read-once at startup | Critical |
| Conda environment + installed packages | 15 GB | Read at startup | Critical |
| Training checkpoints (10 saves × 5 GB avg) | 50 GB | Write-once, read-rarely | Critical |
| EMA checkpoints (saved alongside regular) | 25 GB | Write-once, read-rarely | Critical |
| Evaluation outputs + generated images | 10 GB | Write, read for review | Important |
| W&B local cache + logs | 5 GB | Write-frequent | Normal |
| Synthetic data cache (if used) | 20 GB | Read-moderate | Optional |
| Working buffer / temp files | 15 GB | High churn | Important |
| **Total — MVP (VITON-HD only)** | **~173 GB** | | |
| **Total — v2.0 (+ DressCode)** | **~251 GB** | | |
| **Recommended provisioned size** | **300 GB** | | |

**Why 300 GB when total is ~250 GB?** File systems degrade in performance above 80–85% capacity. Keeping 50 GB headroom (17%) ensures consistent NVMe throughput throughout training.

### 2.2 Block Storage Pricing by Provider

#### Lambda Labs — Persistent Filesystem

Lambda Labs persistent storage costs **$0.20/GB/month** with no ingress or egress charges associated with their storage solution.

| Volume Size | Monthly Cost | Notes |
|---|---|---|
| 200 GB | $40.00/month | MVP-only footprint |
| 300 GB | **$60.00/month** | **Recommended provisioned size** |
| 500 GB | $100.00/month | If including DressCode + extra buffer |

- **No transfer fees** between Lambda instances and their filesystem.
- Filesystem persists across instance terminations — data survives even if you stop paying for GPU compute.
- Maximum capacity: 8 EB per filesystem (effectively unlimited).
- **Verdict:** Most expensive block storage option. Offset by Lambda's reliable GPU availability and no hidden transfer costs.

#### RunPod — Network Volumes

RunPod persistent storage volumes cost **$0.05/GB/month**. A separate source from August 2025 quotes **$0.07/GB/month** for RunPod network volumes under 1TB with no data transfer fees.

| Volume Size | Monthly Cost (at $0.07/GB) | Monthly Cost (at $0.05/GB) |
|---|---|---|
| 200 GB | $14.00/month | $10.00/month |
| 300 GB | **$21.00/month** | **$15.00/month** |
| 500 GB | $35.00/month | $25.00/month |

- **Pricing uncertainty:** Verify current rate directly on RunPod's pricing page before provisioning, as network volume pricing has changed.
- No data transfer fees between pods and volumes.
- Volume persists independently of the pod — you continue paying for storage even when the pod is stopped.
- Community Cloud vs Secure Cloud: same volume pricing, different GPU SLAs.
- **Verdict:** Cheapest block storage option. At $0.05–0.07/GB, a 300 GB volume costs $15–21/month vs $60/month on Lambda.

#### Vast.ai — Instance Storage

Vast.ai operates a marketplace model. Storage is typically provisioned as local disk attached to the rented instance — pricing varies by host.

- Local instance storage is usually included in the rental price at ~$0.10–0.30/GB/month implied cost.
- **No formal persistent volume product** — data on a Vast.ai instance is at risk if the instance is terminated by the host.
- **Recommendation:** Do NOT use Vast.ai as your sole storage tier. Always sync checkpoints to object storage (Tier 2) in real-time during Vast.ai training runs.

#### Comparative Summary — Block Storage

| Provider | Price/GB/month | 300 GB/month | No Transfer Fees | Persistence |
|---|---|---|---|---|
| Lambda Labs | $0.20 | **$60.00** | ✅ Yes | ✅ Fully persistent |
| RunPod | $0.05–$0.07 | **$15–$21** | ✅ Yes | ✅ Persists when pod stopped |
| Vast.ai | Variable (~$0.10–0.30 implied) | ~$30–90 | ⚠️ Varies | ❌ Not guaranteed |
| AWS EBS (gp3, us-east-1) | $0.08 | $24.00 | ❌ Separate charges | ✅ Fully persistent |

---

## 3. Tier 2: Object Storage — Persistent Backup & Archive

Object storage is your safety net. Every preprocessed dataset and every checkpoint that gets saved to block storage should also sync to object storage within minutes. Cloud GPU instances can be terminated, volumes can be accidentally deleted, and billing issues can cause data loss. Object storage is where your irreplaceable data lives permanently at a fraction of the cost of block storage.

### 3.1 What Goes in Object Storage

| Data | Size | Access Frequency | Recommended Class |
|---|---|---|---|
| VITON-HD preprocessed dataset | 23 GB | Once per training run | S3 Standard-IA / GCS Nearline |
| DressCode preprocessed dataset | 78 GB | Once per training run | S3 Standard-IA / GCS Nearline |
| All pretrained model weights | 10 GB | Once per training run | S3 Standard-IA / GCS Nearline |
| Training checkpoints (all runs) | 50–150 GB | Rarely (emergency recovery) | S3 Standard-IA / GCS Nearline |
| Final release model weights (backup) | 12 GB | Rarely | S3 Standard-IA / GCS Nearline |
| Evaluation results + comparison grids | 5 GB | Occasional review | S3 Standard / GCS Standard |
| Training logs + W&B exports | 2 GB | Occasional review | S3 Standard / GCS Standard |
| **Total (MVP phase)** | **~125 GB** | | |
| **Total (full project, all runs)** | **~280 GB** | | |

### 3.2 AWS S3 Pricing

AWS S3 Standard costs **$0.023/GB/month** for the first 50TB per month. S3 Standard-IA (Infrequent Access) costs **$0.0125/GB/month**.

S3 Glacier Instant Retrieval offers archive storage with millisecond retrieval requirements, starting at **$0.004/GB/month**.

S3 Glacier Deep Archive is the cheapest tier, starting at approximately **$0.00099/GB/month**.

Data transfer out to the internet is free for the first 100GB/month, then **$0.09/GB** for the next 9.9TB, **$0.085/GB** for the next 40TB.

#### AWS S3 Cost Calculation for VTO Project

| Storage Class | Use Case | Size | Rate | Monthly Cost |
|---|---|---|---|---|
| S3 Standard-IA | Datasets + weights + checkpoints | 280 GB | $0.0125/GB | **$3.50/month** |
| S3 Standard | Active logs + eval outputs | 7 GB | $0.023/GB | **$0.16/month** |
| **Total storage** | | **287 GB** | | **$3.66/month** |

**Additional S3 charges to budget for:**

| Charge | Rate | Estimated Monthly Usage | Monthly Cost |
|---|---|---|---|
| PUT requests (checkpoint syncs) | $0.005 per 1,000 | ~5,000 PUTs (10 checkpoints × ~500 files) | $0.025 |
| GET requests (dataset download to new instance) | $0.0004 per 1,000 | ~100,000 GETs per training run start | $0.04 |
| Data retrieval fee (Standard-IA) | $0.01/GB | ~100 GB downloaded when starting new instance | $1.00 |
| Egress to internet (beyond 100 GB free) | $0.09/GB | ~0 GB (transfer stays within AWS regions) | $0.00 |
| **Total additional** | | | **~$1.07/month** |

**Total AWS S3 estimated monthly cost for VTO project: ~$4.73/month**

#### AWS S3 Storage Class Selection Guide

| Your Data | Recommended Class | Reasoning |
|---|---|---|
| Preprocessed datasets (VITON-HD, DressCode) | **Standard-IA** | Downloaded ~once per training run start; $0.0125 vs $0.023 saves 46% |
| Pretrained weights (SD1.5, CLIP, etc.) | **Standard-IA** | Downloaded once per new instance; infrequent but needed quickly |
| Training checkpoints | **Standard-IA** | Emergency recovery only; rare access justifies IA pricing |
| Final model weights (release backup) | **Standard-IA** | Long-term safety copy; accessed only if HF Hub has issues |
| Active evaluation outputs | **Standard** | Reviewed frequently during training; no retrieval fee |
| Old checkpoints (>90 days) | **Glacier Instant Retrieval** | Rarely needed after a model is released; $0.004/GB saves 68% vs IA |

---

### 3.3 Google Cloud Storage (GCS) Pricing

GCS Nearline storage rates start at **$0.010/GB/month** in the United States for single-region, rising to $0.011/GB/month for dual-regions or $0.015/GB/month for multi-regions. GCS Coldline storage rates start at **$0.004/GB/month** in the United States for single-region, $0.0044/GB/month for dual-regions, and $0.007/GB/month for multi-regions.

GCS Archive storage is the most cost-effective long-term solution, with rates at **$0.0012/GB/month** for a single region in North America.

Retrieval fees apply when reading data from GCS cold tiers: Nearline **$0.01/GB**, Coldline **$0.02/GB**, Archive **$0.05/GB**. These are in addition to any network charges.

#### GCS Cost Calculation for VTO Project

| Storage Class | Use Case | Size | Rate | Monthly Cost |
|---|---|---|---|---|
| GCS Nearline (us-east1) | Datasets + weights + checkpoints | 280 GB | $0.010/GB | **$2.80/month** |
| GCS Standard | Active logs + eval outputs | 7 GB | $0.020/GB | **$0.14/month** |
| **Total storage** | | **287 GB** | | **$2.94/month** |

**Data retrieval fee when starting a new training run (downloading ~100 GB):** 100 GB × $0.01/GB = **$1.00** (one-time per new instance)

**Total GCS estimated monthly cost: ~$3.94/month** (excluding one-time retrieval fees)

---

### 3.4 Cloudflare R2 — Zero Egress Alternative

Cloudflare R2 is worth considering specifically because it charges **no egress fees** — the most expensive hidden cost on S3 and GCS.

| Property | Detail |
|---|---|
| Storage rate | $0.015/GB/month (first 10GB free) |
| Egress to internet | **$0.00 (completely free)** |
| Class A operations (PUT, POST) | $4.50 per million |
| Class B operations (GET) | $0.36 per million |
| S3-compatible API | ✅ Yes — works with `boto3` |

#### R2 Cost Calculation for VTO Project

| Item | Cost |
|---|---|
| 287 GB storage | $4.31/month |
| Egress (downloading dataset to new instance) | **$0.00** |
| PUT requests (checkpoint sync) | ~$0.02/month |
| **Total** | **~$4.33/month** |

**When to choose R2 over S3/GCS:** If you anticipate downloading your datasets frequently (multiple training runs per month across different instances), R2's zero egress eliminates the $0.09/GB S3 egress fee. For a one-time 100 GB download: S3 charges $9.00 in egress; R2 charges $0.00.

---

### 3.5 Object Storage Provider Comparison

| Provider | Storage/GB/month | Egress fee | Retrieval fee | 287GB/month total | Best for |
|---|---|---|---|---|---|
| AWS S3 Standard-IA | $0.0125 | $0.09/GB | $0.01/GB | ~$4.73 | AWS-native training |
| GCS Nearline | $0.010 | $0.12/GB (first TB) | $0.01/GB | ~$3.94 | GCP-native training |
| Cloudflare R2 | $0.015 | **$0.00** | $0.00 | ~$4.33 | Multi-cloud / frequent downloads |
| Backblaze B2 | $0.006 | $0.01/GB | $0.00 | ~$1.72 + transfer | Budget-first, less enterprise |

**Recommended: GCS Nearline** if training on Lambda/RunPod in US regions (lowest per-GB storage cost). **R2** if you anticipate re-downloading datasets frequently across different training runs.

---

## 4. Tier 3: Model Distribution — Hugging Face Hub

The final released model weights do not require any storage provisioning on your part.

| Property | Detail |
|---|---|
| Cost | **Free** for public models |
| Storage limit | No hard limit for public models |
| File format | safetensors (required for LFS) |
| Estimated model size (v1.0) | ~8 GB |
| Estimated model size (v1.1 + GarmentNet) | ~12 GB |
| Version control | Git-based with LFS |
| CDN | Global CDN included |
| Download bandwidth | No charge to you or to users |

The only HuggingFace cost that could arise is for private models or for running a paid inference endpoint. For a fully public open-source release, HuggingFace Hub storage is entirely free.

---

## 5. File Storage (NFS/Shared) — When You Need It

Shared file storage (NFS or equivalent) is only needed for **multi-node training** where two or more separate machines must read the same dataset simultaneously. For the MVP (single-node, 4× GPU), this is unnecessary.

### 5.1 When Multi-Node Becomes Relevant

The v1.5 SDXL scale-up may require 2 nodes of 4× A100 each (8 GPUs total). At that point, both nodes need simultaneous access to the same preprocessed dataset.

**Options for multi-node shared dataset access:**

| Option | Cost | Setup Complexity | Performance |
|---|---|---|---|
| Copy dataset to each node's local disk | Pay for 2× block storage | Low | Best (local NVMe) |
| AWS EFS (Elastic File System) | $0.30/GB/month | Low | Medium (network-limited) |
| AWS FSx for Lustre (SSD, scratch) | $0.14/GB/month | Medium | High (parallel filesystem) |
| GCP Filestore (Basic HDD) | $0.20/GB/month | Low | Medium |
| GCP Filestore (High Scale SSD) | $0.60/GB/month | Medium | High |
| Self-managed NFS on a VM | ~$0.04–0.10/GB/month (VM disk cost) | High | Medium |

**Recommendation for v1.5 multi-node:** Copy the dataset to each node's block storage at the start of the job. At 100 GB of dataset transferred between two nodes: $9 in S3 egress once, vs $0.14–0.30/GB/month forever for shared file storage. The copy-per-node approach wins economically for training jobs.

---

## 6. Checkpoint Sync Automation

Every training checkpoint that is saved locally must be immediately synced to object storage. This single script addition protects against total data loss from instance termination.

```python
# training/checkpoint_sync.py
import subprocess
import os

def sync_checkpoint_to_s3(local_checkpoint_dir: str, s3_bucket: str, run_name: str):
    """
    Sync a training checkpoint to S3 immediately after saving.
    Uses AWS CLI's sync command — only transfers changed/new files.
    """
    s3_path = f"s3://{s3_bucket}/checkpoints/{run_name}/"
    
    result = subprocess.run([
        "aws", "s3", "sync",
        local_checkpoint_dir,
        s3_path,
        "--storage-class", "STANDARD_IA",   # $0.0125/GB vs $0.023/GB
        "--no-progress",
        "--quiet",
    ], capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"Checkpoint synced to {s3_path}")
    else:
        print(f"WARNING: S3 sync failed: {result.stderr}")
        # Don't raise — let training continue even if sync fails

# In your training loop:
if global_step % checkpointing_steps == 0:
    save_checkpoint(unet, global_step, output_dir)
    sync_checkpoint_to_s3(
        local_checkpoint_dir=f"{output_dir}/checkpoint-{global_step}",
        s3_bucket="your-vto-backup-bucket",
        run_name=wandb_run_name,
    )
```

**For GCS:**
```bash
# One-liner equivalent using gsutil
gsutil -m rsync -r checkpoints/checkpoint-50000 gs://your-bucket/checkpoints/run-01/step-50000/
```

---

## 7. S3 Lifecycle Policy — Automatic Cost Optimization

Apply this lifecycle policy to your S3 bucket to automatically move old checkpoints to cheaper storage tiers as they age:

```json
{
  "Rules": [
    {
      "ID": "MoveCheckpointsToGlacier",
      "Filter": { "Prefix": "checkpoints/" },
      "Status": "Enabled",
      "Transitions": [
        {
          "Days": 90,
          "StorageClass": "GLACIER_IR"
        }
      ],
      "NoncurrentVersionTransitions": [
        {
          "NoncurrentDays": 30,
          "StorageClass": "GLACIER_IR"
        }
      ]
    },
    {
      "ID": "DeleteOldIntermediateCheckpoints",
      "Filter": { "Prefix": "checkpoints/intermediate/" },
      "Status": "Enabled",
      "Expiration": { "Days": 180 }
    }
  ]
}
```

**Effect:** Checkpoints older than 90 days automatically move from Standard-IA ($0.0125/GB) to Glacier Instant Retrieval ($0.004/GB) — a 68% cost reduction on archival checkpoints.

---

## 8. Total Storage Cost Summary

### 8.1 Monthly Cost by Project Phase

| Phase | Block Storage | Object Storage | Distribution | Monthly Total |
|---|---|---|---|---|
| Development (local, no cloud) | $0 (local SSD) | $0–2 (small) | Free | **~$0–2** |
| MVP Training — Lambda Labs | $60 (300 GB) | $4 (S3-IA) | Free | **~$64/month** |
| MVP Training — RunPod | $21 (300 GB) | $4 (S3-IA) | Free | **~$25/month** |
| Extended Training — Lambda Labs | $60 (300 GB) | $5 (more checkpoints) | Free | **~$65/month** |
| Extended Training — RunPod | $21 (300 GB) | $5 (more checkpoints) | Free | **~$26/month** |
| Post-release (model distributed) | $0 (no training) | $2 (archive only) | Free | **~$2/month** |

### 8.2 One-Time Setup Costs

| Item | Cost | Notes |
|---|---|---|
| Dataset download to object storage (100 GB upload) | **$0.00** | S3/GCS inbound is free |
| Dataset download to first training instance (100 GB) | **$1.00** | S3-IA retrieval fee ($0.01/GB) |
| Pretrained weights download to instance (10 GB) | **$0.10** | S3-IA retrieval fee |
| Final model upload to HF Hub (12 GB) | **$0.00** | HF Hub is free |
| **One-time total** | **~$1.10** | |

### 8.3 Full Project Storage Budget (6 months)

| Scenario | Block Storage | Object Storage | Total 6 months |
|---|---|---|---|
| All training on Lambda Labs | 6 × $60 = $360 | 6 × $5 = $30 | **~$390** |
| All training on RunPod | 6 × $21 = $126 | 6 × $5 = $30 | **~$156** |
| Mixed (Lambda MVP, RunPod extended) | $120 + $105 = $225 | $30 | **~$255** |

---

## 9. Provisioning Checklist

Before starting any training run:

- [ ] Cloud GPU instance provisioned with attached persistent volume (300 GB minimum).
- [ ] Object storage bucket created (S3, GCS, or R2) — same region as training instance to avoid egress fees.
- [ ] AWS/GCS credentials configured on training instance.
- [ ] `checkpoint_sync.py` integrated into training loop — tested with a dummy checkpoint.
- [ ] S3 Lifecycle Policy applied to bucket.
- [ ] Dataset synced from object storage to block storage — `verify_dataset.py` passes.
- [ ] Pretrained weights synced from object storage to block storage — all checksums verified.
- [ ] Confirmed: no data exists solely on ephemeral (non-persistent) instance storage.
- [ ] Billing alerts configured on cloud provider ($50/day threshold recommended).
