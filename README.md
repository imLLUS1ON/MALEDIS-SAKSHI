![MALEDIS — Evidence with context](docs/assets/readme-cover.svg)

# MALEDIS

**A disaster post needs more than a label.** Its image may have appeared earlier; its caption may be misleading; a polished report sentence may lack support. MALEDIS brings the prediction, dated image history, model explanation, and cited report checks into one local fieldroom so a person can inspect the evidence.

![The MALEDIS fieldroom showing a claim that passed and one that was stopped](docs/assets/fieldroom-briefing.jpg)

*A saved Maria report window: one cited claim passed the automatic checks; an unsupported number claim was stopped.*

## Run the fieldroom

On the **prepared research laptop**, from this repository's root:

**Linux / macOS (bash):**
```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/maledis-app --port 8501
```

**Windows (PowerShell):**
```powershell
$env:HF_HUB_OFFLINE="1"; $env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"; $env:OPENBLAS_NUM_THREADS="2"
.venv\Scripts\maledis-app --port 8501
```

Open **http://127.0.0.1:8501**. Keep the terminal open; press **Ctrl+C** to stop. The first live prediction loads cached weights and may take longer. Use `--port 8502` if the port is occupied. The fieldroom is the primary app; `.venv/bin/maledis-streamlit` (Windows: `.venv\Scripts\maledis-streamlit`) remains a functional fallback. See the [dashboard & demo guide](docs/DASHBOARD.md) for the four-scene **Present** briefing and five workspaces.

The prepared laptop has research data, trained checkpoints, and model caches that are intentionally absent from Git. A fresh clone needs the setup described [below](#reproduce-from-a-fresh-clone).

## Why MALEDIS? (What's novel vs. typical projects)

Most crisis social-media projects stop at training a classifier to report *what a post says*. The multimodal classifier backbone here (`BERTweet-base` + frozen `CLIP ViT-B/16` + cross-attention) is **standard, not claimed as novel**. MALEDIS's two core contributions are:

1. **Date-aware temporal provenance checking** — a dated-event decision rule over two-tier visual retrieval (pHash + CLIP) that separates *recycled* imagery from earlier disasters, same-event reposts, concurrent cross-event sharing, and shared templates (forecast maps, logos). Posts flagged as recycled or template matches are blocked from supporting report claims.
2. **Machine-verified situation reports (sitreps)** — every LLM-generated sentence must pass five automatic gates (citation, provenance, DeBERTa NLI entailment, label consistency, and code-verified numbers). Rejected sentences remain visible rather than being silently dropped.

Supporting engineering includes a unified leakage-free split across CrisisMMD and CIB, hierarchical gating (zero label contradictions), calibrated abstention for human review, and faithfulness-audited explanations.

## What it does

```mermaid
flowchart LR
    P["Disaster Post (Text + Image)"] --> C["Multimodal Classifier (BERTweet + CLIP)"]
    P --> PR["Temporal Provenance (pHash + CLIP + Event Dates)"]
    C --> X["On-Demand XAI (Integrated Gradients + Grad-CAM)"]
    C --> A["Event-Window Aggregation (MiniLM Clustering)"]
    PR -->|"Blocks recycled/template posts"| A
    X -->|"Evidence packets"| G["LLM Sitrep Writer (Qwen2.5-7B)"]
    A --> G
    G --> V["5 Verifier Gates (Citations, Provenance, NLI, Labels, Numbers)"]
    V -->|"Accepted + Rejected visible"| UI["Local Fieldroom UI"]
```

| Step | What you see |
| :--- | :--- |
| **Classify** | Four decisions for an English crisis post: informativeness, humanitarian category, visible damage severity, and disaster type. Uncertain outputs can be withheld for review. |
| **Trace the image** | A visual match against a dated local archive. Event context and post time let the system distinguish an earlier indexed appearance from a same-event repost. |
| **Explain** | Word attribution and an image focus map for one selected prediction, computed on request. |
| **Build a report** | Saved event-window summaries with cited claims, five automatic checks, and rejected sentences still visible. |

**Investigate** handles a new text-and-image input. **Present** tells one saved historical case. **Event replay**, **Situation report**, **Review**, and **Results** open the underlying evidence. The classifier and image lookup can run live on the laptop; historical replays, report generation outputs, and research charts are prepared artifacts.

## Try a post

Open **Investigate**, enter English crisis-post text and/or upload a JPEG, PNG, or WebP image, then click **Analyze post**. The four model decisions, review state, and local image-history result appear together. Choose a decision under **What moved the decision** to compute its explanation. For an arbitrary upload, a missing archive match says nothing about whether the image appeared elsewhere online.

## What the evidence says

The classifier was trained and evaluated over **three independent seeds** (`0, 1, 2`) on Kaggle Tesla T4 GPUs using the unified leakage-free split. Scores below are mean macro-F1 ± sample SD on each task's **own official test set**, not one combined accuracy:

| Task | Test rows | Macro-F1, mean ± SD |
| :--- | ---: | ---: |
| Informativeness | 1,534 | **0.918 ± 0.008** |
| Humanitarian | 955 | **0.824 ± 0.004** |
| Disaster type | 3,213 | **0.854 ± 0.001** |
| Damage severity (DMD) | 1,138 | **0.432 ± 0.006** |

Damage severity is the weak head (DMD: **0.432 ± 0.006**; gold-gated CrisisMMD, 529 rows: **0.546 ± 0.014**) and should not drive an unattended decision. Hierarchical contradiction rate was **0.0** across all three seeds, and calibrated abstention retained **90.8–93.2%** of humanitarian test posts. The [three-seed report](reports/results/classifier_three_seed.md) gives the selectors and full breakdown.

The [provenance benchmark](reports/provenance/benchmark.md) measured **0.606 precision / 0.694 recall** on 432 transformed, closed-world cases; screenshot recall was only **0.069**. If the source image is absent from the archive, “no match” cannot establish novelty. The [generation study](reports/generation/caption_comparison.md) compared 53 saved windows: captioned outputs passed automatic checks at **0.895**, versus **0.910** without captions. Those rates are **not human-rated factual accuracy**.

MALEDIS is a **minor-project research prototype**, not an emergency alert service. Independent human provenance and claim review, NLI threshold calibration, and full local LLM acceptance remain open. The [build log](docs/BUILD_LOG.md) records the work and its limits.

## Models, data and compute

### Models

| Component | Model | Role |
| :--- | :--- | :--- |
| Text encoder | `vinai/bertweet-base` (pinned revision) | Fine-tuned tweet text backbone |
| Image encoder | `openai/clip-vit-base-patch16` | Frozen visual backbone; features pre-computed and cached |
| Fusion classifier | 2-layer cross-attention (`d_model=512`, 8 heads) + modality gate + 4 task heads | Multi-task multimodal classification with focal loss, temperature scaling, and abstention |
| Image provenance | Perceptual hash (pHash) + CLIP nearest-neighbour search | Two-tier visual retrieval paired with MALEDIS's dated-event (temporal) decision rule |
| Explanations | Integrated Gradients (text) + Grad-CAM (image) | On-demand word and image region attributions |
| Post clustering | `sentence-transformers/all-MiniLM-L6-v2` | Clustering posts during event-window aggregation |
| Report writer (LLM) | Qwen2.5-7B-Instruct (`qwen2.5:7b-instruct` via Ollama locally; `Qwen/Qwen2.5-7B-Instruct` on hosted runs) | Situation-report generation from evidence packets |
| Optional image captions | `Qwen/Qwen2.5-VL-7B-Instruct` (requires CUDA GPU) | On-demand image captions stored in the caption cache |
| Claim checking (NLI) | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | Entailment verification gate on generated report sentences |

### Datasets

The unified leakage-free split contains **35,685 rows**: **19,896 train / 5,720 dev / 10,069 test**.

| Dataset | Rows | Used for |
| :--- | ---: | :--- |
| CrisisMMD v2.0 (original agreed + all splits) | 18,083 | Informativeness, humanitarian category, and damage severity |
| Crisis Image Benchmark — AIDR-DT | 11,723 | Disaster type |
| Crisis Image Benchmark — DMD | 5,879 | Damage severity |
| HumAID (`QCRI/HumAID-events`) | Text-only | Text-robustness evaluation only (never trained on) |

### Compute

| Item | Value |
| :--- | :--- |
| Training environment | Private Kaggle notebooks ([`notebooks/train_classifier_kaggle.ipynb`](notebooks/train_classifier_kaggle.ipynb)); workflow in [GPU training](docs/GPU_TRAINING.md) |
| Accelerator | NVIDIA Tesla T4 16 GB (1 GPU used per run; fp16 mixed precision with GradScaler) |
| Training runs (`seeds 0, 1, 2`) | Effective batch 32 (`configs/classifier/full.yaml`); 11.2–18.7 min per seed (best epochs 4/7, 7/10, 3/6); peak 2.84 GiB GPU memory |
| Inference | Live classification and provenance lookup run on a laptop CPU |

## Reproduce from a fresh clone

Python **3.10+** is required. Source datasets, pretrained weights, trained checkpoints, and private report artifacts are not redistributed here.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,ml,xai,aggregate,app]"
maledis-data download-hf # CrisisMMD and HumAID from the pinned QCRI Hugging Face exports
maledis-data prepare     # manifests, features, deduplication, splits
pytest -q
```

The Hugging Face CrisisMMD export provides one task label per image, not the original
separate text/image annotations and agreed-label files. When these exports are used,
the manifest records their task labels and split assignments directly; results are
not comparable to runs made with the original agreed-label files. The HumAID export
uses the same 11 event-wise set-1 events. The Crisis Image Benchmark (CIB) has no
verified Hugging Face mirror, so CIB data remains unavailable when its Dataverse
source returns 403.

The code and standard tests run from a fresh clone; reproducing the full dashboard requires the omitted research artifacts and cached weights. Training is practical on a GPU. See [GPU training](docs/GPU_TRAINING.md), [explanations](docs/EXPLAINABILITY.md), and [generation](docs/GENERATION.md) for the full workflow.

<details>
<summary><strong>Core research commands</strong></summary>

```bash
maledis-model train --config configs/classifier/full.yaml --seed 0
maledis-model evaluate --run runs/classifier/your-run-id
maledis-model report --run runs/classifier/your-run-id
maledis-provenance build-index
maledis-provenance replay --event all
maledis-provenance benchmark --config configs/provenance/benchmark.yaml
```

Research methods and acceptance criteria are in the [design specification](MALEDIS_design_spec_v2.md).

</details>

## Team setup & live demo handoff

Trained weights, raw datasets, and local demo folders are intentionally git-ignored (`/runs/`, `/data/`, `/weights_drop/`, `/disaster_examples/`). To set up a teammate's laptop for live demonstrations **without retraining on Kaggle**, use the two-path setup CLI (`maledis-setup` or standalone `python scripts/setup_maledis.py`).

### 1. On the trained laptop — export the fast demo pack (~656 MB)

Package the frozen Seed 0 checkpoint plus lightweight retrieval embeddings, provenance replays, and verified sitreps (zero raw images; excludes the 2.6 GB training token cache):

```bash
maledis-setup export-handoff --output weights_drop
# Or without installing the entry point:
python scripts/setup_maledis.py export-handoff --output weights_drop
```

Share the generated `weights_drop/` folder privately with your teammate (USB drive or private Drive/LAN). Every file is SHA256-checksummed in `weights_drop/handoff_manifest.json`.

### 2. On the teammate's laptop — clone, drop `weights_drop/`, and run the wizard

1. Clone the repository and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
   python -m pip install -e ".[dev,ml,xai,aggregate,app]"
   ```
2. Copy the shared `weights_drop/` folder into the repository root.
3. Run the interactive two-path setup wizard:
   ```bash
   maledis-setup
   # Or: python scripts/setup_maledis.py
   ```
   - **Dataset check:** Verifies/downloads CrisisMMD, HumAID, and CIB (automatically using the Internet Archive Wayback Machine fallback for the original CrisisMMD agreed + all split archives if `crisisnlp.qcri.org` is unreachable).
   - **Path 1 (`maledis-setup prepare-kaggle`):** Runs full data preparation + CLIP cache + strict preflight (`1,534 / 955 / 529 / 1,138 / 3,213`) and builds a ZIP64 bundle ready for Kaggle T4 training.
   - **Path 2 (`maledis-setup install-demo`):** Verifies every SHA256 checksum in `weights_drop/`, restores the frozen classifier and fast demo pack, rebuilds local manifests, pre-warms pinned BERTweet & CLIP caches for offline use, and automatically generates **`disaster_examples/`** (7 sanitized live-demo folders + `DEMO_GUIDE.md`).
4. Launch the web app offline (`http://127.0.0.1:8501`) and import any folder from `disaster_examples/` into **Check a Post**:
   ```powershell
   $env:HF_HUB_OFFLINE="1"; .venv\Scripts\maledis-app --port 8501
   ```

## Glossary

| Term | Plain-language meaning |
| :--- | :--- |
| **Macro-F1** | Unweighted average F1 score across every class, so rare classes count as much as common ones. |
| **Unified leakage-free split** | A single train/dev/test assignment that keeps identical tweets and near-duplicate images in the same split across all tasks and datasets. |
| **Provenance** | Visual-history check using image matching plus disaster dates to tell an older recycled photo apart from a fresh or same-event repost. |
| **Abstention** | Withholding an uncertain prediction and routing the post to the human review queue instead of reporting it automatically. |
| **Sitrep** | Situation report — a short, cited summary of an event time window generated from evidence packets. |
| **NLI entailment** | Natural Language Inference check verifying whether a generated report sentence is logically supported by its cited evidence. |

## Project references

| Open | For |
| :--- | :--- |
| [Dashboard & demo guide](docs/DASHBOARD.md) | Four-scene **Present** briefing, five workspaces, and walkthrough details. |
| [Design specification](MALEDIS_design_spec_v2.md) | Research protocol, schemas, and acceptance criteria. |
| [Local sitrep setup](docs/LOCAL_SITREP.md) | Generate a real single-window report for the local website. |
| [Source code](src/maledis/) · [tests](tests/) · [reports](reports/) | Implementation and evidence. |

The data sources are [CrisisMMD v2.0](https://crisisnlp.qcri.org/crisismmd), [Crisis Image Benchmark](https://doi.org/10.7910/DVN/QXT5QL) (including DMD), and [HumAID](https://crisisnlp.qcri.org/humaid_dataset). They are used under their providers' research terms; review those terms before redistributing derived data.
