# SAKSHI — Detailed Technical Architecture & End-to-End Flow

**SAKSHI** (*Situational Awareness through Knowledge Synthesis and Human-Interpretable AI*) is a local, privacy-preserving multimodal disaster-intelligence system for English social-media streams.

Traditional crisis-informatics models only classify **what a post says** (e.g., *"infrastructure damage"*). During real disasters, however, social streams are flooded with noise, reposts, infographics, **photos recycled from older disasters**, and—when LLMs are used to summarize feeds—**hallucinated numbers or unsupported claims**. SAKSHI addresses the full chain:

1. **Classify (WP1):** Predicts 4 disaster tasks from text + image with calibrated probabilities, learned modality weights, and selective abstention when uncertain.
2. **Trace Image Provenance (WP2):** Searches a time-stamped historical crisis archive using two-tier visual retrieval (`pHash` + `CLIP`) to separate genuinely new photos from same-event reposts, template graphics, and **recycled photos from earlier disasters**.
3. **Explain & Package Evidence (WP3):** Computes word-level (Integrated Gradients) and pixel-level (Grad-CAM) attributions and seals everything into schema-validated JSON **Evidence Packets** (stripping raw user handles and URLs).
4. **Aggregate by Time Window (WP4):** Groups tweets within a fixed **UTC time window** (default **24 hours**) of a disaster, filters out recycled/non-informative/abstained posts, clusters similar claims (`MiniLM`), and selects up to **25 high-priority, diverse posts (`P1`–`P25`)**.
5. **Generate & Verify Situation Reports (WP5):** Prompts an LLM (`Qwen2.5-7B-Instruct` via Ollama) to write a cited Situation Report for that time window, then passes **every single sentence through 5 independent verification gates** (including a `DeBERTa-v3-large` NLI entailment model). Failed sentences get one rewrite attempt; any claim that still fails is **kept visible as rejected** rather than hidden.
6. **Inspect in the Local Fieldroom (WP6):** Serves live single-post analysis, chronological event replay, verified sitreps, and a human review queue on `127.0.0.1:8501` with automatic face-blurring and PII sanitization.

---

## 1. End-to-End System Flow

```mermaid
flowchart TD
    subgraph WP0["WP0 · Data & Feature Store (Offline Setup)"]
        RAW["Raw Datasets<br/>CrisisMMD + CIB (AIDR-DT, DMD) + HumAID"] --> PREP["sakshi-data prepare<br/>Harmonise labels · 64-bit pHash · CLIP ViT-B/16 cache"]
        PREP --> SPLIT["Union-Find Deduplication & Leakage-Free Splits<br/>data/processed/manifest.parquet (35,685 rows)"]
    end

    subgraph WP1_2_3["Per-Post Analysis (Single Post or Batch)"]
        POST["Incoming / Archived Post<br/>(Text + Image + Event + UTC Timestamp)"] --> CLF["WP1 · Multimodal Fusion Classifier<br/>BERTweet + Frozen CLIP + 2x Cross-Attn + Gate"]
        POST --> PROV["WP2 · Temporal Image Provenance<br/>Tier 1 pHash (d <= 8) + Tier 2 CLIP (cos >= 0.92)"]
        CLF --> XAI["WP3 · Explainability & Evidence Packet<br/>Integrated Gradients + Grad-CAM + PII Scrubbing"]
        PROV --> XAI
    end

    subgraph WP4_5["Per-Window Synthesis (24h Disaster Window)"]
        XAI --> AGG["WP4 · Windowed Aggregation & Ranking<br/>Exclude recycled/templates/abstained<br/>MiniLM Claim Clustering -> Top 25 Posts (P1..P25)"]
        AGG --> LLM["WP5 · LLM Sitrep Draft<br/>Ollama: qwen2.5:7b-instruct (JSON citations)"]
        LLM --> VER["WP5 · 5-Gate Automated Verifier<br/>G1 Citation · G2 Provenance · G3 DeBERTa NLI<br/>G4 Label Consistency · G5 Exact Numbers"]
        VER -->|"Failed claims (1 retry)"| REW["Round-1 Targeted Rewrite"]
        REW --> VER
        VER --> SITREP["Immutable Window Sitrep JSON<br/>Accepted Claims + Visible Rejected Claims"]
    end

    SPLIT --> CLF
    SPLIT --> PROV
    SITREP --> UI["WP6 · Fieldroom Web UI (127.0.0.1:8501)<br/>Briefing · Investigate · Replay · Sitrep · Review · Results"]
```

---

## 2. Single Post vs. Time Window vs. Whole Disaster (Scope Explained)

A common point of confusion is whether SAKSHI analyzes **one post** or **an entire disaster**. The answer is that different stages operate at **three distinct granularities**:

| Granularity | Where it happens | What it takes as input | What it produces |
| :--- | :--- | :--- | :--- |
| **1. Single Post** | **WP1** Classifier, **WP2** Provenance, **WP3** Explanations, and the **Investigate** tab in the UI ([live.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/app/live.py)) | **1 social-media post** (text, image, or both + optional event & UTC timestamp) | 4 task predictions, confidence/abstention flag, earliest archived image match (`novel`, `recycled`, `duplicate`, etc.), and word/image heatmaps. |
| **2. Single Time Window** *(Sitrep Unit)* | **WP4** Aggregation ([replay.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/aggregate/replay.py)) & **WP5** Sitrep Generation ([sitrep.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/generate/sitrep.py)) | **All posts within one fixed UTC window** of one disaster (default **24 hours**, e.g. `2017-09-20T00:00Z` to `2017-09-21T00:00Z` for Hurricane Maria; configurable to `6`, `12`, `24`, or `48` hours) | **1 Situation Report JSON** containing deterministic system counts across all posts in that window + verified LLM summary sentences citing up to 25 top representative posts (`P1`–`P25`). |
| **3. Whole Recorded Disaster** | **Event Replay** & Multi-Window Sitrep Archive ([workflow.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/generate/workflow.py)) | **All chronological 24h windows** spanning an entire multi-day/multi-week disaster | A **timeline of windowed reports** (`Window 1 / N`, `Window 2 / N`, …). For example, the local demo ([prepare_local_sitrep.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/scripts/prepare_local_sitrep.py)) generates **Window 1** (Day 1) of Hurricane Maria, whereas the full research study generates **53 windows** across Hurricane Harvey, Hurricane Maria, and the Mexico Earthquake. |

> **Why per-window instead of dumping a whole disaster into one LLM prompt?**
> During a real disaster, responders need periodic operational briefings (every 6–24 hours) as conditions evolve, and feeding 4,500+ tweets at once would exceed LLM context budgets and dilute citations. Windowing keeps prompts under **6,000 tokens** and ties every claim to specific, inspectable posts from that exact day.

---

## 3. Datasets & Why SAKSHI Rebuilt the Splits

All dataset statistics on this machine are generated by `sakshi-data prepare` and recorded in [tables.md](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/reports/data/tables.md) and [pipeline.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/data/pipeline.py).

### 3.1 Source Datasets Prepared Locally

1. **CrisisMMD v2.0** (`18,083` images across `16,058` tweets; loaded from raw images + pinned QCRI Hugging Face export `QCRI/CrisisMMD` in [huggingface.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/data/huggingface.py)):
   - Covers **7 major 2017 natural disasters**: *Hurricane Harvey, Hurricane Irma, Hurricane Maria, Mexico Earthquake, California Wildfires, Iraq–Iran Earthquake,* and *Sri Lanka Floods*.
   - Provides tweet text, images, exact UTC `posted_at` timestamps, and task labels for:
     - **Informativeness** (`18,082` labelled): `informative` vs. `not_informative`
     - **Humanitarian Category** (`18,082` labelled; 8 raw classes harmonized into 5 canonical classes in [labels.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/data/labels.py)): `affected_individuals`, `infrastructure_and_utility_damage`, `rescue_volunteering_or_donation_effort`, `other_relevant_information`, `not_humanitarian`
     - **Damage Severity** (`3,526` labelled): `little_or_no_damage`, `mild_damage`, `severe_damage`

2. **Crisis Image Benchmark — CIB (`AIDR-DT` + `DMD`)** (`17,602` images with files):
   - **AIDR-DT (`11,723` images):** Collected across 17 disaster folders including **older pre-2017 disasters** (*Nepal Earthquake 2015, Chennai Flood, Snowstorm Jonas, Italy Earthquake,* etc.) and 2017–2018 events. Crucial for **Disaster Type** labels AND as historical archive ground truth for catching **recycled images**!
   - **DMD — Damage Multimodal Dataset (`5,879` images):** Provides additional **Damage Severity** (`5,878`) and **Disaster Type** labels.
   - Combined CIB labels: `17,511` **Disaster Type** (`earthquake`, `fire`, `flood`, `hurricane`, `landslide`, `not_disaster`, `other_disaster`) and `5,878` **Damage Severity**.

3. **HumAID** (`41,152` text-only tweets across 11 events):
   - Used strictly as an **external out-of-domain text evaluation benchmark** (`261` tweets with normalized text overlapping CrisisMMD are excluded via `data/processed/humaid_exclude.csv` so there is zero test contamination).

### 3.2 Fixing Data Leakage: The Unified Split & LOEO Folds

SAKSHI's data audit ([tables.md](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/reports/data/tables.md)) proved that the official CrisisMMD and CIB splits leak heavily when training a multi-task model:
- **7,703** CrisisMMD images have conflicting official train/dev/test assignments across tasks (**3,704** are `test` for one task and `train` for another!).
- **120** multi-image tweets are split across train/dev/test within the *same* task.
- **2,007** exact or near-duplicate image pairs straddle the official train/test boundary across datasets.

**How SAKSHI fixes it ([splits.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/data/splits.py)):**
1. Computes a **64-bit perceptual hash (`pHash`)** for every image and calibrates the false-collision rate over ~1,000,000 random image pairs, selecting **Hamming distance $\le 8$** (`95.6%` estimated precision; `4,463` near-duplicate pairs).
2. Uses **Union-Find** to merge images belonging to the same `tweet_id`, exact cross-dataset copies, and `pHash <= 8` near-duplicates into **31,133 connected components**.
3. Assigns entire connected components together while preserving **100% of official test items** (`official test still test: 2237/2237` informative/humanitarian, `529/529` CrisisMMD damage, `3213/3213` CIB disaster type, `1138/1138` CIB damage):
   - **Unified Split (`35,685` total image samples):** `19,896` **train** / `5,720` **dev** / `10,069` **test**.
   - **7 Leave-One-Event-Out (LOEO) Folds:** Holds out an entire CrisisMMD disaster (plus any near-duplicate images from other datasets linked to it) as `test` so downstream aggregation and sitrep generation are evaluated on a disaster the classifier never saw during training.

---

## 4. What Is in the "Database"? (Local Storage Architecture)

SAKSHI deliberately uses **no external database server** (no PostgreSQL, MongoDB, SQLite, or cloud vector DB). Instead, its "database" is an **immutable, SHA-256 hash-verified local columnar and memory-mapped array store** split between `data/processed/` and `runs/`:

| Storage Layer | Path on Disk | Format | Exact Contents & Role |
| :--- | :--- | :--- | :--- |
| **Master Sample Table** | `data/processed/manifest.parquet` | Apache Parquet | **35,685 rows** (one per image sample). Stores `sample_id`, `dataset`, `source`, `tweet_id`, `event`, UTC `posted_at`, raw `text`, `image_path`, harmonized labels (`y_informative`, `y_humanitarian`, `y_severity`, `y_disaster_type`), 64-bit `phash`, `component` ID, unified `split`, and 7 `loeo_*` fold columns. |
| **Visual Vector & Token Cache** | `data/processed/features/` | `.parquet` + `.npy` (mmap) | • `features_index.parquet`: maps `sample_id -> row` index.<br/>• `clip_vitb16_embed.f32.npy`: **`N × 512` float32** unit-normalized CLIP embeddings for instant provenance similarity search.<br/>• `clip_vitb16_tokens.f16.npy`: **`N × 50 × 768` float16** CLIP spatial token grids for fast classifier training & inference. |
| **Provenance Archive Index** | `data/processed/provenance/` | `.parquet` + `.json` | • `index.parquet`: searchable historical image registry (`sample_id`, `index_event`, `first_seen` UTC, `phash`, `p_graphic`, `is_graphic`, `embed_row`).<br/>• `onsets.json`: UTC start timestamps for every disaster event.<br/>• `replay_<event>.parquet`: precomputed chronological provenance decisions for all 7 CrisisMMD events. |
| **Trained Classifier Checkpoints** | `runs/classifier/full-s0-20261129-095427/` | PyTorch `.pt` + `.json` | `checkpoint.pt` (weights), `config.yaml`, `label_maps.json`, `temperatures.json` (L-BFGS calibration), `thresholds.json` (abstention cutoffs), `metrics_dev.json`, `training_summary.json`. |
| **Evidence Packets & Window Aggregates** | `runs/local-generation/...` & `runs/aggregate/...` | `.jsonl` + `.json` | • `packets.jsonl`: PII-scrubbed, schema-validated per-post JSON records (`text_clean`, calibrated probabilities, modality weights, provenance status, optional caption & attributions).<br/>• `<window>.json`: per-window counts, MiniLM cluster assignments, priority scores, and selected IDs `P1`–`P25`. |
| **Verified Sitreps & LLM Cache** | `runs/sitreps/` & `runs/llm_cache/` | `.json` | • `runs/sitreps/<model>/<event>/<window>.json`: final verified situation report (system lines, accepted & rejected LLM sentences, all 5 gate scores, verification rates, SHA-256 input hashes).<br/>• `runs/llm_cache/`: content-addressed cache of raw/parsed LLM JSON responses. |
| **Human Review Log** | `runs/review/decisions.jsonl` | `.jsonl` (append-only) | Stores analyst `confirm` / `dismiss` decisions made in the Fieldroom's **Review** workspace using opaque tokens. |

---

## 5. How the Multimodal Classifier Was Built & Trained (WP1)

Implemented in [fusion.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/models/fusion.py), [train.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/models/train.py), [losses.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/models/losses.py), and [calibration.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/models/calibration.py).

### 5.1 Architecture (`FusionClassifier`)

```mermaid
flowchart LR
    TXT["Tweet Text (<=128 tokens)"] --> BT["Fine-Tuned BERTweet<br/>(vinai/bertweet-base, 768d)"]
    IMG["Image (224x224 PIL)"] --> CLIP["Frozen CLIP ViT-B/16<br/>(Cached 50x768 patch tokens)"]
    BT --> TP["Linear + LayerNorm (512d)<br/>(or learned no_text token)"]
    CLIP --> IP["Linear + LayerNorm + PosEmb (50x512d)<br/>(or learned no_image token)"]
    TP --> XATTN["2x Bidirectional Cross-Attention<br/>(8 heads, d_model=512, FFN=2048)"]
    IP --> XATTN
    XATTN --> TPOOL["text_pool (512d)"]
    XATTN --> IPOOL["image_pool (512d)"]
    TPOOL --> GATE["Learned Gate MLP<br/>[t, v, t*v] -> softmax(alpha_text, alpha_image)"]
    IPOOL --> GATE
    GATE --> FUSED["fused = alpha_t * text_pool + alpha_v * image_pool"]
    FUSED --> H1["Head 1: Informative (2 classes)"]
    FUSED --> H2["Head 2: Humanitarian (4 conditional classes)"]
    IPOOL --> H3["Head 3: Damage Severity (3 classes)"]
    IPOOL --> H4["Head 4: Disaster Type (7 classes)"]
```

Key architectural decisions:
- **Frozen CLIP + Fine-Tuned BERTweet:** Pre-caching frozen `CLIP ViT-B/16` spatial tokens (`50 × 768`) cuts GPU memory to **~3.04 GB** and makes epochs fast while still allowing spatial cross-attention and Grad-CAM heatmaps.
- **Missing-Modality Robustness (`15%` Modality Dropout):** During training, `15%` of multimodal examples randomly drop either text or image (replacing it with a learned `no_text` or `no_image` vector, and masking the gate so $\alpha = 1.0$ on the remaining modality). That lets **one model** handle text+image, text-only, and image-only posts.
- **Modality-Specific Head Routing:**
  - `informative` and `humanitarian` read from `fused` (both text and image matter).
  - `severity` and `disaster_type` read **strictly from `image_pool`** so text rumors cannot hallucinate *"severe visible building damage"* when the photo shows none!
  - **Hierarchical Conditioning:** `humanitarian` is trained over the **4 active humanitarian classes** conditioned on `informative`; at inference, if $P(\text{informative}) < 0.5$, humanitarian resolves deterministically to `not_humanitarian`.
  - **4 Auxiliary Unimodal Heads** (`informative_text`, `humanitarian_text`, `informative_image`, `humanitarian_image` with loss weight `0.5`) prevent one modality from starving the other's gradients.

### 5.2 Training Protocol & How Your Local Checkpoint Was Produced

1. **Loss Function:** Multi-task **Class-Weighted Focal Loss** ($\gamma = 2.0$, inverse class-frequency weights raised to power $0.5$) to handle severe class imbalance (e.g., `affected_individuals` has only 409 train samples vs. 3,767 `not_humanitarian`).
2. **Optimization:** AdamW with differential learning rates (`lr_text = 2e-5` for pretrained BERTweet, `lr_other = 1e-4` for projections/cross-attention/heads), `6%` linear warmup, cosine decay, `16,000` balanced samples per epoch (`60%` CrisisMMD / `40%` CIB), effective batch size `32`, `fp16` mixed precision.
3. **Hosted GPU Bundle -> Local Restore ([training_summary.json](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/runs/classifier/full-s0-20261129-095427/training_summary.json)):**
   - Prepared locally via `sakshi-gpu bundle` (`runs/transfer/gpu-inputs.zip`), which packages `manifest.parquet` + cached CLIP `.npy` arrays without uploading raw image folders.
   - Trained on a **CUDA GPU (Kaggle T4)** in **624 seconds (~10.4 minutes)**, early-stopping at **epoch 6** with **best checkpoint at epoch 3** (`peak_cuda_bytes = 3.04 GB`), and restored to `runs/classifier/full-s0-20261129-095427/`. *(For direct training on your 4 GB RTX 3050 laptop, [crisismmd_local.yaml](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/configs/classifier/crisismmd_local.yaml) uses `batch_size: 2, grad_accum: 16`.)*
4. **Dev Calibration & Selective Abstention ([calibration.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/models/calibration.py)):**
   - Fits per-head **Temperature Scaling** ($z / T$) via L-BFGS on `dev` to minimize Negative Log-Likelihood (`temperatures.json`).
   - Sweeps confidence thresholds $(\tau_{\text{inf}}, \tau_{\text{hum}}) \in [0.50, 0.95]^2$ on `dev` to maximize macro-F1 subject to **coverage $\ge 90\%$** (`thresholds.json`). Posts below threshold get `abstain = True` and are sent to human review instead of polluting situation reports.

---

## 6. How SAKSHI Checks for Misleading Imagery & Fake/Unsupported Report Claims

> **Crucial Principle:** SAKSHI does **not** claim to be an omniscient "truth detector" over eyewitness reality (if someone stages a brand-new photo and lies, no offline model can verify ground truth without external sensors). Instead, SAKSHI stops misinformation and AI hallucinations at **two concrete, machine-verifiable barriers**:
> 1. **Image-Level Barrier (WP2 Provenance):** Is this photo genuinely from *this* disaster, or was it **recycled from an earlier crisis** or copied from a **template/infographic**?
> 2. **Report-Level Barrier (WP5 Verifier):** Is every word, severity claim, citation, and number written by the LLM **strictly supported by the cited posts**?

---

## 7. Deep Dive: Image Provenance — Where & How It Happens (WP2)

Implemented in [index.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/provenance/index.py) and [detect.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/provenance/detect.py).

### 7.1 How the Provenance Check Works Step-by-Step

Given a query post $q$ with image $I_q$, event $E_q$, and timestamp $t_q$:

1. **Causal Time Filter (`visible()`):**
   Filters `data/processed/provenance/index.parquet` (`35,685` archive entries) to **only items strictly older than the query** ($t_{\text{item}} < t_q$), excluding the query itself and sibling images from the same `tweet_id`. Future posts are invisible.
2. **Zero-Shot Non-Photo / Graphic Detection (`ClipGraphicScorer`):**
   Scores the image's 512-d CLIP vector against **9 graphic prompts** (*"a weather forecast map"*, *"a chart or infographic"*, *"a logo"*, *"a screenshot..."*, *"a meme with text"*, etc.) vs. **7 real-scene photo prompts** (*"a photograph of a real scene"*, *"a photo of flood water"*, *"a photo of damage"*, etc.). If $\sum P(\text{graphic}) \ge 0.50$, marks `is_graphic = True`.
3. **Two-Tier Visual Matching (`match()`):**
   - **Tier 1 — Perceptual Hash (`pHash`):** 64-bit DCT hash XOR Hamming distance:
     $$d_{\text{Hamming}}(h_q, h_i) = \text{popcount}(h_q \oplus h_i) \le 8$$
     *(Applied when shortest image side $\ge 64\text{ px}$ and pixel std isn't degenerate/blank).* Catches exact copies, resizes, and JPEG recompressions instantly.
   - **Tier 2 — Semantic CLIP Embedding (`CLIP ViT-B/16`):** Unit-vector dot product:
     $$\cos(\mathbf{e}_q, \mathbf{e}_i) = \mathbf{e}_q \cdot \mathbf{e}_i \ge 0.92$$
     Catches cropped photos, text banners added over old disaster photos, and color shifts that evade `pHash`.
4. **Earliest-Origin Temporal Decision Rule (`decide()`):**
   - If **no matches** pass Tier 1 or Tier 2 $\rightarrow$ **`novel`** *(first recorded appearance in the archive)*.
   - Otherwise, SAKSHI finds the **earliest dated matching image** (`origin`, minimum `first_seen` timestamp) and runs this deterministic decision tree:

```mermaid
flowchart TD
    M["1+ Archive Matches Found<br/>Select earliest dated match: origin"] --> G{"Both query & origin<br/>is_graphic == True?"}
    G -->|Yes| TM["template_match<br/>(Reused map/logo/infographic -> EXCLUDE)"]
    G -->|No| EV{"Does query specify<br/>an event E_q?"}
    EV -->|No| SB["seen_before<br/>(Live upload w/o event context)"]
    EV -->|Yes| DT{"Does origin have<br/>a timestamp?"}
    DT -->|No| MU["match_undated<br/>(Matched undated DMD image -> REVIEW)"]
    DT -->|Yes| SAME{"origin.event == E_q?"}
    SAME -->|Yes| DUP["duplicate<br/>(Same-disaster repost -> KEEP, dedupe in cluster)"]
    SAME -->|No| ONSET{"origin.first_seen <<br/>onsets[E_q]?"}
    ONSET -->|Yes| REC["recycled<br/>(Appeared BEFORE this disaster started! -> EXCLUDE)"]
    ONSET -->|No| CONC["cross_event_concurrent<br/>(Shared across 2 active disasters -> REVIEW, 0.5x priority)"]
```

### 7.2 Where Provenance Happens Across the Codebase (4 Touchpoints)

1. **Offline Event Replay (`sakshi-provenance replay` / [replay.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/provenance/replay.py) & [prepare_local_sitrep.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/scripts/prepare_local_sitrep.py#L78-L86)):** Checks every post in a disaster chronologically and saves `data/processed/provenance/replay_<event>.parquet`.
2. **Aggregation Hard Filter & Priority Penalty ([aggregate/core.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/aggregate/core.py#L118-L202)):**
   - Multi-image tweets adopt the **most cautious** provenance status across their images (`recycled` > `template_match` > `cross_event_concurrent` > `match_undated`).
   - Any tweet marked `recycled` or `template_match` sets `excluded = True`, making it **ineligible for selection**—so recycled disaster photos never reach the LLM! (In your Hurricane Maria Day-1 run, **42 recycled-image posts** and **33 template graphics** were caught and excluded here.)
   - Tweets marked `cross_event_concurrent` or `match_undated` have their ranking priority multiplied by **`0.5`** and carry an `unverified_image_origin` warning.
3. **Sitrep Pre-Check & Verifier Gate 2 ([sitrep.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/generate/sitrep.py#L54-L55) & [verify.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/generate/verify.py#L110-L113)):** Raises an error if an excluded-provenance packet ever enters `generate_sitrep`, and verifies again in **Gate 2** that no generated sentence cites an excluded post.
4. **Live Single-Post Investigation ([web_server.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/app/web_server.py)):** When you upload an image in the **Investigate** tab, SAKSHI computes its live `pHash` + `CLIP` embedding on CPU and queries `ProvenanceIndex` in under 3 seconds, displaying the current post side-by-side against the earliest archived photo.

---

## 8. Windowed Aggregation & Ranking (WP4)

Before calling the LLM for a 24-hour window (e.g., `hurricane_maria` `2017-09-20`), [aggregate/core.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/aggregate/core.py) and [aggregate/clusters.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/aggregate/clusters.py) distill hundreds of noisy tweets into **at most 25 structured posts (`P1`–`P25`)**:

1. **Tweet Rollup (`rollup_samples`):** Groups multi-image tweets by `tweet_id`, picks the highest-$P(\text{informative})$ image as representative, takes the worst eligible damage severity, and applies the most cautious provenance status.
2. **Eligibility Filter:** Keeps only tweets where `informative_label == "informative"`, `abstain == False`, and `provenance_status not in {"recycled", "template_match"}`.
3. **Evidence Groups & Semantic Claim Clusters:**
   - **Evidence Groups (`evidence_groups`):** Union-Find over shared `pHash` components and identical normalized text ($\ge 30$ chars) so viral retweets/reposts count as **1 independent source**, not 50!
   - **Claim Clusters (`claim_clusters`):** Encodes cleaned post text with `sentence-transformers/all-MiniLM-L6-v2` and clusters semantically similar reports so corroboration is measured across **distinct evidence groups** reporting the same event fact.
4. **Priority Formula (`priority`):**
   $$\text{Priority}(t) = c(t) \cdot \Big(0.5 \, u_{\text{cat}}(t) + 0.3 \, u_{\text{sev}}(t) + 0.2 \, \min\!\big(1, \tfrac{\log_2(1 + k)}{3}\big)\Big) \cdot w_{\text{prov}}(t)$$
   where:
   - $c(t)$ is calibrated humanitarian confidence,
   - $u_{\text{cat}}$ weights urgency (`affected_individuals: 1.0`, `infrastructure: 0.8`, `rescue: 0.6`, `other: 0.3`),
   - $u_{\text{sev}}$ weights visual severity (`severe: 1.0`, `mild: 0.5`, `little/none: 0.1`, `None: 0.3`),
   - $k$ is the number of **independent evidence groups** in the tweet's semantic cluster (corroboration!),
   - $w_{\text{prov}} = 0.5$ if `cross_event_concurrent` or `match_undated`, else $1.0$.
5. **Diversity-Capped Selection (`select_posts`):** Greedily selects up to **`limit = 25`** posts subject to **max `8` per humanitarian category** and **max `2` per evidence group**, then assigns short packet-local IDs **`P1` through `P25`**.
6. **Deterministic System Lines:** Computes exact window statistics directly in Python (never trusting the LLM to count posts!), e.g.:
   - *"245 informative posts in this window; 64 report infrastructure damage (43 severe)."*
   - *"42 posts with recycled images and 33 with template graphics were excluded; 14 await review."*

---

## 9. Verified Situation Report Generation & The 5 Gates (WP5)

Implemented in [sitrep.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/generate/sitrep.py), [verify.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/generate/verify.py), [numbers.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/generate/numbers.py), and [lexicons.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/generate/lexicons.py).

### 9.1 Round-0 Draft Generation
- SAKSHI formats `P1`–`P25` from their sanitized **Evidence Packets** (never raw Twitter JSON—handles and URLs are already replaced with `@user` / `[url]`).
- Calls **`qwen2.5:7b-instruct`** via Ollama (`temperature = 0.0`, `seed = 42`, `num_ctx = 8192`) with a strict JSON schema requiring `{ "sentences": [ { "text": "...", "citations": ["P1", ...] } ] }`.
- Splits any multi-sentence outputs into atomic single-sentence claims (`S1`, `S2`, …).

### 9.2 The 5 Independent Verification Gates (`Verifier.verify`)

Every single generated sentence must pass **all 5 gates** (`accepted = all(g["passed"])`):

| Gate | Implementation | What It Checks | Fails When… |
| :--- | :--- | :--- | :--- |
| **G1 · Citation** | Regex + Packet Lookup | `1 <= len(citations) <= 5` and every ID matches `P[0-9]{1,3}` in `selected` | Missing citations (`no_citation`), `>5` citations (`too_many_citations`), or hallucinated IDs (`unknown_id:P99`). |
| **G2 · Provenance** | Packet / Rollup Origin Check | None of the cited `P`-IDs have `recycled` or `template_match` imagery | Any cited post has `excluded_provenance` *(concurrent/undated origins pass with an `unverified_image_origin` warning)*. |
| **G3 · Entailment (NLI)** | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | Concatenates cited premises (`"Post Pk: <text> Image: <caption>"`) and scores NLI against the claim sentence | $P(\text{entailment}) < 0.50$ **or** $P(\text{contradiction}) \ge 0.30$. *(If combined premise exceeds 480 tokens, also checks individual cited posts).* |
| **G4 · Label Consistency** | Negation-Aware Lexicon + Classifier Labels | Checks severity/casualty words (`SEVERE`, `NO_DAMAGE`, `CASUALTY` lexicons) against classifier labels & text of cited posts | Claim asserts *"severe/extensive damage"* without any cited `severe_damage` post, *"no damage"* without minor/no-damage support, or *"casualties/deaths"* without `affected_individuals` or explicit casualty terms. |
| **G5 · Number Grounding** | Word & Digit Number Parser ([numbers.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/generate/numbers.py)) | Extracts both digit (`100,000`, `11,000`) and English word numbers (`one`, `dozen`) from the claim and checks exact presence in cited post text/captions | **Any** number in the LLM sentence does not appear in the cited posts (`unsupported:<num>`). |

### 9.3 Real Example from Your Generated Hurricane Maria Sitrep

In your local run ([20170920T000000Z.json](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/runs/sitreps/full-s0/hurricane_maria/20170920T000000Z.json)), `qwen2.5:7b-instruct` produced **6 Round-0 claims (`S1`–`S6`)**:
- **`S1`, `S2`, `S3`, `S5` CLEARED all 5 gates immediately** (e.g., `S1` cited `P6, P5` reporting *"widespread power outages affecting 100,000 homes"* $\rightarrow$ `p_entail = 0.978`, `p_contra = 0.001`, `severe_damage` label matched, `100,000` matched Gate 5!).
- **`S4` was STOPPED by Gate 5 (Number Gate):** *"The hurricane forced people in San Juan to seek refuge in camps, with over 11,000 individuals reported in **one** camp."* (`P1` supported `11,000` with `p_entail = 0.849`, but did **not** say `"one"` camp $\rightarrow$ Gate 5 caught `unsupported:1`!).
- **`S6` was STOPPED by Gate 3 (Entailment Gate):** *"Veterans and residents reported flooded streets and flying debris in San Juan..."* (`P7, P8` did not entail that combined claim $\rightarrow$ DeBERTa scored `p_entail = 0.0002`!).
- **Round-1 Rewrite Recovery:** SAKSHI sent `S4` and `S6` back to `qwen2.5:7b-instruct` with exact gate failure reasons. Replacement `S8` (replacing `S6`) passed all 5 gates (`p_entail = 0.989`), lifting your window's **Verification Rate from `66.7%` (4/6) to `83.3%` (5/6)**, while keeping `S4` and `S6` transparently visible in the *"Stopped by verification"* panel!

---

## 10. Explainability (WP3) & Fieldroom Privacy/UI (WP6)

### 10.1 Faithful Explanations ([explain/](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/explain/))
- **Text Attribution:** Captum **Layer Integrated Gradients** on BERTweet word embeddings (50 steps, auto-retrying at 150 steps if completeness delta exceeds 5%), holding image tokens and position IDs fixed.
- **Image Attribution:** **Grad-CAM** on the last CLIP ViT block's `layer_norm1` (`14 × 14` spatial patch grid mapped back to exact center-crop image coordinates).
- **Audited, Never Invented:** Evaluated via comprehensiveness/sufficiency masking curves (`faithfulness.py`) and cascading weight randomization (`sanity.py`). Explanations clarify *what moved the model*, never whether a post is true.

### 10.2 Privacy & Local Fieldroom ([app/](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/app/))
- **Text Sanitization ([privacy.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/app/privacy.py) / [text.py](file:///d:/programming/ai-projects/SAKSHI/Sakshi-main/src/sakshi/text.py)):** Strips `@handles` and URLs before display and before building LLM Evidence Packets.
- **Face Blurring:** Runs OpenCV frontal Haar-cascade face detection and Gaussian blurring **before** thumbnailing or Grad-CAM overlay rendering when Presentation Mode is active.
- **Zero External Persistence:** Binds strictly to `127.0.0.1:8501`, validates uploaded image bytes in memory (`<= 10 MB`, downscaled to `<= 1024 px`), and never writes live user uploads to disk.
