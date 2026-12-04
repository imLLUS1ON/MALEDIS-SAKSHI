# Know the Project: SAKSHI

> **SAKSHI** — **S**ituational **A**wareness through **K**nowledge **S**ynthesis and **H**uman-**I**ntertable AI  
> *A simplified, plain-English guide to the entire project (distilled from [SAKSHI_design_spec_v2.md](SAKSHI_design_spec_v2.md)).*

---

## 1. The 30-Second Pitch

During a disaster (earthquake, hurricane, flood, wildfire), social media floods with thousands of posts. Most are noise, many photos are reposts, and **some photos are recycled from completely different, older disasters** to spread panic or misinformation.

Existing disaster AI tools only tell you ***what a post says***.  
**SAKSHI** also tells you ***whether to believe it***, ***why the AI made that decision***, and writes a ***machine-verified situation report (sitrep)*** where every single sentence is cited and checked for hallucinations.

---

## 2. The Two Core Innovations

| Innovation | Name | What It Solves |
| :--- | :--- | :--- |
| **C1** | **Temporal Provenance Checking** | Catches **recycled disaster photos** by checking if an image appeared in an earlier disaster *before* the current disaster even started—and separates them from normal same-event reposts or shared graphic templates (like weather maps/logos). |
| **C2** | **Verified Situation Report Generation** | Uses an LLM to summarize a time window of disaster posts, then forces **every single sentence** through **5 automatic verification gates** (citations, provenance, NLI entailment, label consistency, and number checking). Rejected sentences are **kept visible** instead of hidden. |

Supporting engineering pillars:
* **Leakage-free multi-dataset splits** (prevents the same tweet or near-duplicate image from appearing in both train and test).
* **Hierarchical multi-task multimodal classifier** with confidence calibration and human-review abstention.
* **Faithfulness-audited explanations** showing which words and image regions drove each prediction.

---

## 3. System Architecture at a Glance (Layers L0 &rarr; L6)

```text
L0  DATA           CrisisMMD + CIB + HumAID  ──►  cleaned manifests, leakage-free splits,
                   64-bit pHashes, and precomputed frozen CLIP image features
                         │
                         ▼
L1  CLASSIFIER     BERTweet (text) + Frozen CLIP (image) + Bidirectional Cross-Attention
                   Outputs: informative, humanitarian, severity, disaster type + abstain flag
                         │                                      │
                         ▼                                      ▼
L2  PROVENANCE     Two-tier image search (pHash + CLIP)    L3  EXPLAINABILITY
                   Flags: novel, duplicate, recycled,          Integrated Gradients (text) +
                   concurrent, template_match, undated         Grad-CAM (image) + captions
                         │                                      │
                         └──────────► Evidence Packets ◄────────┘
                                             │
                                             ▼
L4  AGGREGATION    Groups posts into time windows, corroborates reports, ranks priority
                   (strictly excludes recycled & template images from damage stats)
                                             │
                                             ▼
L5  GENERATION     Local LLM (Qwen2.5-7B) drafts cited sitrep ──► 5 Verifier Gates (G1–G5)
                   (accepted claims + visible rejected claims + code-computed counts)
                                             │
                                             ▼
L6  FIELDROOM      Local web dashboard: Investigate a live post · Replay an event ·
                   Read verified sitreps · Review uncertain/abstained posts
```

---

## 4. Layer-by-Layer Breakdown (Easy to Explain)

### L0 — Data & Feature Preparation
SAKSHI combines three academic crisis datasets:
1. **CrisisMMD v2.0** (~18,083 text+image tweets across 7 disasters: Hurricanes Harvey/Irma/Maria, California Wildfires, Mexico & Iraq-Iran Earthquakes, Sri Lanka Floods). Supervises **informativeness**, **humanitarian category**, and **damage severity**.
2. **Crisis Image Benchmark — CIB** (~17,602 images from `AIDR-DT` and `DMD`). Supervises **disaster type** and adds extra **damage severity** images.
3. **HumAID** (text-only tweets across 11 events). Kept strictly for text-only robustness evaluation.

**Why we fix splits (leakage-free unified split):**  
In the original CrisisMMD dataset, the same tweet or near-duplicate image can appear in train for one task and test for another. SAKSHI links identical tweets, exact image matches, and visually near-duplicate images (perceptual hash Hamming distance &le; 8) into **connected components**, guaranteeing that an entire component stays together in `train`, `dev`, or `test`.

**Why we precompute CLIP features:**  
Every image is passed once through a **frozen OpenAI CLIP ViT-B/16** model to save:
* **50 spatial patch tokens (`50 × 768`)** for the classifier's cross-attention.
* **1 compact semantic embedding (`512-d`)** for provenance similarity search.

---

### L1 — Multi-Task Multimodal Classifier (WP1)
Given a post (text, image, or both), the classifier predicts **4 main tasks**:
1. **Informativeness** (2 classes): Is this post useful for disaster response? (`informative` / `not_informative`)
2. **Humanitarian Category** (5 classes): What kind of help/impact? (`affected_individuals`, `infrastructure_and_utility_damage`, `rescue_volunteering_or_donation_effort`, `other_relevant_information`, or `not_humanitarian`)
3. **Damage Severity** (3 classes, image-only): `little_or_no_damage`, `mild_damage`, `severe_damage`
4. **Disaster Type** (7 classes, image-only): `earthquake`, `fire`, `flood`, `hurricane`, `landslide`, `other_disaster`, `not_disaster`

**How the architecture works:**
* **Text encoder**: `vinai/bertweet-base` (12-layer Transformer pretrained on tweets, fine-tuned during training).
* **Image input**: Frozen CLIP `50 × 768` tokens.
* **Missing modality handling**: If a post has no text or no image, a learned placeholder token (`NO_TXT` or `NO_IMG`) stands in.
* **Bidirectional Cross-Attention**: 2 layers where text tokens attend to image patches and image patches attend to text tokens.
* **Dynamic Modality Gate**: Computes adaptive weights ($\alpha_{\text{text}}, \alpha_{\text{image}}$) so the UI can even report *"62% image-driven"*.
* **Hierarchical Gating (Zero Contradictions)**: If a post is predicted `not_informative`, the system mathematically forces `humanitarian = not_humanitarian` and `severity = n/a`. It is impossible for SAKSHI to say *"not informative, severe damage"*.
* **Training tricks**: Focal loss ($\gamma = 2$) with inverse square-root class weights for class imbalance, 15% random text/image modality dropout for single-modality robustness, post-training **temperature scaling** for calibrated probabilities, and **abstention** (routing low-confidence posts to a human review queue).

---

### L2 — Temporal Provenance (WP2 — Innovation C1)
When a new post with an image arrives at timestamp $t_q$, SAKSHI searches a **time-filtered archive** containing only images first seen **strictly before** $t_q$ (never future images, never other images from the same tweet).

**Two-tier matching:**
* **Tier 1 (Exact/Near-exact)**: 64-bit Perceptual Hash (`pHash`) with Hamming distance &le; 8.
* **Tier 2 (Semantic/Cropped/Re-encoded)**: Cosine similarity &ge; 0.92 on CLIP embeddings.

**Decision outcomes:**
* **`novel`**: Never seen before in the archive.
* **`duplicate`**: Seen before, but from the *same* disaster (normal repost/retweet).
* **`recycled`**: Earliest match is from a *different* disaster and was posted **before** the current disaster even started &rarr; **excluded from reports & damage counts!**
* **`cross_event_concurrent`**: Matched another disaster happening at the same time (flagged as unverified origin).
* **`template_match`**: Matched a shared graphic template (e.g., hurricane forecast map, news logo) &rarr; not treated as fake recycling, excluded from damage counts.
* **`match_undated`**: Only matched undated archive items &rarr; flagged for human review.

---

### L3 — Explainability & Evidence Packets (WP3)
* **Text explanations**: **Integrated Gradients** (via Captum) highlights the exact words/spans in the tweet that pushed the decision.
* **Image explanations**: **Grad-CAM** on the live CLIP vision tower highlights the image regions the model focused on.
* **Evidence Packets**: Every post is distilled into a clean JSON **Evidence Packet** containing *only* cleaned text, model predictions, top explanation spans/regions, image caption, and provenance status. **No usernames, handles, URLs, or tweet IDs ever reach the LLM.**

---

### L4 — Aggregation & Priority Ranking (WP4)
Posts from a disaster event are grouped into **time windows** (replay mode). Near-duplicate/corroborating reports are clustered together, ranked by urgency/corroboration, and **all `recycled` and `template_match` posts are stripped out** before any summary or statistic is computed.

---

### L5 — Verified Situation Report Generation (WP5 — Innovation C2)
A local LLM (`Qwen2.5-7B-Instruct` via Ollama or Hugging Face) reads up to 25 Evidence Packets for a time window and writes a 3–12 sentence Situation Report (sitrep) in strict JSON where every sentence cites 1–5 post IDs (`P1`, `P2`, ...).

**Every single generated sentence must pass all 5 automatic verifier gates:**
1. **G1 — Citation Gate**: Must cite 1–5 valid post IDs present in this window.
2. **G2 — Provenance Gate**: Cannot cite any `recycled` or `template_match` post.
3. **G3 — NLI Entailment Gate**: A separate Natural Language Inference model (`DeBERTa-v3-large` NLI) checks that the cited posts actually entail (and do not contradict) the generated sentence.
4. **G4 — Label Consistency Gate**: If a sentence mentions severe damage or casualties, at least one cited post must actually have a matching severity/humanitarian prediction or explicit text support.
5. **G5 — Number Verification Gate**: Every number, date, or quantity in the sentence must appear in the cited posts (catches hallucinated death tolls or counts).

* If a sentence fails any gate, the LLM gets **one retry** with the exact failure reason.
* **Crucial design choice**: Sentences that still fail are **never silently deleted**—they are displayed visibly as *rejected claims* alongside the accepted report, and all numeric totals in the report are computed by Python code, never by the LLM.

---

### L6 — The SAKSHI Fieldroom Dashboard (WP6)
Three operating modes:
* **Interactive (`Investigate`)**: Type a tweet and/or upload an image &rarr; get live 4-head predictions, confidence/abstention status, local image history lookup, and on-demand word + image explanations.
* **Event Replay (`Event replay` / `Situation report`)**: Step through a historical disaster window by window to inspect verified vs. rejected sitrep claims.
* **Review & Results**: Inspect abstained posts and benchmark evaluation charts.

---

## 5. The Golden Rules (Key Project Invariants)

If someone asks *"How do you prevent data leakage, hallucinations, or shortcuts?"*, point to these core rules:
1. **No folder-name shortcuts (`INV-03`)**: `disaster_type` is *never* guessed from CrisisMMD event folder names; it is trained strictly on CIB ground-truth labels.
2. **No future peeking (`INV-04`)**: Provenance checks only look at images seen *strictly before* the query post's timestamp.
3. **Zero label contradictions (`INV-06`)**: Hierarchical gating guarantees `not_informative` &rArr; `not_humanitarian` and `severity = n/a`.
4. **Privacy firewall (`INV-07`, `INV-11`)**: Usernames, handles, and URLs are stripped before the LLM sees anything; faces are blurred in exported visuals.
5. **Recycled images never pollute reports (`INV-09`)**: `recycled` and `template_match` images are never cited or counted in damage stats.
6. **Code counts, LLM summarizes (`INV-08`)**: All statistics are computed by Python code; every LLM sentence must pass G1–G5; rejected sentences stay visible.
7. **No data/weights in Git (`INV-10`)**: `data/` and `runs/` are git-ignored and kept private.

---

## 6. Honest Limits & Scope

* **Research prototype, not an emergency alert tool**: Designed as a human-in-the-loop decision-support prototype.
* **Damage severity is the hardest head**: In the 3-seed benchmark, macro-F1 was strong on Informativeness (~0.92), Disaster Type (~0.86), and Humanitarian (~0.82), but lower on Damage Severity (~0.44)—so severity should not drive unattended decisions.
* **Closed-world provenance**: "No match" only means the image wasn't in SAKSHI's local archive; it cannot prove the image never existed elsewhere on the internet. Heavy screenshots (e.g., phone UI borders) are also hard to match.

---

## 7. Quick Q&A Cheat Sheet (For Presentations & Vivas)

* **Q: Why use BERTweet + frozen CLIP instead of a single Vision-Language Model (VLM) for classification?**  
  **A:** Freezing CLIP and caching its 50 spatial patch tokens lets us train a calibrated multi-task cross-attention classifier in ~14 minutes on a single T4 GPU, keeps the model small enough to run live on a laptop CPU with Grad-CAM/Integrated Gradients, and reuses the exact same CLIP embeddings for fast image provenance retrieval.
* **Q: How is SAKSHI different from a normal disaster tweet classifier?**  
  **A:** Standard classifiers only predict labels. SAKSHI adds **temporal provenance** (catching recycled old-disaster photos before they distort situational awareness) and **verified sitrep generation** (forcing every LLM claim through 5 automated verification gates and exposing rejected claims).
* **Q: Why do you keep rejected LLM sentences visible instead of deleting them?**  
  **A:** Hiding failures makes an AI look more reliable than it actually is. Showing rejected sentences with their exact gate failure reasons (e.g., unsupported number or NLI contradiction) lets human operators audit trustworthiness transparently.
* **Q: How do you prevent the model from cheating on train/test splits?**  
  **A:** We link identical tweets and near-duplicate images (`pHash` distance &le; 8) into connected components and assign each whole component to one split, eliminating cross-task and cross-dataset leakage.
* **Q: What happens if a post only has text or only has an image?**  
  **A:** Learned `NO_TXT` / `NO_IMG` placeholder tokens and 15% modality dropout during training let the fused heads still make predictions, while image-only heads (`severity`, `disaster_type`) cleanly output `n/a` when no image is present (`INV-05`).
