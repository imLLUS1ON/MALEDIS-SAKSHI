# MALEDIS — Easy Guide (Plain-English Flow)

## 1. What Is MALEDIS in Plain Words?

When a major disaster hits—like a hurricane, flood, or earthquake—thousands of people post photos and updates on social media every hour. Emergency responders want to use those posts to see where bridges are down or where people are trapped, **but there are three huge problems**:

1. **Most posts are just noise** (prayers, jokes, news links, or unrelated chat).
2. **Old disaster photos go viral again.** People often repost dramatic flood or earthquake photos from *years ago* claiming they happened today.
3. **AI summaries make things up.** If you ask a normal AI chatbot to summarize hundreds of tweets, it can exaggerate damage or invent numbers that nobody actually reported.

**MALEDIS** is a local disaster-intelligence tool built to solve all three problems at once:
- It **sorts** useful disaster posts from noise.
- It **checks every photo's history** to catch old, recycled images from past disasters.
- It **writes daily Situation Reports with receipts**, automatically fact-checking every AI sentence against the original posts—and **showing** you any AI sentence it blocked instead of hiding mistakes.

---

## 2. The Simple End-to-End Flow

```mermaid
flowchart TD
    A["1. Social Media Posts Arrive<br/>(Text + Photo + Time + Disaster Name)"] --> B["2. AI Sorter (Classifier)<br/>What is this post about?<br/>How bad is the damage?<br/>(If unsure -> Send to Human Review)"]
    A --> C["3. Photo History Check (Provenance)<br/>Have we seen this photo in an older disaster?<br/>Is it just a weather map or meme?"]
    B --> D["4. Daily Grouping (24-Hour Window)<br/>Throw out noise, memes & recycled photos.<br/>Group similar posts & pick top 25 posts (P1 to P25)."]
    C --> D
    D --> E["5. Local AI Writer (Ollama · Qwen 2.5)<br/>Drafts a short Situation Report<br/>citing P1..P25 for every sentence."]
    E --> F["6. 5-Step Fact Checker<br/>Checks citations, photo history, meaning,<br/>damage words, and numbers."]
    F --> G["7. MALEDIS Fieldroom Website<br/>Shows cleared claims, blocked claims,<br/>blurred faces, and original receipts."]
```

---

## 3. Is the Report for One Post or a Whole Disaster?

MALEDIS works at **three levels**, depending on which screen you open:

1. **One Single Post (*Investigate* tab):**
   You paste one post or upload one photo. MALEDIS tells you what category it belongs to, whether that photo appeared in an older disaster, and highlights which words and image areas the AI focused on.
2. **One 24-Hour Day of a Disaster (*Sitrep* tab — the Situation Report unit):**
   **A Situation Report is NOT for a single post, and NOT all days of a disaster mashed together.** Instead, each Situation Report covers **one 24-hour window** (one day) of a disaster—for example, *Hurricane Maria on September 20, 2017*. It reads hundreds of posts from that day, picks the 25 most important and diverse ones, and writes a verified briefing for that day.
3. **A Whole Recorded Disaster (*Replay* & *Archive*):**
   A full disaster that lasts a week or two is simply stored as a **day-by-day timeline of 24-hour windows** (`Window 1`, `Window 2`, `Window 3`, …) that you can play through or inspect one day at a time.

---

## 4. What Datasets Were Used & How Was the AI Trained?

### The Datasets
MALEDIS learned from **three public disaster datasets**:
- **CrisisMMD (~18,000 image posts):** Real tweets with photos from **7 major 2017 disasters** (Hurricanes Harvey, Irma, and Maria; earthquakes in Mexico and Iraq–Iran; wildfires in California; floods in Sri Lanka). Teaches the AI whether a post is useful, what kind of help is needed, and how bad the damage looks.
- **Crisis Image Benchmark (~17,600 photos):** Disaster photos from **17+ global crises** (including older ones like the **2015 Nepal Earthquake**). Teaches the AI what *type* of disaster is in a photo (flood, fire, earthquake, hurricane, landslide) **and** gives MALEDIS an archive of older crisis photos so it can catch recycled images!
- **HumAID (~41,000 text tweets):** Extra disaster tweets used only as an outside reading test to make sure the AI works beyond its main dataset.

### How We Trained It
1. **Cleaning Out Duplicates First (No Cheating):** Public datasets accidentally put copies of the same tweet or photo in both the "study material" (training set) and the "final exam" (test set). Before training, MALEDIS linked all duplicate photos together so the AI could never cheat on its tests.
2. **One Brain for Text + Photos:** We trained a single AI classifier (in about 10 minutes on a cloud GPU, then saved its brain onto your laptop) that reads the tweet text and looks at the photo together.
   - To judge **whether a post is informative or about people/rescue**, it weighs both text and photo.
   - To judge **visible building damage** or **disaster type**, it looks **only at the photo**, so dramatic text rumors can't trick it into reporting severe visual damage when the photo shows none.
3. **Knowing When to Say "I'm Not Sure":** After training, we tuned the AI so that whenever its confidence is too low (roughly the trickiest 10% of posts), it **abstains**—holding the post back for the **Human Review Queue** instead of guessing.

---

## 5. What Is Inside the "Database"?

MALEDIS does **not** use an outside database server (like MySQL or MongoDB) and sends nothing to the cloud when you run the app. Its "database" is simply a set of **organized local files** inside your project folder:

- **The Master Catalog (`data/processed/manifest.parquet`):** A fast local table of all **35,685** crisis posts, their dates, disaster names, and labels.
- **Photo Fingerprints (`data/processed/features/` & `provenance/`):** Pre-saved visual fingerprints of every photo plus the official start date of every disaster, allowing MALEDIS to search 35,000+ photos in under a second.
- **Saved AI Brains (`runs/classifier/` & `D:\programming\locallm\models`):**
  - Your trained MALEDIS classifier (`full-s0`) inside `runs/classifier/`.
  - Your local **Qwen 2.5 (7B)** writer model inside Ollama on your `D:` drive.
  - The **DeBERTa** fact-checker model cached locally on disk.
- **Completed Reports (`runs/sitreps/`):** Locked JSON files containing the finished daily Situation Reports, citations, and fact-check receipts.

---

## 6. Provenance: Where & How MALEDIS Catches Recycled Photos

**"Provenance"** simply means: *Where and when did this photo originally come from?*

### How It Works
Whenever MALEDIS checks a photo from a post:
1. **No Peeking into the Future:** It searches the archive **only** for photos posted *before* that tweet's timestamp.
2. **Meme / Map Detector:** It checks whether the image is a real-world scene photo or just a weather map, news logo, screenshot, or text flyer.
3. **Two-Step Visual Search:**
   - **Quick Fingerprint Check:** Catches exact copies and resized reposts instantly.
   - **Deep Visual Meaning Check:** Catches photos that were cropped, discolored, or had text slapped onto them.
4. **Checking the Timeline:** If it finds an earlier match, it looks at **when** that earlier photo appeared:
   - **Never seen before** $\rightarrow$ **Novel** *(fresh visual evidence—keep!)*.
   - **Seen earlier in the *same* hurricane** $\rightarrow$ **Duplicate** *(normal repost—keep, just don't count it twice!)*.
   - **It's a weather map or logo** $\rightarrow$ **Template Graphic** *(throw out of summary)*.
   - **Seen *before* this disaster even started** (for example, a 2015 earthquake photo or an earlier Hurricane Irma photo reposted during Hurricane Maria) $\rightarrow$ **Recycled** *(misleading old photo—block it!)*.

### Where Provenance Happens in the Project
It protects MALEDIS in **three places**:
1. **Live Single-Post Check (*Investigate* tab):** Shows you the uploaded photo side-by-side next to the older original photo it matched.
2. **Before Writing the Daily Summary:** Automatically throws out all **Recycled** and **Template** posts *before* the Ollama AI ever sees them (in your Hurricane Maria run, it caught and removed **42 recycled-photo posts** and **33 template graphics** automatically!).
3. **During Report Fact-Checking:** Double-checks that no summary sentence cites a disqualified photo.

---

## 7. How MALEDIS Checks If a Report Is Fake or Unsupported

MALEDIS is honest about what software can and cannot know: if someone takes a brand-new photo today and lies in the caption, no offline computer can magically know ground truth on the street. Instead, MALEDIS guarantees **two things**:
1. **No old recycled disaster photos** sneak into the evidence pool (via Provenance above).
2. **Zero unsupported AI claims** sneak past the **5-Step Fact Checker** when `Qwen 2.5` writes the Situation Report.

### The 5 Security Checkpoints (For Every Single Sentence)

Every sentence written by Ollama must pass **all 5 checks**:

1. **Receipt Check (Citations):** Does the sentence attach 1 to 5 real post IDs (`P1`–`P25`) from today's evidence? No receipt = blocked.
2. **Clean Photo Check (Provenance):** Are all cited posts free of recycled photos and template graphics?
3. **Meaning Check (AI Fact-Checker):** A separate, specialized reading model (**DeBERTa**) reads the cited tweets alongside the AI's sentence and asks: *"Do these tweets actually prove this sentence, or did the AI stretch the facts?"*
4. **Damage-Word Check (Labels):** If the AI writes words like *"severe destruction"* or *"casualties"*, did at least one cited post actually get labeled `severe_damage` or `affected_individuals`?
5. **Exact Number Check:** Every single number in the AI's sentence (even word numbers like *"one"* or *"dozen"*, as well as *"100,000"*) must literally appear in the cited tweets. If the AI invents or rounds a number, it gets stopped!

### What Happens When a Sentence Fails? (Real Example from Your Run!)
In the **Hurricane Maria (Sept 20, 2017)** report you just generated on your laptop:
- Ollama wrote **6 sentences**: **4 passed** all 5 checks right away (for example, power outages affecting `100,000` homes matched the cited posts word-for-word and number-for-number).
- **1 sentence was stopped by the Number Check:** Ollama wrote *"over 11,000 individuals reported in **one** camp."* Even though `11,000` was in the tweet, the tweet never said it was in **one** camp—so MALEDIS flagged the unsupported number `1` and blocked the sentence!
- **1 sentence was stopped by the Meaning Check:** Ollama blended two tweets into a claim they didn't fully support. MALEDIS gave Ollama **one chance to rewrite** failed sentences using the checker's feedback—the rewrite succeeded and passed all 5 checks!
- **Nothing Is Hidden:** Any sentence that still fails stays visible at the bottom under **"Stopped by verification"**, so a human analyst can inspect both the source tweets and why MALEDIS blocked the claim.

---

## 8. Privacy Protection Built In

Before anything is shown on screen in the MALEDIS Fieldroom (`http://127.0.0.1:8501`) or sent into an Ollama prompt:
- `@usernames` and web links are automatically scrubbed out.
- Human faces in disaster photos are automatically detected and blurred.
- Everything runs **100% locally** on your machine.
