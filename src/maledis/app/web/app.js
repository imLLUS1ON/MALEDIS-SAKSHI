/* MALEDIS — Clean Evaluator-First Frontend (zero-build, CSP-compliant, offline-safe) */
const state = {
  page: "classify",
  bootstrap: null,
  event: "hurricane_maria",
  window: 0,
  sitrepWindow: 2,
  lens: "all",
  reviewSource: "live",
  reviewLens: "pending",
  liveReviewPending: 0,
  report: null,
  playing: false,
  speed: 1,
  timer: null,
  replayWindowCount: 1,
  replayCache: new Map(),
  classify: null,
  explanations: {},
  selectedXaiHead: null,
  featuredCase: null,
  briefingSitrep: null,
  briefingStep: 0,
  briefingAnalysis: null,
  stagedImageDataUrl: null,
};

const view = document.getElementById("view");
const presentation = document.getElementById("presentation");
let requestVersion = 0;

/* --------------------------------------------------------- Helpers */
function esc(value) {
  return String(value == null ? "" : value).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
}

function fmt(value) {
  return Number(value || 0).toLocaleString("en-US");
}

function pct(value) {
  return value == null ? "N/A" : Math.round(Number(value) * 100) + "%";
}

function displayName(value) {
  return String(value || "")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function deviceLabel(device) {
  const raw = String(device || "").toLowerCase();
  if (raw.startsWith("cuda")) return "GPU (CUDA)";
  if (raw === "mps") return "GPU (MPS)";
  return "CPU";
}

function plainReason(value) {
  const raw = String(value || "Human review requested");
  if (/^low_confidence:/i.test(raw)) {
    const part = raw.replace(/^low_confidence:/i, "").replaceAll("_", " ");
    return "Low model confidence on " + part;
  }
  return displayName(raw);
}

function plainOriginStatus(status) {
  const map = {
    recycled: { text: "Recycled from earlier disaster", tone: "bad" },
    seen_before: { text: "Seen earlier in local archive — needs review", tone: "warn" },
    cross_event_concurrent: { text: "Shared across concurrent events — needs review", tone: "warn" },
    match_undated: { text: "Matched earlier photo (undated) — needs review", tone: "warn" },
    template_match: { text: "Shared graphic / template", tone: "warn" },
    duplicate: { text: "Same-event repost", tone: "neutral" },
    concurrent: { text: "Shared across concurrent events", tone: "warn" },
    novel: { text: "No earlier match in local archive", tone: "ok" },
    unverified: { text: "Origin uncertain — needs review", tone: "warn" },
  };
  const key = String(status || "")
    .trim()
    .toLowerCase()
    .replace(/\s+/g, "_");
  return map[key] || {
    text: displayName(status || "Unknown"),
    tone: "neutral",
  };
}

function plainGateLabel(name) {
  const map = {
    citation: "Citation check",
    provenance: "Photo-origin check",
    entailment: "Evidence support check (NLI)",
    label: "Label consistency check",
    number: "Number accuracy check",
  };
  return map[String(name || "").toLowerCase()] || displayName(name) + " check";
}

function badge(text, tone) {
  return '<span class="badge badge-' + esc(tone || "neutral") + '">' + esc(text) + "</span>";
}

function banner(tone, heading, text, command) {
  return (
    '<div class="banner banner-' +
    esc(tone || "neutral") +
    '"><div><strong>' +
    esc(heading) +
    "</strong><p>" +
    esc(text) +
    "</p></div>" +
    (command ? "<code>" + esc(command) + "</code>" : "") +
    "</div>"
  );
}

function loading(label) {
  view.innerHTML =
    '<div class="loading-box"><span class="spinner"></span><p>' +
    esc(label || "Loading…") +
    "</p></div>";
}

function notify(message) {
  const toast = document.getElementById("toast");
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => toast.classList.remove("show"), 3600);
}

function updateReviewBadge(count) {
  const n = Math.max(0, Number(count) || 0);
  state.liveReviewPending = n;
  const el = document.getElementById("review-nav-badge");
  if (!el) return;
  el.textContent = String(n);
  el.hidden = n <= 0;
}

function parseIndianDateTimeToIso(raw) {
  const text = String(raw || "").trim();
  if (!text) return "";
  if (/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}/.test(text)) {
    return text.replace(" ", "T");
  }
  const m = text.match(/^(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?:[\s,]+(\d{1,2}):(\d{2})(?:\s*(AM|PM))?)?$/i);
  if (!m) return null;
  const day = Number(m[1]);
  const month = Number(m[2]);
  const year = Number(m[3]);
  let hour = m[4] != null ? Number(m[4]) : 0;
  const minute = m[5] != null ? Number(m[5]) : 0;
  const meridiem = m[6] ? m[6].toUpperCase() : null;
  if (month < 1 || month > 12 || day < 1 || day > 31 || minute < 0 || minute > 59) return null;
  if (meridiem) {
    if (hour < 1 || hour > 12) return null;
    if (meridiem === "AM") hour = hour === 12 ? 0 : hour;
    else hour = hour === 12 ? 12 : hour + 12;
  } else if (hour < 0 || hour > 23) {
    return null;
  }
  const check = new Date(year, month - 1, day);
  if (check.getFullYear() !== year || check.getMonth() !== month - 1 || check.getDate() !== day) {
    return null;
  }
  const pad = (n) => String(n).padStart(2, "0");
  return `${year}-${pad(month)}-${pad(day)}T${pad(hour)}:${pad(minute)}`;
}

async function api(path, options) {
  const response = await fetch(path, options);
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw Error("The local server did not return valid JSON.");
  }
  if (!response.ok) throw Error(payload.error || "Request failed");
  return payload;
}

async function post(path, data) {
  return api(path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Maledis-Client": "fieldroom",
    },
    body: JSON.stringify(data),
  });
}

function params(data) {
  const p = new URLSearchParams(data);
  p.set("presentation", presentation.checked ? "true" : "false");
  return p.toString();
}

function eventOptions(selectedId) {
  return (state.bootstrap.events || [])
    .map(
      (e) =>
        '<option value="' +
        esc(e.id) +
        '"' +
        (e.id === selectedId ? " selected" : "") +
        ">" +
        esc(e.name) +
        "</option>",
    )
    .join("");
}

function changePage(page) {
  if (!["briefing", "classify", "replay", "sitrep", "review", "results"].includes(page)) {
    page = "classify";
  }
  state.page = page;
  state.playing = false;
  clearTimeout(state.timer);
  state.timer = null;
  document
    .querySelectorAll(".nav-tab")
    .forEach((b) => b.classList.toggle("active", b.dataset.page === page));
  document.getElementById("briefing-link")?.classList.toggle("active", page === "briefing");
  history.replaceState(null, "", "#" + page);
  window.scrollTo(0, 0);
  render();
}

/* --------------------------------------------------------- 01 Check a Post */
const HEAD_QUESTIONS = {
  informative: "Is this useful disaster info?",
  humanitarian: "What humanitarian need?",
  severity: "Visible damage level?",
  disaster_type: "What disaster type?",
};

function spotlightHtml(data) {
  if (!data?.available) {
    return (
      '<div class="card"><div class="spotlight-head"><h2>How MALEDIS checks a post</h2>' +
      badge("4 Checks", "primary") +
      "</div>" +
      '<p class="spotlight-copy">1. Classifies usefulness, humanitarian need, damage level, and disaster type.<br>' +
      "2. Searches the dated photo archive to catch recycled disaster photos.<br>" +
      "3. Flags uncertain predictions for human review instead of guessing.<br>" +
      "4. Highlights the exact words and image regions behind each answer.</p></div>"
    );
  }
  return (
    '<div class="card"><div class="spotlight-head"><h2>Real Example: Recycled Photo Caught</h2>' +
    badge("Flagged for Review", "bad") +
    "</div>" +
    '<div class="photo-pair">' +
    '<figure><img src="' + esc(data.current_image) + '" alt="Flood photo posted during Hurricane Maria">' +
    "<figcaption><b>" + esc(data.current_event) + "</b><span>" + esc(data.current_date) + "</span></figcaption></figure>" +
    '<figure><img src="' + esc(data.origin_image) + '" alt="Earlier flood photo from Hurricane Irma">' +
    "<figcaption><b>" + esc(data.origin_event) + "</b><span>" + esc(data.origin_date) + "</span></figcaption></figure>" +
    "</div>" +
    '<p class="spotlight-copy">The same flood photo appeared in <strong>Hurricane Irma</strong> 7 days before it was posted during <strong>Hurricane Maria</strong> (visual match score: ' +
    esc(64 - Number(data.phash_distance || 0)) +
    "/64). MALEDIS blocks recycled images from supporting report claims.</p>" +
    '<div class="spotlight-actions">' +
    '<button type="button" id="analyze-featured" class="btn btn-primary btn-sm">Run Live Check on This Case</button>' +
    '<button type="button" id="open-replay-btn" class="btn btn-sm">See in Event Timeline</button>' +
    "</div></div>"
  );
}

function classifyShell() {
  return (
    '<div class="page-head"><div><h1>Check a Disaster Post</h1>' +
    "<p>Paste crisis text, upload a photo, or click a demo preset below. MALEDIS classifies the post, checks whether the photo was reused from an earlier disaster, and explains what moved each answer.</p>" +
    "</div></div>" +
    '<div class="preset-bar"><span class="preset-label">Quick 1-click demos:</span>' +
    '<button type="button" class="preset-btn" data-preset="recycled">1. Recycled Flood Photo (Maria vs. Irma)</button>' +
    '<button type="button" class="preset-btn" data-preset="damage">2. Urgent Damage Report (Text)</button>' +
    '<button type="button" class="preset-btn" data-preset="irrelevant">3. Non-Disaster Tweet (Skipped Heads)</button>' +
    "</div>" +
    '<div class="classify-grid">' +
    '<form id="classify-form" class="card">' +
    '<div class="field"><label for="post-text">Post text (English)</label>' +
    '<textarea id="post-text" placeholder="Example: Bridge collapsed on Highway 10 after heavy flooding in San Juan, families need shelter and drinking water."></textarea></div>' +
    '<label class="upload-zone" id="upload-drop">' +
    '<input id="post-image" type="file" accept="image/jpeg,image/png,image/webp" />' +
    '<span id="upload-preview-host"></span>' +
    '<span class="upload-copy"><strong>Add a photo (optional)</strong><small>JPEG, PNG, or WebP up to 10 MB · Faces blurred automatically when Blur Faces is on</small></span>' +
    "</label>" +
    '<div class="context-grid">' +
    '<div class="field"><label for="context-event">Disaster event (optional, for photo-origin check)</label>' +
    '<select id="context-event"><option value="">No event context</option>' +
    eventOptions("") +
    "</select></div>" +
    '<div class="field"><label for="context-time">Post date &amp; time</label>' +
    '<input id="context-time" type="text" inputmode="numeric" value="25/09/2017 12:00" placeholder="DD/MM/YYYY HH:MM" /></div>' +
    "</div>" +
    '<div class="form-actions">' +
    '<span class="form-note">Runs 100% locally · Text-only, photo-only, or both supported</span>' +
    '<button class="btn btn-primary" type="submit" id="analyze-submit">Analyze Post</button>' +
    "</div></form>" +
    '<div id="featured-case">' + spotlightHtml(state.featuredCase) + "</div>" +
    "</div>" +
    '<div id="classify-output"></div>'
  );
}

function classifyOutput(result) {
  if (!result) return "";
  const reviewBtn =
    '<button type="button" id="open-live-review" class="btn btn-sm banner-action">Open in Human Review →</button>';
  let statusBanner = "";
  if (result.abstain) {
    statusBanner =
      '<div class="banner banner-warn"><div><strong>Needs Human Review — Model Abstained</strong><p>' +
      esc(plainReason(result.abstain_reason)) +
      ". Instead of guessing, MALEDIS automatically added this post to the Human Review queue.</p></div>" +
      (result.queued_for_review ? reviewBtn : "") +
      "</div>";
  } else if (result.queued_for_review) {
    const originInfo = plainOriginStatus(result.origin?.status);
    statusBanner =
      '<div class="banner banner-warn"><div><strong>Flagged Photo — Added to Human Review</strong><p>Classification cleared confidence thresholds (' +
      esc(result.model) +
      "), but the photo-origin check flagged this image (" +
      esc(originInfo.text) +
      "). Added automatically to Human Review.</p></div>" +
      reviewBtn +
      "</div>";
  } else {
    statusBanner = banner(
      "ok",
      "Confident Automated Classification",
      "All active predictions cleared confidence thresholds (" + esc(result.model) + ").",
    );
  }

  const langWarning = result.non_english
    ? banner(
        "warn",
        "Non-English text detected",
        "This model was trained on English crisis posts. Treat the predictions with extra care.",
      )
    : "";

  const answerCards = result.heads
    .map((head) => {
      const predicted = head.status === "predicted";
      const val = predicted
        ? head.label || "Undecided"
        : head.status === "gated"
          ? "Skipped (not disaster-related)"
          : "Needs a photo";
      const width = predicted ? Math.max(0, Math.min(100, Math.round(Number(head.probability) * 100))) : 0;
      return (
        '<div class="answer-card' +
        (predicted ? "" : " is-skipped") +
        '">' +
        '<span class="answer-q">' + esc(HEAD_QUESTIONS[head.key] || head.name) + "</span>" +
        '<div class="answer-val">' + esc(val) + "</div>" +
        '<div class="conf-row"><div class="conf-meta"><span>' +
        esc(head.name) +
        "</span><span>" +
        (predicted ? pct(head.probability) + " confidence" : "Not scored") +
        '</span></div><div class="conf-track"><i style="width:' +
        width +
        '%"></i></div></div></div>'
      );
    })
    .join("");

  const cleanedPost =
    result.text || result.image
      ? '<div class="card cleaned-post">' +
        (result.image ? '<img src="' + result.image + '" alt="Analyzed post image" />' : "") +
        "<div>" +
        badge("Cleaned Input (handles & URLs removed)", "neutral") +
        "<p>" +
        esc(result.text || "Photo-only post (no text provided).") +
        "</p></div></div>"
      : "";

  const originInfo = result.origin ? plainOriginStatus(result.origin.status) : null;
  const originCard = result.origin
    ? '<div class="card insight-card"><h3>Photo History Check (Provenance)</h3>' +
      badge(originInfo.text, originInfo.tone) +
      '<p style="margin:8px 0 0;font-size:0.86rem;color:var(--ink-muted)">' +
      (result.origin.event
        ? "Earliest indexed match: <strong>" +
          esc(result.origin.event) +
          "</strong> (" +
          esc(result.origin.date || "date unavailable") +
          ")."
        : "No earlier copy was found in the local dated disaster archive. Note: absence in this local archive does not prove novelty across the open web.") +
      "</p>" +
      (result.origin.image
        ? '<img class="origin-thumb" src="' + result.origin.image + '" alt="Earliest matching photo in archive" />'
        : "") +
      "</div>"
    : '<div class="card insight-card"><h3>Photo History Check (Provenance)</h3>' +
      badge("No photo uploaded", "neutral") +
      '<p style="margin:8px 0 0;font-size:0.86rem;color:var(--ink-muted)">Upload a disaster photo (or run the Recycled Photo demo) to check whether it appeared in an earlier disaster.</p></div>';

  const textPct = Math.round((result.modality?.text || 0) * 100);
  const imgPct = Math.round((result.modality?.image || 0) * 100);
  const balanceCard =
    '<div class="card insight-card"><h3>Text vs. Image Balance</h3>' +
    '<p style="margin:0;font-size:0.84rem;color:var(--ink-muted)">How much the model\'s fusion gate relied on the caption versus the photograph.</p>' +
    '<div class="balance-bar"><span class="balance-text" style="width:' +
    textPct +
    '%"></span><span class="balance-image" style="width:' +
    imgPct +
    '%"></span></div>' +
    '<div class="balance-legend"><span>Text: ' +
    textPct +
    "%</span><span>Image: " +
    imgPct +
    "%</span></div></div>";

  const predictedHeads = result.heads.filter((h) => h.status === "predicted");
  const xaiSection = predictedHeads.length
    ? '<div class="card xai-card"><div class="spotlight-head"><h2>Why did the AI decide this?</h2>' +
      badge("On-Demand Explainability", "primary") +
      "</div>" +
      '<p class="spotlight-copy" style="margin-bottom:8px">Click any decision below to highlight the exact words and photo regions that influenced the model.</p>' +
      '<div class="xai-pills" id="xai-pills">' +
      predictedHeads
        .map(
          (h) =>
            '<button type="button" class="xai-pill" data-explain-head="' +
            esc(h.key) +
            '">' +
            esc(h.name) +
            ": " +
            esc(h.label || "") +
            "</button>",
        )
        .join("") +
      '</div><div id="explain-output" aria-live="polite"></div></div>'
    : "";

  return (
    '<div class="verdict-wrap">' +
    '<div class="section-bar"><h2>Analysis Result</h2><span>Model: ' +
    esc(result.model) +
    (result.calibrated ? " · Calibrated probabilities" : " · Uncalibrated") +
    (result.device ? " · " + esc(deviceLabel(result.device)) : "") +
    "</span></div>" +
    statusBanner +
    langWarning +
    '<div class="answers-grid">' +
    answerCards +
    "</div>" +
    cleanedPost +
    '<div class="insights-grid">' +
    originCard +
    balanceCard +
    "</div>" +
    xaiSection +
    "</div>"
  );
}

function explanationHtml(result, headKey, classification) {
  if (!result) return "";
  const head = classification.heads.find((item) => item.key === headKey);
  const hasWords = Array.isArray(result.words) && result.words.length > 0;
  const hasImage = Boolean(result.heatmap);
  const max = Math.max(0.001, ...(result.words || []).map((w) => Math.abs(w.score)));

  const wordPanel = hasWords
    ? '<div class="xai-panel"><h4>Words that moved this answer</h4><div class="xai-word-flow">' +
      result.words
        .map((w) => {
          const alpha = Math.min(0.45, 0.08 + (0.37 * Math.abs(w.score)) / max).toFixed(3);
          const rgb = w.score < 0 ? "185,28,28" : "29,78,216";
          return (
            '<span class="xai-word" style="background:rgba(' +
            rgb +
            "," +
            alpha +
            ')" title="Attribution score: ' +
            esc(Number(w.score).toFixed(3)) +
            '">' +
            esc(w.text) +
            "</span>"
          );
        })
        .join(" ") +
      '</div><div class="xai-legend"><span><i class="swatch-pos"></i>Supported this answer</span><span><i class="swatch-neg"></i>Opposed this answer</span></div></div>'
    : "";

  const visualPanel = hasImage
    ? '<div class="xai-panel"><h4>Where the model looked in the photo</h4><div class="xai-images">' +
      (classification.image
        ? '<figure><img src="' + esc(classification.image) + '" alt="Original photo" /><figcaption>Original Photo</figcaption></figure>'
        : "") +
      '<figure><img src="' + esc(result.heatmap) + '" alt="AI focus heatmap" /><figcaption>Model Focus Map</figcaption></figure>' +
      '</div><p style="margin:8px 0 0;font-size:0.78rem;color:var(--ink-muted)">Warmer regions had stronger influence on this specific prediction.</p></div>'
    : "";

  return (
    '<div style="padding-top:4px">' +
    '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">' +
    badge(head?.name || displayName(headKey), "primary") +
    "<strong>" + esc(head?.label || "No label") + "</strong>" +
    '<span style="font-size:0.84rem;color:var(--ink-muted)">(' + pct(head?.probability) + " confidence)</span>" +
    "</div>" +
    '<div class="xai-body">' +
    (wordPanel || "") +
    (visualPanel || "") +
    (!wordPanel && !visualPanel
      ? '<p style="font-size:0.86rem;color:var(--ink-muted)">No word or image attribution is available for this decision.</p>'
      : "") +
    "</div>" +
    '<details class="xai-details"><summary>How this explanation works (technical note)</summary>' +
    "<p>" +
    (hasWords ? "Text highlights use signed Integrated Gradients (" + esc(result.steps || "—") + " steps). " : "") +
    (hasImage ? "Image overlays use Grad-CAM over the 14×14 CLIP ViT patch grid projected onto the photo. " : "") +
    "Explanations show what the model relied on—they do not prove factual truth.</p></details></div>"
  );
}

function bindXaiPills() {
  const host = document.getElementById("xai-pills");
  const out = document.getElementById("explain-output");
  if (!host || !out) return;

  const paintActive = () => {
    host.querySelectorAll("[data-explain-head]").forEach((btn) =>
      btn.classList.toggle("active", btn.dataset.explainHead === state.selectedXaiHead),
    );
    if (state.selectedXaiHead && state.explanations[state.selectedXaiHead]) {
      out.innerHTML = explanationHtml(
        state.explanations[state.selectedXaiHead],
        state.selectedXaiHead,
        state.classify,
      );
    }
  };

  host.querySelectorAll("[data-explain-head]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const head = btn.dataset.explainHead;
      state.selectedXaiHead = head;
      if (state.explanations[head]) {
        paintActive();
        return;
      }
      paintActive();
      out.innerHTML =
        '<div class="loading-box" style="padding:24px"><span class="spinner"></span><p>Computing explanation on ' +
        esc(deviceLabel(state.classify?.device)) +
        "…</p></div>";
      const token = state.classify.token;
      try {
        const res = await post("/api/explain", {
          token,
          head,
          presentation: presentation.checked,
        });
        if (state.classify?.token !== token) return;
        state.explanations[head] = res;
        paintActive();
      } catch (err) {
        out.innerHTML = banner("bad", "Could not compute explanation", err.message);
      }
    });
  });

  paintActive();
}

function bindClassifyOutputActions() {
  document.getElementById("open-live-review")?.addEventListener("click", () => {
    state.reviewSource = "live";
    state.reviewLens = "pending";
    changePage("review");
  });
}

async function runFeaturedInClassify() {
  const btn = document.getElementById("analyze-featured");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Running local model…";
  }
  const output = document.getElementById("classify-output");
  if (output) {
    output.innerHTML = '<div class="loading-box" style="padding:32px"><span class="spinner"></span><p>Analyzing Hurricane Maria / Irma flood case locally…</p></div>';
  }
  try {
    state.classify = await post("/api/featured-analysis", {
      presentation: presentation.checked,
    });
    if (state.classify.live_review_pending != null) {
      updateReviewBadge(state.classify.live_review_pending);
    }
    state.explanations = {};
    state.selectedXaiHead = null;
    if (output) {
      output.innerHTML = classifyOutput(state.classify);
      bindXaiPills();
      bindClassifyOutputActions();
      output.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  } catch (err) {
    notify(err.message);
    if (output) output.innerHTML = banner("bad", "Analysis failed", err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Run Live Check on This Case";
    }
  }
}

async function renderFeaturedCase() {
  const host = document.getElementById("featured-case");
  if (!host) return;
  if (!state.featuredCase) {
    try {
      state.featuredCase = await api("/api/featured-case");
    } catch {
      state.featuredCase = { available: false };
    }
  }
  if (state.page !== "classify" || !host.isConnected) return;
  host.innerHTML = spotlightHtml(state.featuredCase);
  host.querySelector("#analyze-featured")?.addEventListener("click", runFeaturedInClassify);
  host.querySelector("#open-replay-btn")?.addEventListener("click", () => changePage("replay"));
}

function bindClassify() {
  const form = document.getElementById("classify-form");
  const fileInput = document.getElementById("post-image");
  const drop = document.getElementById("upload-drop");
  const previewHost = document.getElementById("upload-preview-host");

  fileInput.addEventListener("change", () => {
    const f = fileInput.files[0];
    if (f) {
      drop.classList.add("has-image");
      drop.querySelector("strong").textContent = f.name;
      drop.querySelector("small").textContent = Math.round(f.size / 1024) + " KB ready for analysis";
      const reader = new FileReader();
      reader.onload = () => {
        state.stagedImageDataUrl = String(reader.result);
        previewHost.innerHTML = '<img class="upload-preview" src="' + esc(state.stagedImageDataUrl) + '" alt="Selected upload preview" />';
      };
      reader.readAsDataURL(f);
    } else {
      drop.classList.remove("has-image");
      drop.querySelector("strong").textContent = "Add a photo (optional)";
      drop.querySelector("small").textContent = "JPEG, PNG, or WebP up to 10 MB";
      previewHost.innerHTML = "";
      state.stagedImageDataUrl = null;
    }
  });

  async function submitClassify(textOverride, eventOverride, timeOverride, clearImage) {
    if (textOverride != null) document.getElementById("post-text").value = textOverride;
    if (eventOverride != null) document.getElementById("context-event").value = eventOverride;
    if (timeOverride != null) document.getElementById("context-time").value = timeOverride;
    if (clearImage) {
      fileInput.value = "";
      fileInput.dispatchEvent(new Event("change"));
    }

    const selected = fileInput.files[0];
    if (selected && selected.size > 10 * 1024 * 1024) {
      notify("Image exceeds the 10 MB upload limit.");
      return;
    }
    let image = null;
    if (selected) {
      image = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result).split(",")[1]);
        reader.onerror = reject;
        reader.readAsDataURL(selected);
      });
    }

    const rawTime = document.getElementById("context-time").value;
    const isoTime = parseIndianDateTimeToIso(rawTime);
    if (rawTime.trim() && isoTime === null) {
      notify("Enter date & time in DD/MM/YYYY HH:MM format (e.g. 25/09/2017 12:00).");
      return;
    }

    const btn = document.getElementById("analyze-submit");
    const output = document.getElementById("classify-output");
    btn.disabled = true;
    btn.textContent = "Analyzing…";
    output.innerHTML = '<div class="loading-box" style="padding:32px"><span class="spinner"></span><p>Running local multimodal classifier…</p></div>';
    try {
      state.classify = await post("/api/classify", {
        text: document.getElementById("post-text").value,
        image,
        filename: selected ? selected.name : null,
        event: document.getElementById("context-event").value,
        time: isoTime,
        presentation: presentation.checked,
      });
      if (state.classify.live_review_pending != null) {
        updateReviewBadge(state.classify.live_review_pending);
      }
      state.explanations = {};
      state.selectedXaiHead = null;
      output.innerHTML = classifyOutput(state.classify);
      bindXaiPills();
      bindClassifyOutputActions();
      output.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      notify(err.message);
      output.innerHTML = banner("bad", "Could not analyze post", err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Analyze Post";
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    submitClassify(null, null, null, false);
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const kind = btn.dataset.preset;
      if (kind === "recycled") {
        runFeaturedInClassify();
      } else if (kind === "damage") {
        submitClassify(
          "Severe flooding washed out the main bridge near San Juan after Hurricane Maria. Families on rooftops urgently need rescue boats and drinking water.",
          "hurricane_maria",
          "22/09/2017 14:30",
          true,
        );
      } else if (kind === "irrelevant") {
        submitClassify(
          "Just finished making homemade pasta and watching the football match tonight, what a great weekend!",
          "",
          "25/09/2017 12:00",
          true,
        );
      }
    });
  });

  if (state.classify) {
    document.getElementById("classify-output").innerHTML = classifyOutput(state.classify);
    bindXaiPills();
    bindClassifyOutputActions();
  }
}

/* --------------------------------------------------------- Guided Demo */
const DEMO_STEPS = [
  { title: "Recycled Photo", sub: "Catch reused imagery" },
  { title: "Live AI Check", sub: "4 decisions + abstention" },
  { title: "Report Fact-Check", sub: "5 automatic gates" },
  { title: "Honest Accuracy", sub: "3-seed official test" },
];

function briefingModelHtml(result) {
  if (!result) {
    return (
      '<div class="card-subtle" style="text-align:center;padding:28px 18px">' +
      "<strong>Ready to run locally</strong>" +
      '<p style="margin:6px 0 0;font-size:0.86rem;color:var(--ink-muted)">Click <b>Run This Case Live</b> to run the pinned Hurricane Maria flood post through the 4-head classifier and photo-origin check.</p></div>'
    );
  }
  const tiles = result.heads
    .map((h) => {
      const predicted = h.status === "predicted";
      return (
        '<div class="answer-card' + (predicted ? "" : " is-skipped") + '">' +
        '<span class="answer-q">' + esc(h.name) + "</span>" +
        '<div class="answer-val">' +
        esc(predicted ? h.label || "Undecided" : h.status === "gated" ? "Skipped" : "Needs photo") +
        "</div>" +
        '<span style="font-size:0.76rem;color:var(--ink-muted)">' +
        (predicted ? pct(h.probability) + " confidence" : "Not scored") +
        "</span></div>"
      );
    })
    .join("");
  const origin = result.origin ? plainOriginStatus(result.origin.status) : null;
  return (
    (result.abstain
      ? banner("warn", "Model Abstained — Sent to Human Review", plainReason(result.abstain_reason))
      : banner("ok", "Automated Classification Returned", result.model)) +
    '<div class="answers-grid" style="grid-template-columns:repeat(2,minmax(0,1fr))">' +
    tiles +
    "</div>" +
    (origin
      ? '<div class="card-subtle">' +
        badge(origin.text, origin.tone) +
        '<p style="margin:6px 0 0;font-size:0.84rem;color:var(--ink-muted)">' +
        esc(result.origin.event ? "Earlier match found in " + result.origin.event : "No earlier indexed match") +
        "</p></div>"
      : "")
  );
}

function briefingHtml(caseData, sitrep) {
  const step = state.briefingStep;
  const hasCase = Boolean(caseData?.available);
  const sentences = sitrep?.available ? sitrep.sentences : [];
  const accepted = sentences.find((s) => s.accepted && s.id === "S3") || sentences.find((s) => s.accepted);
  const rejected =
    sentences.find((s) => !s.accepted && s.failed_gates?.some((g) => g.name === "number")) ||
    sentences.find((s) => !s.accepted);
  const metrics = state.bootstrap.headline_metrics || [];

  const stepper =
    '<div class="stepper" role="tablist" aria-label="Guided demo steps">' +
    DEMO_STEPS.map(
      (s, i) =>
        '<button type="button" class="step-btn' +
        (step === i ? " active" : "") +
        '" data-briefing-step="' +
        i +
        '"><span class="step-num">' +
        (i + 1) +
        '</span><span class="step-label"><strong>' +
        esc(s.title) +
        "</strong><small>" +
        esc(s.sub) +
        "</small></span></button>",
    ).join("") +
    "</div>";

  let stage = "";
  if (step === 0) {
    const photos = hasCase
      ? '<div class="photo-pair">' +
        '<figure><img src="' + esc(caseData.current_image) + '" alt="Hurricane Maria flood photo"><figcaption><b>Hurricane Maria</b><span>' + esc(caseData.current_date) + "</span></figcaption></figure>" +
        '<figure><img src="' + esc(caseData.origin_image) + '" alt="Hurricane Irma flood photo"><figcaption><b>Hurricane Irma</b><span>' + esc(caseData.origin_date) + "</span></figcaption></figure>" +
        "</div>"
      : '<div class="photo-missing">Pinned flood photo pair unavailable on this machine.</div>';
    stage =
      '<div class="demo-stage"><div>' +
      badge("Step 1 of 4 · Novelty #1", "primary") +
      "<h2>One flood photo, two different disasters.</h2>" +
      "<p>During crises, people frequently repost dramatic photos from earlier disasters. A normal classifier only reads the image and labels it as severe flood damage.</p>" +
      "<p>MALEDIS compares every photo against a dated local archive using perceptual hashing + CLIP embeddings and event onset dates—catching that this Maria post reused a photo seen 7 days earlier in Hurricane Irma.</p>" +
      '<div class="demo-callout"><strong>Key point for evaluators:</strong> Recycled photos are automatically blocked from supporting claims in situation reports.</div>' +
      "</div><div>" +
      photos +
      '<div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px">' +
      badge("7 days between indexed appearances", "bad") +
      '<span style="font-size:0.8rem;color:var(--ink-muted)">Faces blurred automatically</span>' +
      "</div></div></div>";
  } else if (step === 1) {
    stage =
      '<div class="demo-stage"><div>' +
      badge("Step 2 of 4 · Live Inference", "primary") +
      "<h2>Four decisions, plus honest uncertainty.</h2>" +
      "<p>Run this exact Hurricane Maria post through our trained multimodal model (BERTweet + frozen CLIP ViT-B/16) live on this laptop.</p>" +
      "<p>Instead of forcing a guess on borderline posts, calibrated abstention routes uncertain outputs to a human reviewer.</p>" +
      '<div style="margin-top:14px"><button type="button" id="briefing-run" class="btn btn-primary"' +
      (hasCase ? "" : " disabled") +
      ">Run This Case Live</button></div>" +
      '<p style="font-size:0.78rem;margin-top:8px">First run loads cached weights (~5–10 s on CPU; faster on GPU).</p>' +
      '</div><div id="briefing-model-output">' +
      briefingModelHtml(state.briefingAnalysis) +
      "</div></div>";
  } else if (step === 2) {
    stage =
      '<div class="demo-stage"><div>' +
      badge("Step 3 of 4 · Novelty #2", "primary") +
      "<h2>Every generated report sentence must pass 5 checks.</h2>" +
      "<p>When an LLM writes a disaster situation report, it can hallucinate numbers or exaggerate damage. MALEDIS runs every drafted sentence through 5 automatic gates: <strong>Citations, Photo Origin, Evidence Support (NLI), Label Match, and Number Check</strong>.</p>" +
      '<div class="demo-callout"><strong>Transparency rule:</strong> Blocked sentences are kept visible in red so humans can audit both the LLM and the verifier.</div>' +
      '<div style="margin-top:14px;display:flex;gap:12px;align-items:center">' +
      '<strong style="font-size:1.8rem;font-family:var(--font-mono);color:var(--primary)">' +
      (sitrep?.available ? pct(sitrep.rates.final) : "—") +
      '</strong><span style="font-size:0.84rem;color:var(--ink-muted)">of original draft claims cleared automatic checks in this Maria window (not human-rated accuracy).</span></div>' +
      '</div><div class="demo-claims">' +
      '<div class="demo-claim-box ok">' +
      badge("Approved Claim · " + (accepted?.id || "—"), "ok") +
      "<p>" + esc(accepted?.text || "No accepted claim in this window.") + "</p>" +
      "<small>Supported by cited post: " + esc((accepted?.citations || []).join(", ") || "None") + "</small></div>" +
      '<div class="demo-claim-box bad">' +
      badge("Blocked Claim · " + (rejected?.id || "—"), "bad") +
      "<p>" + esc(rejected?.text || "No blocked claim in this window.") + "</p>" +
      "<small>Reason stopped: " +
      esc(
        rejected?.failed_gates?.some((g) => g.name === "number")
          ? "Number accuracy check failed — the cited posts do not mention that number."
          : "Automatic evidence check did not support this claim.",
      ) +
      "</small></div></div></div>";
  } else {
    const bars = metrics
      .map((m) => {
        const val = Number(m.value);
        const w = Math.max(0, Math.min(100, val * 100)).toFixed(1);
        return (
          '<div class="score-row' + (val < 0.5 ? " weak" : "") + '">' +
          '<div class="score-row-top"><span>' + esc(m.label) + "</span><strong>" + esc(val.toFixed(3)) + "</strong></div>" +
          '<div class="score-track"><i style="width:' + w + '%"></i></div></div>'
        );
      })
      .join("");
    stage =
      '<div class="demo-stage"><div>' +
      badge("Step 4 of 4 · Evaluation", "primary") +
      "<h2>Strong on triage, honest about what is still hard.</h2>" +
      "<p>These are official held-out test Macro-F1 scores averaged across <strong>3 independent seeds</strong> trained on Kaggle Tesla T4 GPUs with a leakage-free unified split.</p>" +
      "<p>Informativeness, Disaster Type, and Humanitarian triage are strong; <strong>Damage Severity (DMD)</strong> is the weakest head and should not drive unattended decisions.</p>" +
      '<div style="margin-top:14px"><button type="button" id="demo-open-results" class="btn btn-primary">Open Full Accuracy Reports</button></div>' +
      '</div><div class="card-subtle"><div class="score-bars">' +
      bars +
      '</div><p style="margin:12px 0 0;font-size:0.78rem;color:var(--ink-muted)">Scale: 0.0 to 1.0 Macro-F1 (higher is better; unweighted across classes).</p></div></div>';
  }

  return (
    '<div class="page-head"><div><h1>Guided Evaluator Demo</h1>' +
    "<p>A 4-step walkthrough of what MALEDIS does, why it is different from a plain classifier, and how it performed on official test sets. Use ← / → arrow keys or click a step.</p>" +
    "</div></div>" +
    stepper +
    '<div class="card">' +
    stage +
    '<div class="demo-footer">' +
    '<button type="button" class="btn" id="demo-prev"' + (step === 0 ? " disabled" : "") + ">← Previous</button>" +
    '<div style="display:flex;gap:8px;flex-wrap:wrap">' +
    '<button type="button" class="btn btn-sm" data-goto="classify">Try a Post</button>' +
    '<button type="button" class="btn btn-sm" data-goto="sitrep">Verified Reports</button>' +
    '<button type="button" class="btn btn-sm" data-goto="results">Model Accuracy</button>' +
    "</div>" +
    '<button type="button" class="btn btn-primary" id="demo-next">' +
    (step === 3 ? "Start Trying Posts →" : "Next Step →") +
    "</button></div></div>"
  );
}

async function runBriefingCase() {
  const btn = document.getElementById("briefing-run");
  if (!btn) return;
  btn.disabled = true;
  btn.textContent = "Running local model…";
  try {
    state.briefingAnalysis = await post("/api/featured-analysis", {
      presentation: presentation.checked,
    });
    if (state.briefingAnalysis.live_review_pending != null) {
      updateReviewBadge(state.briefingAnalysis.live_review_pending);
    }
    state.classify = state.briefingAnalysis;
    state.explanations = {};
    const out = document.getElementById("briefing-model-output");
    if (out) out.innerHTML = briefingModelHtml(state.briefingAnalysis);
  } catch (err) {
    notify(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run This Case Live";
  }
}

async function renderBriefing() {
  const version = ++requestVersion;
  loading("Loading guided demo…");
  try {
    const [caseData, sitrep] = await Promise.all([
      state.featuredCase || api("/api/featured-case"),
      state.briefingSitrep || api("/api/sitrep?" + params({ event: "hurricane_maria", window: 2 })),
    ]);
    if (version !== requestVersion) return;
    state.featuredCase = caseData;
    state.briefingSitrep = sitrep;

    const paint = () => {
      view.innerHTML = briefingHtml(caseData, sitrep);
      document.querySelectorAll("[data-briefing-step]").forEach((b) =>
        b.addEventListener("click", () => {
          state.briefingStep = Number(b.dataset.briefingStep);
          paint();
        }),
      );
      document.getElementById("demo-prev")?.addEventListener("click", () => {
        if (state.briefingStep > 0) {
          state.briefingStep -= 1;
          paint();
        }
      });
      document.getElementById("demo-next")?.addEventListener("click", () => {
        if (state.briefingStep < 3) {
          state.briefingStep += 1;
          paint();
        } else {
          changePage("classify");
        }
      });
      document.getElementById("briefing-run")?.addEventListener("click", runBriefingCase);
      document.getElementById("demo-open-results")?.addEventListener("click", () => changePage("results"));
      document.querySelectorAll("[data-goto]").forEach((b) =>
        b.addEventListener("click", () => changePage(b.dataset.goto)),
      );
    };
    paint();
  } catch (err) {
    view.innerHTML = banner("bad", "Could not load guided demo", err.message);
  }
}

/* --------------------------------------------------------- 02 Event Timeline */
function replayHtml(data) {
  if (!data.available) {
    return (
      '<div class="page-head"><div><h1>Event Timeline</h1></div></div>' +
      banner("warn", "Event timeline unavailable", data.message, data.command)
    );
  }
  const maximum = Math.max(1, ...data.timeline.map((w) => w.count));
  const bars = data.timeline
    .map(
      (w, i) =>
        '<button type="button" class="' +
        (i === data.window ? "active" : w.recycled ? "recycled" : "") +
        '" data-window="' +
        i +
        '" title="' +
        esc(w.date) +
        " · " +
        fmt(w.count) +
        ' posts" style="height:' +
        Math.max(5, Math.round((w.count / maximum) * 100)) +
        '%" aria-label="Time window ' +
        (i + 1) +
        '"></button>',
    )
    .join("");

  const feed = data.feed
    .map((card) => {
      const originInfo = plainOriginStatus(card.status);
      return (
        '<article class="feed-card' + (card.recycled ? " recycled" : "") + '">' +
        '<div class="feed-photo">' +
        (card.image ? '<img src="' + card.image + '" alt="Disaster post photo" />' : '<div class="photo-missing">No photo</div>') +
        "</div>" +
        '<div class="feed-copy"><div class="meta">' + esc(card.time) + " UTC</div>" +
        "<p>" + esc(card.text) + "</p>" +
        '<div class="badges">' +
        badge(card.category, "neutral") +
        (card.severity ? badge(card.severity, card.severity === "Severe damage" ? "warn" : "neutral") : "") +
        badge(originInfo.text, card.recycled ? "bad" : originInfo.tone) +
        "</div></div>" +
        (card.recycled
          ? '<div class="origin-compare">' +
            (card.origin_image ? '<img src="' + card.origin_image + '" alt="Earlier disaster photo" />' : "") +
            "<strong>Earlier match:</strong><br>" +
            esc(card.origin_event || "Unknown event") +
            "<br>" +
            esc(card.origin_date || "Date unknown") +
            "</div>"
          : "") +
        "</article>"
      );
    })
    .join("");

  return (
    '<div class="page-head"><div><h1>Event Timeline</h1>' +
    "<p>Watch how a disaster unfolds across time windows. Red bars mark windows where MALEDIS caught recycled photos from earlier events.</p>" +
    "</div></div>" +
    '<div class="card">' +
    '<div class="timeline-controls">' +
    '<div class="field" style="margin:0"><label for="replay-event">Disaster event</label><select id="replay-event">' +
    eventOptions(state.event) +
    "</select></div>" +
    '<div class="field" style="margin:0"><label for="replay-window">Time window ' +
    (data.window + 1) + " of " + data.window_count + " (" + esc(data.start) + " → " + esc(data.end) + ")" +
    '</label><input id="replay-window" type="range" min="0" max="' + (data.window_count - 1) + '" value="' + data.window + '" /></div>' +
    '<div class="transport-row">' +
    '<button type="button" class="btn btn-primary btn-sm" id="play-button">' + (state.playing ? "Pause" : "Play") + "</button>" +
    '<div class="segmented">' +
    [1, 2, 3].map((s) => '<button type="button" data-speed="' + s + '" class="' + (state.speed === s ? "active" : "") + '">' + s + "×</button>").join("") +
    "</div></div></div>" +
    '<div class="timeline-bars">' + bars + "</div>" +
    '<div class="timeline-dates"><span>' + esc(data.timeline[0].date) + "</span><span>Blue = normal window · Red = recycled photo caught</span><span>" + esc(data.timeline[data.timeline.length - 1].date) + "</span></div>" +
    "</div>" +
    '<div class="kpi-grid">' +
    '<div class="kpi-card"><small>Posts in Window</small><strong>' + fmt(data.counts.posts) + "</strong></div>" +
    '<div class="kpi-card is-ok"><small>Useful Info</small><strong>' + (data.counts.informative == null ? "—" : fmt(data.counts.informative)) + "</strong></div>" +
    '<div class="kpi-card is-bad"><small>Recycled Photos</small><strong>' + (data.counts.recycled == null ? "—" : fmt(data.counts.recycled)) + "</strong></div>" +
    '<div class="kpi-card is-warn"><small>Sent to Review</small><strong>' + (data.counts.review == null ? "—" : fmt(data.counts.review)) + "</strong></div>" +
    "</div>" +
    '<div class="feed-toolbar"><h2 style="margin:0;font-size:1.05rem">Posts in this window (' + fmt(data.feed_count) + ")</h2>" +
    '<div class="segmented">' +
    '<button type="button" data-lens="all" class="' + (state.lens === "all" ? "active" : "") + '">All Posts</button>' +
    '<button type="button" data-lens="flagged" class="' + (state.lens === "flagged" ? "active" : "") + '">Recycled / Flagged</button>' +
    '<button type="button" data-lens="severe" class="' + (state.lens === "severe" ? "active" : "") + '">Severe Damage</button>' +
    "</div></div>" +
    '<div class="feed-list">' +
    (feed || banner("neutral", "No posts match this filter", "Try another time window or switch back to All Posts.")) +
    "</div>"
  );
}

function schedulePlayback() {
  clearTimeout(state.timer);
  state.timer = null;
  if (!state.playing || state.page !== "replay") return;
  state.timer = setTimeout(() => {
    if (!state.playing || state.page !== "replay") return;
    const chosen = state.bootstrap.events.find((e) => e.id === state.event);
    const totalWindows = state.replayWindowCount || chosen?.windows || 1;
    state.window = (state.window + 1) % totalWindows;
    renderReplay();
  }, 1100 / state.speed);
}

async function renderReplay() {
  const version = ++requestVersion;
  const y = window.scrollY;
  clearTimeout(state.timer);
  state.timer = null;
  if (!view.querySelector("#replay-event")) {
    loading("Loading event timeline…");
  }
  const cacheKey = `${state.event}|${state.window}|${state.lens}|${presentation.checked}`;
  try {
    let data = state.replayCache.get(cacheKey);
    if (!data) {
      data = await api("/api/replay?" + params({ event: state.event, window: state.window, lens: state.lens }));
      if (version !== requestVersion) return;
      state.replayCache.set(cacheKey, data);
      if (state.replayCache.size > 64) {
        state.replayCache.delete(state.replayCache.keys().next().value);
      }
    }
    if (version !== requestVersion) return;
    state.replayWindowCount = data.window_count || 1;
    view.innerHTML = replayHtml(data);
    if (y > 200) window.scrollTo(0, y);

    document.getElementById("replay-event")?.addEventListener("change", (e) => {
      state.event = e.target.value;
      state.window = 0;
      renderReplay();
    });
    document.getElementById("replay-window")?.addEventListener("change", (e) => {
      state.window = Number(e.target.value);
      renderReplay();
    });
    document.querySelectorAll("[data-window]").forEach((b) =>
      b.addEventListener("click", () => {
        state.window = Number(b.dataset.window);
        renderReplay();
      }),
    );
    document.querySelectorAll("[data-lens]").forEach((b) =>
      b.addEventListener("click", () => {
        state.lens = b.dataset.lens;
        renderReplay();
      }),
    );
    document.querySelectorAll("[data-speed]").forEach((b) =>
      b.addEventListener("click", () => {
        state.speed = Number(b.dataset.speed);
        document
          .querySelectorAll("[data-speed]")
          .forEach((btn) => btn.classList.toggle("active", Number(btn.dataset.speed) === state.speed));
        if (state.playing) schedulePlayback();
      }),
    );
    document.getElementById("play-button")?.addEventListener("click", () => {
      state.playing = !state.playing;
      const pb = document.getElementById("play-button");
      if (pb) pb.textContent = state.playing ? "Pause" : "Play";
      if (state.playing) {
        schedulePlayback();
      } else {
        clearTimeout(state.timer);
        state.timer = null;
      }
    });

    if (state.playing && state.page === "replay") {
      schedulePlayback();
    }
  } catch (err) {
    if (version !== requestVersion) return;
    state.playing = false;
    clearTimeout(state.timer);
    state.timer = null;
    view.innerHTML = banner("bad", "Could not load event timeline", err.message);
  }
}

/* --------------------------------------------------------- 03 Verified Reports */
function claimHtml(s) {
  return (
    '<article class="claim-card' + (s.accepted ? "" : " rejected") + '">' +
    '<div class="claim-head"><span class="claim-id">' + esc(s.id) + "</span>" +
    badge(s.accepted ? "Approved" : "Blocked", s.accepted ? "ok" : "bad") +
    "</div><p>" + esc(s.text) + "</p>" +
    (s.accepted
      ? (s.citations || [])
          .map((pid) => '<button type="button" class="cite-btn" data-citation="' + esc(pid) + '">Inspect ' + esc(pid) + "</button>")
          .join("")
      : '<div class="badges">' +
        (s.failed_gates || [])
          .map((g) => badge(plainGateLabel(g.name) + ": " + g.detail, "bad"))
          .join("") +
        "</div>") +
    '<div class="citation-host"></div></article>'
  );
}

function sitrepHtml(data) {
  const accepted = data.available ? data.sentences.filter((s) => s.accepted) : [];
  const rejected = data.available ? data.sentences.filter((s) => !s.accepted) : [];
  const originalCount = data.available ? data.sentences.filter((s) => Number(s.round) === 0).length : 0;

  const controls =
    '<div class="card">' +
    '<div class="context-grid">' +
    '<div class="field" style="margin:0"><label for="sitrep-event">Disaster event</label><select id="sitrep-event">' +
    eventOptions(state.event) +
    "</select></div>" +
    (data.available
      ? '<div class="field" style="margin:0"><label for="sitrep-window">Report window ' +
        (data.window + 1) + " of " + data.window_count + " (" + esc(data.date) + ")" +
        '</label><input id="sitrep-window" type="range" min="0" max="' + (data.window_count - 1) + '" value="' + data.window + '" /></div>'
      : "<div></div>") +
    "</div>" +
    '<div class="checks-strip">' +
    badge("1. Citation Check", "neutral") +
    badge("2. No Recycled Photos", "neutral") +
    badge("3. Evidence Support (NLI)", "neutral") +
    badge("4. Label Match", "neutral") +
    badge("5. Number Check", "neutral") +
    "</div>" +
    (data.available
      ? '<p style="margin:10px 0 0;font-size:0.8rem;color:var(--ink-muted)">' + esc(data.verification_note) + "</p>"
      : "") +
    "</div>";

  const verdict = data.available
    ? '<aside class="verdict-box"><small>AUTOMATIC EVIDENCE CHECK (NOT HUMAN-RATED)</small>' +
      '<div class="verdict-big">' + pct(data.rates.final) + "</div>" +
      '<div class="verdict-mini"><div><b>' + originalCount + "</b><span>Drafted</span></div>" +
      "<div><b>" + accepted.length + "</b><span>Approved</span></div>" +
      "<div><b>" + rejected.length + "</b><span>Blocked</span></div></div></aside>"
    : '<aside class="verdict-box"><small>REPORT STATUS</small><div class="verdict-big">—</div><small>Not generated for this event yet.</small></aside>';

  const observations =
    data.system_lines && data.system_lines.length
      ? '<div class="card"><h2 style="margin:0;font-size:0.98rem">Code-Computed Counts (never generated by LLM)</h2><ul class="obs-list">' +
        data.system_lines.map((l) => "<li>" + esc(l) + "</li>").join("") +
        "</ul></div>"
      : "";

  let body = "";
  if (!data.available) {
    body = banner("warn", "Verified report not generated for this event", data.message, data.command) + observations;
  } else {
    body =
      observations +
      (data.generation_failures
        ? banner("warn", "Some generation calls failed", (data.generation_errors || []).join("; "))
        : "") +
      '<div class="claims-columns">' +
      '<div><div class="section-bar" style="margin-top:0"><h2>Approved Claims (' + accepted.length + ')</h2><span>Click a badge to view the source post</span></div>' +
      (accepted.length
        ? accepted.map((s) => claimHtml(s)).join("")
        : banner("neutral", "No claims approved", "No generated sentence cleared all 5 checks in this window.")) +
      "</div>" +
      '<div><div class="section-bar" style="margin-top:0"><h2>Blocked Claims (' + rejected.length + ')</h2><span>Kept visible for auditability</span></div>' +
      (rejected.length
        ? rejected.map((s) => claimHtml(s)).join("")
        : banner("ok", "No blocked claims", "All drafted claims passed verification in this window.")) +
      "</div></div>";
  }

  return (
    '<div class="page-head"><div><h1>Verified Situation Reports</h1>' +
    "<p>Every sentence drafted by Qwen2.5-7B must pass 5 automatic verification checks against cited posts. Blocked sentences remain visible so evaluators can inspect what was caught.</p>" +
    "</div></div>" +
    '<div class="sitrep-top">' + controls + verdict + "</div>" +
    body
  );
}

async function renderSitrep() {
  const version = ++requestVersion;
  if (!view.querySelector("#sitrep-event")) {
    loading("Loading verified report…");
  }
  try {
    const data = await api("/api/sitrep?" + params({ event: state.event, window: state.sitrepWindow }));
    if (version !== requestVersion) return;
    view.innerHTML = sitrepHtml(data);

    document.getElementById("sitrep-event")?.addEventListener("change", (e) => {
      state.event = e.target.value;
      state.sitrepWindow = e.target.value === "hurricane_maria" ? 2 : 0;
      renderSitrep();
    });
    document.getElementById("sitrep-window")?.addEventListener("change", (e) => {
      state.sitrepWindow = Number(e.target.value);
      renderSitrep();
    });
    document.querySelectorAll("[data-citation]").forEach((b) =>
      b.addEventListener("click", () => {
        const row = data.citations[b.dataset.citation];
        const host = b.closest(".claim-card").querySelector(".citation-host");
        if (host.dataset.open === b.dataset.citation) {
          host.innerHTML = "";
          host.dataset.open = "";
          return;
        }
        host.dataset.open = b.dataset.citation;
        host.innerHTML =
          '<div class="citation-detail">' +
          (row?.image ? '<img src="' + row.image + '" alt="Cited source post photo" />' : "") +
          "<div><strong>Source Post " + esc(b.dataset.citation) + "</strong><p style='margin:4px 0 0'>" +
          esc(row?.text || "Source post unavailable") +
          "</p></div></div>";
      }),
    );
  } catch (err) {
    view.innerHTML = banner("bad", "Could not load verified report", err.message);
  }
}

/* --------------------------------------------------------- 04 Human Review */
function reviewHtml(data) {
  const isLive = state.reviewSource === "live";
  const pendingCount = state.liveReviewPending;
  const inReviewedView = ["reviewed", "approved", "dismissed"].includes(state.reviewLens);
  const cards = data.items
    .map((item) => {
      const cardTone =
        item.decision === "confirm"
          ? " is-approved"
          : item.decision === "dismiss"
            ? " is-dismissed"
            : "";
      const decisionBadge =
        item.decision === "confirm"
          ? badge("Approved", "ok")
          : item.decision === "dismiss"
            ? badge("Not Approved", "bad")
            : badge("Saved: " + displayName(item.decision), "neutral");
      return (
        '<article class="review-card' + cardTone + '">' +
        (item.image ? '<img src="' + item.image + '" alt="Flagged post photo" />' : '<div class="photo-missing">No photo</div>') +
        '<div class="review-copy">' +
        '<div class="badges">' + badge(item.event, "neutral") + badge(plainReason(item.reason), "warn") + "</div>" +
        "<p>" + esc(item.text) + "</p>" +
        "</div>" +
        '<div class="review-actions">' +
        (item.decision
          ? decisionBadge
          : '<button type="button" class="btn btn-ok btn-sm" data-token="' + esc(item.token) + '" data-decision="confirm">Approve</button>' +
            '<button type="button" class="btn btn-sm" data-token="' + esc(item.token) + '" data-decision="dismiss">Dismiss</button>') +
        "</div></article>"
      );
    })
    .join("");

  let emptyState = banner("ok", "Queue clear", "No items match this filter.");
  if (isLive && data.total === 0) {
    emptyState =
      '<div class="card review-empty">' +
      "<h3>No posts from Check a Post yet</h3>" +
      "<p>Any post analyzed in <strong>Check a Post</strong> where the classifier abstains or where the photo-origin check flags a recycled or uncertain image is automatically added here.</p>" +
      '<button type="button" id="goto-classify-from-review" class="btn btn-primary btn-sm">Go to Check a Post</button>' +
      "</div>";
  } else if (state.reviewLens === "approved") {
    emptyState = banner("neutral", "No approved items yet", "Posts you approve in Human Review will appear here.");
  } else if (state.reviewLens === "dismissed") {
    emptyState = banner("neutral", "No dismissed items yet", "Posts you dismiss (mark not approved) will appear here.");
  } else if (state.reviewLens === "reviewed") {
    emptyState = banner("neutral", "No reviewed items yet", "Approve or dismiss a waiting post to see your decision history here.");
  }

  const reviewedSubbar = inReviewedView
    ? '<div class="reviewed-subbar">' +
      '<span style="font-size:0.82rem;font-weight:600;color:var(--ink-muted)">Filter reviewed decisions:</span>' +
      '<div class="segmented">' +
      '<button type="button" data-review-lens="reviewed" class="' + (state.reviewLens === "reviewed" ? "active" : "") + '">All Reviewed (' + fmt(data.reviewed) + ")</button>" +
      '<button type="button" data-review-lens="approved" class="' + (state.reviewLens === "approved" ? "active" : "") + '">Approved (' + fmt(data.approved) + ")</button>" +
      '<button type="button" data-review-lens="dismissed" class="' + (state.reviewLens === "dismissed" ? "active" : "") + '">Not Approved (' + fmt(data.dismissed) + ")</button>" +
      "</div></div>"
    : "";

  return (
    '<div class="page-head"><div><h1>Human Review Queue</h1>' +
    "<p>Switch between live posts flagged in <strong>Check a Post</strong> and archived abstentions from offline <strong>Classifier Predictions</strong>. Decisions are saved locally.</p>" +
    "</div></div>" +
    '<div class="preset-switcher">' +
    '<div class="preset-tabs" role="tablist" aria-label="Human review queue source">' +
    '<button type="button" class="preset-tab' + (isLive ? " active" : "") + '" data-review-source="live">' +
    "From Check a Post" +
    (pendingCount > 0 ? '<span class="preset-count">' + fmt(pendingCount) + "</span>" : "") +
    "</button>" +
    '<button type="button" class="preset-tab' + (!isLive ? " active" : "") + '" data-review-source="classifier">' +
    "From Classifier Predictions" +
    "</button>" +
    "</div>" +
    (isLive && data.total > 0
      ? '<button type="button" id="clear-live-review" class="btn btn-sm btn-danger-ghost">Clear Queue</button>'
      : "") +
    "</div>" +
    '<div class="kpi-grid" style="grid-template-columns:repeat(3,minmax(0,1fr))">' +
    '<button type="button" class="kpi-card kpi-btn' + (state.reviewLens === "all" ? " active" : "") + '" data-review-lens="all">' +
    "<small>Total Flagged</small><strong>" + fmt(data.total) + "</strong>" +
    '<span class="kpi-sub">Show all flagged posts</span></button>' +
    '<button type="button" class="kpi-card kpi-btn is-warn' + (state.reviewLens === "pending" ? " active" : "") + '" data-review-lens="pending">' +
    "<small>Waiting for Decision</small><strong>" + fmt(data.pending) + "</strong>" +
    '<span class="kpi-sub">Needs approve or dismiss</span></button>' +
    '<button type="button" class="kpi-card kpi-btn is-ok' + (inReviewedView ? " active" : "") + '" data-review-lens="reviewed">' +
    "<small>Reviewed</small><strong>" + fmt(data.reviewed) + "</strong>" +
    '<span class="kpi-sub">' +
    (data.reviewed > 0
      ? fmt(data.approved) + " Approved · " + fmt(data.dismissed) + " Not Approved"
      : "Click to inspect decisions") +
    "</span></button>" +
    "</div>" +
    '<div class="feed-toolbar"><span style="font-size:0.84rem;color:var(--ink-muted)">Showing ' +
    fmt(data.items.length) + " of " + fmt(data.shown) + " items · Source: " + esc(data.source) + "</span>" +
    '<div class="segmented">' +
    '<button type="button" data-review-lens="pending" class="' + (state.reviewLens === "pending" ? "active" : "") + '">Waiting</button>' +
    '<button type="button" data-review-lens="reviewed" class="' + (inReviewedView ? "active" : "") + '">Reviewed</button>' +
    '<button type="button" data-review-lens="abstained" class="' + (state.reviewLens === "abstained" ? "active" : "") + '">Low Confidence</button>' +
    '<button type="button" data-review-lens="origin" class="' + (state.reviewLens === "origin" ? "active" : "") + '">Uncertain Photo</button>' +
    '<button type="button" data-review-lens="all" class="' + (state.reviewLens === "all" ? "active" : "") + '">All</button>' +
    "</div></div>" +
    reviewedSubbar +
    '<div class="review-list">' +
    (cards || emptyState) +
    "</div>"
  );
}

async function renderReview() {
  const version = ++requestVersion;
  if (!view.querySelector(".review-list") && !view.querySelector("[data-review-source]")) {
    loading("Loading human review queue…");
  }
  try {
    const data = await api(
      "/api/review?" + params({ source: state.reviewSource, lens: state.reviewLens }),
    );
    if (version !== requestVersion) return;
    if (data.live_review_pending != null) {
      updateReviewBadge(data.live_review_pending);
    }
    view.innerHTML = reviewHtml(data);
    document.querySelectorAll("[data-review-source]").forEach((b) =>
      b.addEventListener("click", () => {
        state.reviewSource = b.dataset.reviewSource;
        state.reviewLens = "pending";
        renderReview();
      }),
    );
    document.getElementById("clear-live-review")?.addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      btn.disabled = true;
      try {
        await post("/api/review/clear", {});
        updateReviewBadge(0);
        notify("Live Check a Post review queue cleared.");
        renderReview();
      } catch (err) {
        notify(err.message);
        btn.disabled = false;
      }
    });
    document.getElementById("goto-classify-from-review")?.addEventListener("click", () => {
      changePage("classify");
    });
    document.querySelectorAll("[data-review-lens]").forEach((b) =>
      b.addEventListener("click", () => {
        state.reviewLens = b.dataset.reviewLens;
        renderReview();
      }),
    );
    document.querySelectorAll("[data-decision]").forEach((b) =>
      b.addEventListener("click", async () => {
        b.disabled = true;
        try {
          await post("/api/review", {
            token: b.dataset.token,
            decision: b.dataset.decision,
          });
          notify("Review decision saved locally.");
          renderReview();
        } catch (err) {
          notify(err.message);
          b.disabled = false;
        }
      }),
    );
  } catch (err) {
    view.innerHTML = banner("bad", "Could not load review queue", err.message);
  }
}

/* --------------------------------------------------------- 05 Model Accuracy */
function markdown(text) {
  const lines = String(text || "").split("\n");
  let html = "";
  let table = [];
  let list = [];
  function flush() {
    if (table.length) {
      const rows = table.filter(
        (row) =>
          !row
            .replace(/^\||\|$/g, "")
            .split("|")
            .every((cell) => /^:?-{3,}:?$/.test(cell.trim())),
      );
      html +=
        "<table><tbody>" +
        rows
          .map(
            (line, i) =>
              "<tr>" +
              line
                .replace(/^\||\|$/g, "")
                .split("|")
                .map((cell) => "<" + (i === 0 ? "th" : "td") + ">" + esc(cell.trim()) + "</" + (i === 0 ? "th" : "td") + ">")
                .join("") +
              "</tr>",
          )
          .join("") +
        "</tbody></table>";
      table = [];
    }
    if (list.length) {
      html += "<ul>" + list.map((item) => "<li>" + esc(item) + "</li>").join("") + "</ul>";
      list = [];
    }
  }
  for (const line of lines) {
    if (line.trim().startsWith("|")) {
      table.push(line);
      continue;
    }
    if (/^\s*[-*] /.test(line)) {
      list.push(line.replace(/^\s*[-*] /, ""));
      continue;
    }
    flush();
    if (/^###? /.test(line)) {
      const n = line.startsWith("### ") ? 3 : 2;
      html += "<h" + n + ">" + esc(line.slice(n + 1)) + "</h" + n + ">";
    } else if (line.startsWith("# ")) {
      html += "<h1>" + esc(line.slice(2)) + "</h1>";
    } else if (line.startsWith("```")) {
      html += "<hr>";
    } else if (line.trim()) {
      html += "<p>" + esc(line) + "</p>";
    }
  }
  flush();
  return html;
}

function resultsHtml(data) {
  const metrics = state.bootstrap.headline_metrics || [];
  const bars = metrics
    .map((m) => {
      const val = Number(m.value);
      const w = Math.max(0, Math.min(100, val * 100)).toFixed(1);
      return (
        '<div class="score-row' + (val < 0.5 ? " weak" : "") + '">' +
        '<div class="score-row-top"><span>' + esc(m.label) + (val < 0.5 ? " (weakest task)" : "") + "</span><strong>" + esc(val.toFixed(3)) + "</strong></div>" +
        '<div class="score-track"><i style="width:' + w + '%"></i></div></div>'
      );
    })
    .join("");

  const evidenceSummary =
    '<div class="card">' +
    '<div class="spotlight-head"><h2>System Evidence Summary</h2>' +
    badge("Verified Frozen Artifacts", "primary") +
    "</div>" +
    '<ul class="obs-list">' +
    "<li><strong>Classifier Calibration &amp; Gating:</strong> <code>0.0</code> hierarchical label contradictions across all 3 seeds; calibrated abstention retains <strong>90.8–93.2%</strong> of humanitarian test posts while routing low-confidence cases to Human Review.</li>" +
    '<li><strong>Temporal Image Provenance:</strong> <strong>0.606</strong> precision / <strong>0.694</strong> recall on 432 transformed closed-world benchmark cases (screenshot recall <code>0.069</code>; "no archive match" does not establish global novelty).</li>' +
    "<li><strong>Known Limit:</strong> Damage severity (<strong>0.432 ± 0.006</strong> DMD; <strong>0.546 ± 0.014</strong> gold-gated CrisisMMD) is the weakest head and requires human oversight.</li>" +
    "</ul></div>";

  const visibleFigures = (data.figures || []).filter(
    (fig) => !/calibration/i.test(String(fig.label || "")),
  );
  const plotsCard = visibleFigures.length
    ? '<div class="card"><div class="spotlight-head"><h2>Abstention &amp; Risk–Coverage Plot</h2>' +
      badge("Frozen Official Test", "neutral") +
      '</div><div class="figure-grid"' +
      (visibleFigures.length === 1 ? ' style="grid-template-columns:minmax(0,720px)"' : "") +
      ">" +
      visibleFigures
        .map(
          (fig) =>
            '<div class="figure-card"><small>' + esc(fig.label) + '</small><img src="' + fig.src + '" alt="' + esc(fig.alt) + '" /></div>',
        )
        .join("") +
      "</div></div>"
    : "";

  return (
    '<div class="page-head"><div><h1>Model Accuracy</h1>' +
    "<p>Official held-out test Macro-F1 scores across 3 Kaggle Tesla T4 seeds, system verification summary, and abstention risk–coverage.</p>" +
    "</div></div>" +
    '<div class="card"><div class="spotlight-head"><h2>Headline Official Test Scores (3-Seed Mean Macro-F1)</h2>' +
    badge("Frozen Official Test Split", "ok") +
    '</div><div class="score-bars">' +
    (bars || '<p style="color:var(--ink-muted)">No headline metrics found.</p>') +
    '</div><p style="margin:12px 0 0;font-size:0.82rem;color:var(--ink-muted)">Macro-F1 averages F1 equally across all classes (0.0–1.0). Damage severity (DMD) is the weakest head and requires human oversight.</p></div>' +
    '<div class="kpi-grid">' +
    '<div class="kpi-card is-ok"><small>Label Contradictions</small><strong>0.0</strong></div>' +
    '<div class="kpi-card"><small>Provenance Events</small><strong>' + fmt(state.bootstrap.provenance_events) + "</strong></div>" +
    '<div class="kpi-card"><small>Replay Events</small><strong>' + fmt(state.bootstrap.events.length) + "</strong></div>" +
    '<div class="kpi-card"><small>Verified Sitrep Events</small><strong>' + fmt(state.bootstrap.sitrep_events.length) + "</strong></div>" +
    "</div>" +
    evidenceSummary +
    plotsCard
  );
}

async function renderResults() {
  const version = ++requestVersion;
  if (!view.querySelector(".score-row")) {
    loading("Loading model accuracy…");
  }
  try {
    const data = await api("/api/results?" + params({}));
    if (version !== requestVersion) return;
    view.innerHTML = resultsHtml(data);
  } catch (err) {
    view.innerHTML = banner("bad", "Could not load model accuracy", err.message);
  }
}

/* --------------------------------------------------------- Router & Boot */
function render() {
  requestVersion++;
  if (state.page === "briefing") {
    renderBriefing();
  } else if (state.page === "classify") {
    view.innerHTML = classifyShell();
    bindClassify();
    renderFeaturedCase();
  } else if (state.page === "replay") {
    renderReplay();
  } else if (state.page === "sitrep") {
    renderSitrep();
  } else if (state.page === "review") {
    renderReview();
  } else {
    renderResults();
  }
}

document.querySelectorAll(".nav-tab").forEach((b) =>
  b.addEventListener("click", () => changePage(b.dataset.page)),
);
document.getElementById("briefing-link")?.addEventListener("click", () => changePage("briefing"));

document.addEventListener("keydown", (event) => {
  if (
    state.page !== "briefing" ||
    event.altKey ||
    event.ctrlKey ||
    event.metaKey ||
    ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)
  ) {
    return;
  }
  if (event.key === "ArrowRight" || event.key === "PageDown") {
    event.preventDefault();
    if (state.briefingStep < 3) {
      state.briefingStep += 1;
      renderBriefing();
    }
  } else if (event.key === "ArrowLeft" || event.key === "PageUp") {
    event.preventDefault();
    if (state.briefingStep > 0) {
      state.briefingStep -= 1;
      renderBriefing();
    }
  } else if (event.key === "Escape") {
    changePage("classify");
  }
});

presentation.addEventListener("change", () => {
  state.classify = null;
  state.explanations = {};
  state.selectedXaiHead = null;
  state.briefingAnalysis = null;
  state.featuredCase = null;
  state.briefingSitrep = null;
  state.replayCache.clear();
  notify(
    presentation.checked
      ? "Blur Faces enabled. Re-run a post to refresh blurred images."
      : "Blur Faces turned off. Inspect photos before sharing.",
  );
  render();
});

window.addEventListener("hashchange", () => changePage(location.hash.slice(1) || "classify"));

(async () => {
  try {
    loading("Starting MALEDIS…");
    state.bootstrap = await api("/api/bootstrap");
    updateReviewBadge(state.bootstrap.live_review_pending);
    state.event =
      state.bootstrap.events.find((e) => e.id === "hurricane_maria")?.id ||
      state.bootstrap.events[0]?.id ||
      "hurricane_maria";
    changePage(location.hash.slice(1) || "classify");
  } catch (err) {
    view.innerHTML = banner("bad", "Could not connect to local server", err.message, "maledis-app");
  }
})();
