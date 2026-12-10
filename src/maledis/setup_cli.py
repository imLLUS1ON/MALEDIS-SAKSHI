"""Two-path MALEDIS setup wizard, fast demo handoff packager, and live demo example builder.

Supports both:
- Path 1 (Kaggle training prep): verify/download datasets, run full data prep + CLIP cache,
  run strict preflight, and package a ZIP64 Kaggle GPU input bundle.
- Path 2 (Fast local demo with shared weights): verify SHA256 checksums of a ~580 MB handoff
  pack dropped in `weights_drop/`, restore frozen weights + retrieval embeddings + provenance
  + sitreps, rebuild local manifests, pre-warm pinned Hugging Face encoders, and build the
  7 curated `disaster_examples/` folders ready for live evaluation demos.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from maledis import atomic, paths
from maledis.app.privacy import display_text
from maledis.compute.files import hash_file

log = logging.getLogger(__name__)

WAYBACK_SPLITS: dict[str, tuple[str, str, int]] = {
    "crisismmd_splits_agreed": (
        "crisismmd_datasplit_agreed_label.zip",
        "https://web.archive.org/web/20250715040913id_/https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip",
        1_598_517,
    ),
    "crisismmd_splits_all": (
        "crisismmd_datasplit_all.zip",
        "https://web.archive.org/web/20250715063618id_/https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_all.zip",
        3_072_270,
    ),
}

DEMO_PACK_FILES = (
    "data/processed/features/clip_vitb16_embed.f32.npy",
    "data/processed/features/features_index.parquet",
)
DEMO_PACK_DIRS = (
    "data/processed/provenance",
    "runs/sitreps",
    "runs/local-generation",
)

EVENT_NAMES = {
    "hurricane_maria": "Hurricane Maria",
    "hurricane_harvey": "Hurricane Harvey",
    "hurricane_irma": "Hurricane Irma",
    "mexico_earthquake": "Mexico Earthquake",
    "iraq_iran_earthquake": "Iraq-Iran Earthquake",
    "california_wildfires": "California Wildfires",
    "srilanka_floods": "Sri Lanka Floods",
}


# ----------------------------------------------------------------------------- Dataset checks & downloads


def dataset_status(root: Path = paths.REPO) -> dict[str, bool]:
    """Return presence flags for each raw dataset component required by MALEDIS."""
    raw = Path(root) / "data" / "raw"
    cm_images = raw / "CrisisMMD_v2.0" / "data_image"
    splits_agreed = raw / "splits_agreed" / "crisismmd_datasplit_agreed_label"
    splits_all = raw / "splits_all" / "crisismmd_datasplit_all"
    cib_tasks = raw / "crisis_vision_benchmarks" / "tasks"
    cib_data = raw / "crisis_vision_benchmarks" / "data"
    humaid = raw / "humaid"
    return {
        "crisismmd_images": cm_images.is_dir() and any(cm_images.rglob("*.jpg")),
        "crisismmd_splits_agreed": (splits_agreed.is_dir() and any(splits_agreed.glob("task_*.tsv")))
        or (raw / "crisismmd_datasplit_agreed_label.zip").is_file(),
        "crisismmd_splits_all": (splits_all.is_dir() and any(splits_all.glob("task_*.tsv")))
        or (raw / "crisismmd_datasplit_all.zip").is_file(),
        "cib": cib_tasks.is_dir() and cib_data.is_dir(),
        "humaid": humaid.is_dir() and any(humaid.rglob("*.tsv")),
    }


def _print_dataset_status(status: dict[str, bool]) -> None:
    print("\nDataset status:")
    for key, ok in status.items():
        mark = "OK" if ok else "MISSING"
        print(f"  [{mark:7s}] {key}")


def _download_split_with_wayback(name: str, raw_dir: Path) -> Path:
    from maledis.data import download

    filename, wb_url, expected_size = WAYBACK_SPLITS[name]
    target = raw_dir / filename
    try:
        return download.download(download.SOURCES[name], out_dir=raw_dir)
    except Exception as exc:
        log.warning("%s direct CrisisNLP download failed (%s); falling back to Internet Archive Wayback Machine", name, exc)
    raw_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(wb_url, headers={"User-Agent": "Mozilla/5.0 (maledis-setup)"})
    with urllib.request.urlopen(req, timeout=90) as response:
        data = response.read()
    target.write_bytes(data)
    if target.stat().st_size != expected_size:
        raise RuntimeError(f"{filename}: downloaded {target.stat().st_size:,} bytes; expected {expected_size:,}")
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise RuntimeError(f"{filename}: zip integrity check failed")
    log.info("%s: recovered from Wayback Machine (%s bytes)", filename, f"{expected_size:,}")
    return target


def ensure_datasets(*, root: Path = paths.REPO, auto_download: bool = False) -> dict[str, bool]:
    """Inspect datasets and optionally download missing components."""
    status = dataset_status(root)
    _print_dataset_status(status)
    missing = [k for k, ok in status.items() if not ok]
    if not missing:
        print("All required raw datasets are present.")
        return status
    if not auto_download:
        return status

    raw = Path(root) / "data" / "raw"
    if not status["crisismmd_images"]:
        from maledis.data import huggingface

        log.info("Downloading CrisisMMD images via Hugging Face export...")
        huggingface.download_crisismmd()
    for split_key in ("crisismmd_splits_agreed", "crisismmd_splits_all"):
        if not status[split_key]:
            _download_split_with_wayback(split_key, raw)
    if not status["humaid"]:
        from maledis.data import huggingface

        log.info("Downloading HumAID via Hugging Face export...")
        huggingface.download_humaid()
    if not status["cib"]:
        from maledis.data import download

        log.info("Downloading Crisis Image Benchmark (CIB) from Harvard Dataverse...")
        for name in ("cib_labels", "cib_aidr_disaster_types", "cib_dmd"):
            try:
                download.download(download.SOURCES[name], out_dir=raw)
            except Exception as exc:
                log.warning("CIB %s download failed (%s); Dataverse may return 403 or throttle", name, exc)

    status = dataset_status(root)
    _print_dataset_status(status)
    return status


# ----------------------------------------------------------------------------- Fast Demo Handoff Pack


def _collect_demo_pack_files(root: Path) -> list[tuple[Path, str]]:
    """Collect lightweight demo runtime artifacts, strictly excluding raw images and 2.6 GB tokens."""
    pairs: list[tuple[Path, str]] = []
    for rel in DEMO_PACK_FILES:
        src = root / rel
        if src.is_file():
            pairs.append((src, rel))
    for rel_dir in DEMO_PACK_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for file_path in sorted(p for p in base.rglob("*") if p.is_file()):
            rel = file_path.relative_to(root).as_posix()
            if rel.endswith("clip_vitb16_tokens.f16.npy"):
                continue
            pairs.append((file_path, rel))
    return pairs


def export_handoff(
    output: Path,
    *,
    run_dir: Path | None = None,
    root: Path = paths.REPO,
    weights_only: bool = False,
) -> Path:
    """Package a checksum-verified ~580 MB handoff pack (frozen weights + fast demo artifacts)."""
    from maledis.app.data import classifier_run
    from maledis.compute.runner import export_run

    root = Path(root).resolve()
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"handoff output is not empty: {output}; remove or pick a fresh directory")

    selected_run = Path(run_dir) if run_dir is not None else classifier_run(root)
    if selected_run is None or not selected_run.is_dir():
        raise FileNotFoundError("no frozen classifier run found under runs/classifier/; pass --run explicitly")

    output.mkdir(parents=True, exist_ok=True)
    model_export_dir = output / "model_export"
    export_run(selected_run, model_export_dir, include_resume=False)

    records: list[dict[str, Any]] = []
    for path in sorted(p for p in model_export_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(output).as_posix()
        records.append({"path": rel, "target": None, "bytes": path.stat().st_size, "sha256": hash_file(path)})

    demo_pack_included = False
    if not weights_only:
        demo_files = _collect_demo_pack_files(root)
        demo_pack_included = bool(demo_files)
        for src, target_rel in demo_files:
            rel = f"demo_pack/{target_rel}"
            dst = output / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            records.append({"path": rel, "target": target_rel, "bytes": dst.stat().st_size, "sha256": hash_file(dst)})

    manifest = {
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": selected_run.name,
        "weights_only": weights_only or not demo_pack_included,
        "files": records,
    }
    atomic.text(output / "handoff_manifest.json", json.dumps(manifest, indent=2) + "\n")
    total_mb = sum(r["bytes"] for r in records) / (1024**2)
    guide = (
        "MALEDIS Fast Demo Handoff Pack\n"
        "=============================\n\n"
        f"Run ID: {selected_run.name}\n"
        f"Total Size: {total_mb:.1f} MB ({len(records)} checksummed files)\n"
        f"Includes Fast Demo Pack (embeddings + provenance + sitreps): {'Yes' if demo_pack_included else 'No'}\n\n"
        "Prerequisites:\n"
        "- Python 3.11+ and Git installed\n"
        "- Internet connection once for Step 2-3 (downloads dependencies, CrisisMMD raw data, and caches\n"
        "  BERTweet/CLIP locally; after Step 3 completes, the app runs 100% offline)\n\n"
        "How to install on the recipient laptop:\n\n"
        "1. Clone the repository and place this folder in the repo root as `weights_drop/` (git-ignored):\n"
        "   git clone https://github.com/imLLUS1ON/MALEDIS.git\n"
        "   cd MALEDIS\n"
        "   Make sure `weights_drop/handoff_manifest.json` exists directly inside `weights_drop/`\n"
        "   (avoid double-nesting like `weights_drop/weights_drop/handoff_manifest.json`).\n\n"
        "2. Create & activate a virtual environment, then install MALEDIS:\n"
        "   Windows PowerShell:\n"
        "     python -m venv .venv\n"
        "     .\\.venv\\Scripts\\Activate.ps1\n"
        "     # (If PowerShell blocks activation, run once: Set-ExecutionPolicy -Scope Process Bypass)\n"
        "     pip install -e .\n\n"
        "   macOS / Linux Bash:\n"
        "     python3 -m venv .venv\n"
        "     source .venv/bin/activate\n"
        "     pip install -e .\n\n"
        "3. Install the handoff pack & build local demo examples (keep internet ON for this step):\n"
        "   maledis-setup install-demo --download\n"
        "   (Or without activating .venv:\n"
        "     Windows: .\\.venv\\Scripts\\maledis-setup install-demo --download\n"
        "     Bash   : .venv/bin/maledis-setup install-demo --download)\n"
        "   This verifies all SHA256 checksums, downloads CrisisMMD raw data, restores weights + fast demo\n"
        "   pack, pre-warms offline BERTweet/CLIP caches, and generates the 7 `disaster_examples/` folders\n"
        "   + `disaster_examples/DEMO_GUIDE.md`.\n\n"
        "4. Launch the app offline and open http://127.0.0.1:8501 in your browser:\n"
        "   Windows PowerShell:\n"
        '     $env:HF_HUB_OFFLINE="1"; .\\.venv\\Scripts\\maledis-app --port 8501\n\n'
        "   macOS / Linux Bash:\n"
        "     HF_HUB_OFFLINE=1 .venv/bin/maledis-app --port 8501\n"
    )
    atomic.text(output / "HOW_TO_USE.txt", guide)
    log.info("Handoff pack ready at %s (%.1f MB, %d files)", output, total_mb, len(records))
    return output


def verify_handoff(handoff_dir: Path) -> dict[str, Any]:
    """Verify every SHA256 checksum and byte count in handoff_manifest.json."""
    handoff_dir = Path(handoff_dir)
    manifest_path = handoff_dir / "handoff_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing {manifest_path}; place the shared handoff folder in weights_drop/")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest.get("files", []):
        file_path = handoff_dir / entry["path"]
        if not file_path.is_file():
            raise FileNotFoundError(f"handoff file missing: {entry['path']}")
        if file_path.stat().st_size != entry["bytes"]:
            raise ValueError(f"handoff size mismatch for {entry['path']}")
        if hash_file(file_path) != entry["sha256"]:
            raise ValueError(f"handoff checksum mismatch for {entry['path']}")
    return manifest


def restore_handoff_files(handoff_dir: Path, *, root: Path = paths.REPO) -> tuple[Path, bool]:
    """Verify and restore model weights and fast demo pack files into `root`."""
    from maledis.compute.runner import restore_export

    handoff_dir = Path(handoff_dir)
    root = Path(root).resolve()

    if (handoff_dir / "handoff_manifest.json").is_file():
        manifest = verify_handoff(handoff_dir)
        run_id = str(manifest["run_id"])
        export_dir = handoff_dir / "model_export"
        demo_entries = [e for e in manifest["files"] if e.get("target")]
    elif (handoff_dir / "export.json").is_file():
        export_meta = json.loads((handoff_dir / "export.json").read_text(encoding="utf-8"))
        run_id = str(export_meta.get("run_id") or handoff_dir.name)
        export_dir = handoff_dir
        demo_entries = []
    else:
        raise FileNotFoundError(
            f"no handoff_manifest.json or export.json found in {handoff_dir}. "
            "Ask your teammate to run `maledis-setup export-handoff` and copy the resulting folder into `weights_drop/`."
        )

    run_dest = root / "runs" / "classifier" / run_id
    if (run_dest / "evaluation_complete.json").is_file() and (run_dest / "checkpoint.pt").is_file():
        log.info("Frozen classifier run already restored at %s; reusing", run_dest)
    else:
        if run_dest.exists():
            shutil.rmtree(run_dest)
        restore_export(export_dir, run_dest)
        log.info("Restored frozen classifier run to %s", run_dest)

    for entry in demo_entries:
        src = handoff_dir / entry["path"]
        dst = root / entry["target"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    has_demo_pack = bool(demo_entries)
    if has_demo_pack:
        log.info("Restored %d fast demo pack artifacts into %s", len(demo_entries), root)
    return run_dest, has_demo_pack


# ----------------------------------------------------------------------------- Curated Demo Examples


def build_demo_examples(
    output: Path,
    *,
    root: Path = paths.REPO,
    run_dir: Path | None = None,
    verify_live: bool = False,
) -> Path:
    """Create 7 curated, sanitized live-demo folders under `output` with DEMO_GUIDE.md."""
    from maledis.app.data import classifier_run

    root = Path(root).resolve()
    processed = root / "data" / "processed"
    raw_cm = root / "data" / "raw" / "CrisisMMD_v2.0"
    manifest_path = processed / "manifest.parquet"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing {manifest_path}; run data preparation first")

    selected_run = Path(run_dir) if run_dir is not None else classifier_run(root)
    if selected_run is None or not (selected_run / "predictions_official.parquet").is_file():
        raise FileNotFoundError("no frozen run with predictions_official.parquet found")

    manifest = pd.read_parquet(manifest_path)
    preds = pd.read_parquet(selected_run / "predictions_official.parquet")
    df = manifest.merge(preds, on="sample_id", how="inner")

    out_root = Path(output)
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    used: set[str] = set()
    selected: list[tuple[str, str, dict[str, Any], str, Path, str]] = []

    def _clean_candidate(row: pd.Series | dict[str, Any], *, min_len: int = 40) -> tuple[bool, str, Path | None]:
        if row.get("dataset") != "crisismmd" or bool(row.get("degenerate", False)):
            return False, "", None
        img = raw_cm / str(row.get("image_path") or "")
        if not img.is_file() or img.stat().st_size < 10_000:
            return False, "", None
        txt = display_text(str(row.get("text") or "")).strip()
        if len(txt) < min_len or txt.lower().startswith("rt "):
            return False, txt, img
        return True, txt, img

    replay_maria_path = processed / "provenance" / "replay_hurricane_maria.parquet"
    if replay_maria_path.is_file():
        replay_maria = pd.read_parquet(replay_maria_path)
        rec = replay_maria[replay_maria.status == "recycled"].sort_values("phash_distance")
        m_by_id = manifest.set_index("sample_id")
        for cand_id in ["crisismmd:912164015328292865_0", *rec["post_id"].tolist()]:
            if cand_id not in m_by_id.index:
                continue
            rr = rec[rec.post_id == cand_id]
            if rr.empty:
                continue
            r = m_by_id.loc[cand_id]
            row_dict = r.to_dict()
            row_dict["sample_id"] = cand_id
            ok, txt, img = _clean_candidate(row_dict, min_len=20)
            if ok and img is not None:
                used.add(cand_id)
                rec_row = rr.iloc[0].to_dict()
                selected.append(
                    (
                        "01_recycled_photo_maria_from_irma",
                        "Recycled Photo Caught (Temporal Provenance)",
                        row_dict,
                        txt,
                        img,
                        f"Temporal provenance flags this Hurricane Maria photo as RECYCLED "
                        f"(earlier match in {rec_row.get('origin_event') or rec_row.get('origin_post_id')}, "
                        f"pHash distance {int(rec_row['phash_distance'])}).",
                    )
                )
                break

    def _pick(folder: str, title: str, sub: pd.DataFrame, sort_col: str, note: str) -> None:
        if sort_col in sub.columns:
            sub = sub.sort_values(sort_col, ascending=False)
        for _, r in sub.iterrows():
            sid = str(r["sample_id"])
            if sid in used:
                continue
            ok, txt, img = _clean_candidate(r)
            if ok and img is not None:
                used.add(sid)
                selected.append((folder, title, r.to_dict(), txt, img, note))
                return

    _pick(
        "02_severe_hurricane_damage",
        "Severe Hurricane Infrastructure Damage",
        df[
            df.event.isin(["hurricane_maria", "hurricane_harvey"])
            & (~df.abstain)
            & (df.informative_label == "informative")
            & (df.humanitarian_label == "infrastructure_and_utility_damage")
            & (df.severity_label == "severe_damage")
            & (df.disaster_type_label == "hurricane")
        ],
        "p_severity__severe_damage",
        "High-confidence informative + infrastructure damage + severe damage + hurricane. Great for XAI demo.",
    )
    _pick(
        "03_earthquake_damage",
        "Earthquake Building Damage",
        df[
            df.event.isin(["mexico_earthquake", "iraq_iran_earthquake"])
            & (~df.abstain)
            & (df.informative_label == "informative")
            & (df.disaster_type_label == "earthquake")
            & (df.severity_label.isin(["severe_damage", "mild_damage"]))
        ],
        "p_informative__informative",
        "Demonstrates cross-disaster generalization on earthquake imagery and text.",
    )
    _pick(
        "04_wildfire_emergency",
        "California Wildfire Emergency",
        df[
            (df.event == "california_wildfires")
            & (~df.abstain)
            & (df.informative_label == "informative")
            & (df.disaster_type_label == "fire")
        ],
        "p_informative__informative",
        "Demonstrates wildfire disaster-type detection and visual focus on flames/smoke.",
    )
    _pick(
        "05_flood_rescue_aid",
        "Flood Rescue & Relief Aid",
        df[
            df.event.isin(["srilanka_floods", "hurricane_harvey"])
            & (~df.abstain)
            & (df.informative_label == "informative")
            & (df.humanitarian_label == "rescue_volunteering_or_donation_effort")
            & (df.disaster_type_label == "flood")
        ],
        "p_humanitarian__rescue_volunteering_or_donation_effort",
        "Shows humanitarian aid triage (Rescue, Volunteering, or Donation Effort) on a flood post.",
    )
    _pick(
        "06_not_informative_gated",
        "Non-Disaster / Not Informative (Hierarchical Gating)",
        df[(~df.abstain) & (df.informative_label == "not_informative")],
        "p_informative__not_informative",
        "Demonstrates hierarchical gating (INV-06): Not informative skips Humanitarian and Damage Severity.",
    )
    _pick(
        "07_uncertain_human_review",
        "Borderline Post (Model Abstains -> Human Review)",
        df[df.abstain & df.abstain_reason.notna()],
        "p_informative__informative",
        "Demonstrates calibrated abstention routing borderline posts to Human Review.",
    )

    guide_lines = [
        "# MALEDIS Live Demo Examples",
        "",
        "Import any folder's `image.jpg` + `post.txt` + Event/Time into **Check a Post** (`http://127.0.0.1:8501`).",
        "This folder is git-ignored (`/disaster_examples/`) so raw dataset images are never pushed to GitHub.",
        "",
        "| # | Folder | Event Dropdown | UTC Time | What It Demonstrates |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for idx, (folder, title, row, txt, img, note) in enumerate(selected, 1):
        d = out_root / folder
        d.mkdir(parents=True, exist_ok=True)
        ext = img.suffix.lower() or ".jpg"
        dst_img = d / f"image{ext}"
        shutil.copy2(img, dst_img)
        (d / "post.txt").write_text(txt + "\n", encoding="utf-8")

        ev_id = str(row.get("event") or "")
        ev_name = EVENT_NAMES.get(ev_id, "No event context")
        ts = (
            pd.Timestamp(row["posted_at"]).tz_convert("UTC")
            if pd.notna(row.get("posted_at"))
            else pd.Timestamp("2017-09-25T12:00:00Z")
        )
        dt_local = ts.strftime("%Y-%m-%dT%H:%M")

        live_summary = title
        if verify_live:
            from maledis.app import web_server

            b64 = base64.b64encode(dst_img.read_bytes()).decode("ascii")
            res = web_server._classify(
                {
                    "text": txt,
                    "image": b64,
                    "filename": dst_img.name,
                    "event": ev_id,
                    "time": dt_local,
                    "presentation": True,
                }
            )
            heads = {h["key"]: (h["label"] if h["status"] == "predicted" else h["status"]) for h in res["heads"]}
            origin = res.get("origin") or {}
            origin_str = f"{origin.get('status')} ({origin.get('event') or 'no earlier match'})"
            abstain_str = f"ABSTAIN ({res.get('abstain_reason')})" if res.get("abstain") else "Confident"
            live_summary = (
                f"Inf={heads.get('informative')}, Hum={heads.get('humanitarian')}, "
                f"Sev={heads.get('severity')}, Type={heads.get('disaster_type')} | "
                f"{abstain_str} | Origin={origin_str}"
            )

        ctx = (
            f"Demo Case: {title}\n"
            f"Image File: {dst_img.name}\n"
            f"Text File: post.txt\n"
            f"Event Dropdown: {ev_name} ({ev_id})\n"
            f"Post Date & Time (UTC): {dt_local}\n\n"
            f"Talking Point:\n{note}\n"
        )
        if verify_live:
            ctx += f"\nLive Verified Output:\n{live_summary}\n"
        (d / "context.txt").write_text(ctx, encoding="utf-8")
        guide_lines.append(f"| {idx} | `{folder}/` | {ev_name} | `{dt_local}` | {live_summary} |")

    (out_root / "DEMO_GUIDE.md").write_text("\n".join(guide_lines) + "\n", encoding="utf-8")
    log.info("Generated %d demo example folders in %s", len(selected), out_root)
    return out_root


def _require_datasets(root: Path, *, required: tuple[str, ...], auto_download: bool = False) -> dict[str, bool]:
    """Fail fast if required raw datasets are absent, optionally downloading them first."""
    status = ensure_datasets(root=root, auto_download=auto_download)
    missing = [key for key in required if not status.get(key)]
    if missing:
        raise FileNotFoundError(
            f"Missing required raw datasets: {', '.join(missing)}. "
            "Run `maledis-setup check-data --download` (or pass `--download`) first — "
            "raw CrisisMMD images and splits are required locally to build manifest.parquet "
            "and populate disaster_examples/."
        )
    return status


# ----------------------------------------------------------------------------- Path 1 & Path 2 Orchestrators


def prepare_kaggle(*, output: Path | None = None, root: Path = paths.REPO, auto_download: bool = False) -> Path:
    """Path 1: prepare full data + CLIP cache, run strict preflight, and create ZIP64 Kaggle bundle."""
    from maledis.compute.bundle import prepare_bundle
    from maledis.compute.preflight import inspect_inputs
    from maledis.config import load
    from maledis.data import pipeline
    from maledis.models.train import TrainConfig

    root = Path(root).resolve()
    _require_datasets(
        root,
        required=("crisismmd_images", "crisismmd_splits_agreed", "crisismmd_splits_all", "cib"),
        auto_download=auto_download,
    )
    pipeline.run()
    config = load(root / "configs" / "classifier" / "full.yaml", TrainConfig)
    preflight = inspect_inputs(config, strict=True, scan_arrays=True)
    atomic.text(root / "runs" / "gpu-preflight.json", json.dumps(preflight, indent=2) + "\n")

    tag = datetime.now(timezone.utc).strftime("%Y%m%d")
    bundle_dir = Path(output) if output else root / "runs" / "transfer" / f"gpu-inputs-{tag}"
    prepare_bundle(bundle_dir)

    zip_path = bundle_dir.with_suffix(".zip")
    files = sorted(p for p in bundle_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for file_path in files:
            archive.write(file_path, arcname=f"{bundle_dir.name}/{file_path.relative_to(bundle_dir).as_posix()}")

    print(f"\nPath 1 complete! Kaggle bundle ready:\n  Folder: {bundle_dir}\n  ZIP64 : {zip_path}")
    print("Next: Upload the ZIP as a private Kaggle Dataset and run notebooks/train_classifier_kaggle.ipynb (seeds 0, 1, 2).")
    return zip_path


def _warm_hf_caches() -> None:
    from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel, RobertaModel

    from maledis.data.features import MODEL_NAME as CLIP_MODEL
    from maledis.data.features import MODEL_REVISION as CLIP_REV
    from maledis.models.fusion import BERTWEET_REVISION

    log.info("Pre-warming pinned BERTweet (%s) and CLIP (%s) caches for offline demos...", BERTWEET_REVISION[:8], CLIP_REV[:8])
    AutoTokenizer.from_pretrained("vinai/bertweet-base", revision=BERTWEET_REVISION)
    RobertaModel.from_pretrained("vinai/bertweet-base", revision=BERTWEET_REVISION)
    AutoImageProcessor.from_pretrained(CLIP_MODEL, revision=CLIP_REV, backend="pil", use_fast=False)
    CLIPModel.from_pretrained(CLIP_MODEL, revision=CLIP_REV)


def install_demo(
    handoff_dir: Path,
    *,
    root: Path = paths.REPO,
    auto_download: bool = False,
    skip_hf_warm: bool = False,
    skip_examples: bool = False,
    verify_examples: bool = False,
) -> Path:
    """Path 2: restore shared weights + fast demo pack, rebuild manifests, and generate disaster_examples/."""
    from maledis.data import pipeline

    root = Path(root).resolve()
    status = _require_datasets(
        root,
        required=("crisismmd_images", "crisismmd_splits_agreed", "crisismmd_splits_all"),
        auto_download=auto_download,
    )
    if not status.get("cib"):
        log.warning(
            "Crisis Image Benchmark (CIB) is not present locally; CrisisMMD demo examples will still work, "
            "but CIB rows will be absent from local manifests."
        )
    run_dest, has_demo_pack = restore_handoff_files(handoff_dir, root=root)

    if has_demo_pack:
        log.info("Rebuilding local manifests and splits (reusing restored CLIP retrieval embeddings)...")
        pipeline.run(["extract", "manifests", "hash", "dedupe", "audit", "splits", "report"])
    else:
        log.info("Weights-only export detected; running full local data preparation + provenance index...")
        pipeline.run()
        from maledis.provenance.index import build_index
        from maledis.provenance.replay import replay_all

        build_index()
        replay_all()

    if not skip_hf_warm:
        _warm_hf_caches()

    if not skip_examples:
        build_demo_examples(root / "disaster_examples", root=root, run_dir=run_dest, verify_live=verify_examples)

    print("\nPath 2 complete! Your laptop is ready to demonstrate MALEDIS offline.")
    print(f"  Restored model : {run_dest}")
    if not skip_examples:
        print(f"  Demo examples  : {root / 'disaster_examples'} (see DEMO_GUIDE.md)")
    print("\nLaunch the app:")
    print('  PowerShell: $env:HF_HUB_OFFLINE="1"; .venv\\Scripts\\maledis-app --port 8501')
    print("  Bash      : HF_HUB_OFFLINE=1 .venv/bin/maledis-app --port 8501")
    return run_dest


# ----------------------------------------------------------------------------- Interactive Wizard & CLI


def run_wizard(*, auto_download: bool = False) -> None:
    print("=== MALEDIS Setup Wizard ===")
    status = ensure_datasets(auto_download=auto_download)
    missing = [k for k, ok in status.items() if not ok]
    if missing:
        answer = input("\nSome datasets are missing. Download them now? [Y/n]: ").strip().lower()
        if answer in ("", "y", "yes"):
            status = ensure_datasets(auto_download=True)

    print("\nChoose how you want to proceed:")
    print("  [1] Prepare data & ZIP64 bundle for Kaggle T4 training")
    print("  [2] Set up demo immediately using shared weights in weights_drop/ (~580 MB fast demo pack)")
    choice = input("Enter 1 or 2: ").strip()
    if choice == "1":
        prepare_kaggle()
    elif choice == "2":
        default_dir = paths.REPO / "weights_drop"
        entered = input(f"Path to shared handoff folder [{default_dir}]: ").strip()
        handoff = Path(entered) if entered else default_dir
        install_demo(handoff)
    else:
        print("Cancelled. Re-run `maledis-setup` anytime.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="maledis-setup",
        description="Two-path MALEDIS setup wizard (Kaggle training prep vs. fast shared-weights demo).",
    )
    sub = parser.add_subparsers(dest="command")

    chk = sub.add_parser("check-data", help="check raw datasets and optionally download missing sources")
    chk.add_argument("--download", action="store_true", help="download missing datasets automatically")

    pk = sub.add_parser("prepare-kaggle", help="Path 1: prepare data, strict preflight, and Kaggle ZIP64 bundle")
    pk.add_argument("--output", type=Path, help="custom bundle output directory")
    pk.add_argument("--download", action="store_true", help="download missing raw datasets before preparing")

    exp = sub.add_parser("export-handoff", help="Trainer: package ~580 MB fast demo pack into weights_drop/")
    exp.add_argument("--run", type=Path, help="frozen classifier run directory (default: latest frozen full-s0)")
    exp.add_argument("--output", type=Path, default=paths.REPO / "weights_drop", help="output handoff directory")
    exp.add_argument("--weights-only", action="store_true", help="export only model weights without demo pack")

    inst = sub.add_parser("install-demo", help="Path 2: restore shared weights + demo pack and build disaster_examples/")
    inst.add_argument("--from", dest="source", type=Path, default=paths.REPO / "weights_drop", help="handoff folder path")
    inst.add_argument("--download", action="store_true", help="download missing raw datasets before installing")
    inst.add_argument("--skip-hf-warm", action="store_true", help="skip downloading/warming pinned HF encoders")
    inst.add_argument("--skip-examples", action="store_true", help="skip generating disaster_examples/")
    inst.add_argument("--verify-examples", action="store_true", help="run live classifier verification on examples")

    mk = sub.add_parser("make-examples", help="generate the 7 curated disaster_examples/ folders locally")
    mk.add_argument("--output", type=Path, default=paths.REPO / "disaster_examples", help="destination folder")
    mk.add_argument("--run", type=Path, help="frozen classifier run directory (default: latest frozen full-s0)")
    mk.add_argument("--verify", action="store_true", help="run live _classify() verification and record outputs")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    if args.command is None:
        run_wizard()
    elif args.command == "check-data":
        ensure_datasets(auto_download=args.download)
    elif args.command == "prepare-kaggle":
        prepare_kaggle(output=args.output, auto_download=args.download)
    elif args.command == "export-handoff":
        export_handoff(args.output, run_dir=args.run, weights_only=args.weights_only)
    elif args.command == "install-demo":
        install_demo(
            args.source,
            auto_download=args.download,
            skip_hf_warm=args.skip_hf_warm,
            skip_examples=args.skip_examples,
            verify_examples=args.verify_examples,
        )
    elif args.command == "make-examples":
        build_demo_examples(args.output, run_dir=args.run, verify_live=args.verify)


if __name__ == "__main__":
    main()
