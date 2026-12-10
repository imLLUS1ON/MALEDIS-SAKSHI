"""Download the QCRI-hosted Hugging Face exports used when source sites are unavailable."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd

from maledis import atomic, paths
from maledis.data import humaid

log = logging.getLogger(__name__)

CRISIS_REPO = "QCRI/CrisisMMD"
CRISIS_REVISION = "10a5626ba112ab9c50369c473a2062bcf205d708"
HUMAID_REPO = "QCRI/HumAID-events"
HUMAID_REVISION = "2e7ea23332006f075068b90d401b178d847b447a"
CRISIS_TASKS = ("informative", "humanitarian", "damage")
SPLITS = ("train", "dev", "test")


def _crisis_output() -> Path:
    return paths.RAW / "huggingface" / "crisismmd"


def _check_revision(marker: Path, repo: str, revision: str) -> None:
    expected = f"{repo}@{revision}\n"
    if marker.exists() and marker.read_text(encoding="utf-8") != expected:
        raise RuntimeError(f"{marker} records a different Hugging Face revision; use a separate data directory")


def _download_crisismmd() -> None:
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    out_dir = _crisis_output()
    _check_revision(out_dir / "source.txt", CRISIS_REPO, CRISIS_REVISION)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_paths: set[str] = set()
    for task in CRISIS_TASKS:
        for split in SPLITS:
            target = out_dir / f"{task}_{split}.parquet"
            if target.exists():
                frame = pd.read_parquet(target)
            else:
                dataset = load_dataset(CRISIS_REPO, task, split=split, revision=CRISIS_REVISION)
                label_names = dataset.features["label"].names
                columns = ["event_name", "tweet_id", "image_id", "tweet_text", "image_path", "label"]
                frame = dataset.select_columns(columns).to_pandas()
                frame["label"] = frame["label"].map(dict(enumerate(label_names)))
                if frame.label.isna().any():
                    raise ValueError(f"{CRISIS_REPO}/{task}/{split}: an exported label has no class name")
                atomic.parquet(target, frame)
                log.info("%s %s: saved %s rows", task, split, f"{len(frame):,}")
            image_paths.update(frame.image_path.dropna().astype(str))

    missing = []
    for image_path in sorted(image_paths):
        relative = Path(image_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{CRISIS_REPO}: unsafe image path {image_path!r}")
        if not (paths.CRISISMMD_ROOT / relative).is_file():
            missing.append(image_path)
    if missing:
        snapshot_download(
            repo_id=CRISIS_REPO,
            repo_type="dataset",
            revision=CRISIS_REVISION,
            local_dir=paths.CRISISMMD_ROOT,
            allow_patterns=missing,
        )
    atomic.text(out_dir / "source.txt", f"{CRISIS_REPO}@{CRISIS_REVISION}\n")


def _download_humaid() -> None:
    from datasets import load_dataset

    root = paths.HUMAID_ROOT / "events_hf"
    _check_revision(root / "source.txt", HUMAID_REPO, HUMAID_REVISION)
    for event in sorted(humaid.HF_SET1_EVENTS):
        for split in SPLITS:
            target = root / event / f"{event}_{split}.tsv"
            if target.exists():
                continue
            dataset = load_dataset(HUMAID_REPO, event, split=split, revision=HUMAID_REVISION)
            frame = dataset.select_columns(["tweet_id", "tweet_text", "class_label"]).to_pandas()
            buffer = io.StringIO()
            frame.to_csv(buffer, sep="\t", index=False)
            atomic.text(target, buffer.getvalue())
            log.info("%s %s: saved %s rows", event, split, f"{len(frame):,}")
    atomic.text(root / "source.txt", f"{HUMAID_REPO}@{HUMAID_REVISION}\n")


def download(sources: list[str] | None = None) -> None:
    """Download pinned QCRI exports; CIB has no verified Hugging Face mirror."""
    selected = set(sources or ("crisismmd", "humaid"))
    unknown = selected - {"crisismmd", "humaid"}
    if unknown:
        raise ValueError(f"unknown Hugging Face sources: {', '.join(sorted(unknown))}")
    if "crisismmd" in selected:
        _download_crisismmd()
    if "humaid" in selected:
        _download_humaid()
