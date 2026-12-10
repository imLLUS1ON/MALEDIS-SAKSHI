"""Unit tests for the two-path setup wizard, fast demo handoff pack, and demo example builder."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from maledis import setup_cli


def _make_fake_frozen_run(root: Path, run_name: str = "full-s0-20261204-223226") -> Path:
    run = root / "runs" / "classifier" / run_name
    run.mkdir(parents=True)
    for name in (
        "checkpoint.pt",
        "config.yaml",
        "env.json",
        "inputs.json",
        "label_maps.json",
        "class_weights.json",
        "metrics_dev.json",
        "temperatures.json",
        "thresholds.json",
        "calibration_metrics.json",
        "train_log.jsonl",
        "training_summary.json",
        "evaluation_request.json",
        "evaluation_complete.json",
        "predictions_official.parquet",
        "metrics_test.json",
    ):
        (run / name).write_bytes(f"fake-{name}".encode())
    return run


def test_export_and_install_handoff_roundtrip(tmp_path: Path):
    src_root = tmp_path / "trainer"
    run = _make_fake_frozen_run(src_root)

    feat_dir = src_root / "data" / "processed" / "features"
    feat_dir.mkdir(parents=True)
    (feat_dir / "clip_vitb16_embed.f32.npy").write_bytes(b"embed-bytes")
    (feat_dir / "features_index.parquet").write_bytes(b"index-bytes")
    # 2.6 GB training tokens must NEVER be included in the fast demo pack.
    (feat_dir / "clip_vitb16_tokens.f16.npy").write_bytes(b"huge-training-tokens")

    prov_dir = src_root / "data" / "processed" / "provenance"
    prov_dir.mkdir(parents=True)
    (prov_dir / "index.parquet").write_bytes(b"prov-index")
    (prov_dir / "onsets.json").write_text('{"hurricane_maria": "2017-09-20T00:00:00+00:00"}', encoding="utf-8")

    sitrep_dir = src_root / "runs" / "sitreps" / "model" / "hurricane_maria"
    sitrep_dir.mkdir(parents=True)
    (sitrep_dir / "20170920T000000Z.json").write_text("{}", encoding="utf-8")

    handoff = tmp_path / "weights_drop"
    setup_cli.export_handoff(handoff, run_dir=run, root=src_root)

    manifest = setup_cli.verify_handoff(handoff)
    exported_paths = {e["path"] for e in manifest["files"]}
    assert not any("clip_vitb16_tokens" in p for p in exported_paths)
    assert "demo_pack/data/processed/features/clip_vitb16_embed.f32.npy" in exported_paths
    assert "demo_pack/data/processed/provenance/index.parquet" in exported_paths
    assert (handoff / "HOW_TO_USE.txt").is_file()

    # Restore into a fresh recipient laptop root.
    dst_root = tmp_path / "recipient"
    dst_root.mkdir()
    restored_run, has_demo_pack = setup_cli.restore_handoff_files(handoff, root=dst_root)
    assert has_demo_pack is True
    assert restored_run == dst_root / "runs" / "classifier" / run.name
    assert (restored_run / "checkpoint.pt").read_bytes() == b"fake-checkpoint.pt"
    assert (dst_root / "data" / "processed" / "features" / "clip_vitb16_embed.f32.npy").read_bytes() == b"embed-bytes"
    assert (dst_root / "data" / "processed" / "provenance" / "index.parquet").read_bytes() == b"prov-index"

    # Re-running restore when already present is idempotent.
    restored_again, _ = setup_cli.restore_handoff_files(handoff, root=dst_root)
    assert restored_again == restored_run

    # Tampering any file in weights_drop must fail checksum verification.
    tampered = handoff / "demo_pack" / "data" / "processed" / "provenance" / "index.parquet"
    tampered.write_bytes(b"corrupted!")
    with pytest.raises(ValueError, match="checksum|size"):
        setup_cli.verify_handoff(handoff)


def test_dataset_status_reports_missing_and_present(tmp_path: Path):
    empty = setup_cli.dataset_status(tmp_path)
    assert all(not ok for ok in empty.values())

    raw = tmp_path / "data" / "raw"
    (raw / "CrisisMMD_v2.0" / "data_image" / "ev").mkdir(parents=True)
    (raw / "CrisisMMD_v2.0" / "data_image" / "ev" / "a.jpg").write_bytes(b"jpg")
    (raw / "crisismmd_datasplit_agreed_label.zip").write_bytes(b"zip")
    (raw / "crisismmd_datasplit_all.zip").write_bytes(b"zip")
    (raw / "crisis_vision_benchmarks" / "tasks").mkdir(parents=True)
    (raw / "crisis_vision_benchmarks" / "data").mkdir(parents=True)
    (raw / "humaid" / "ev").mkdir(parents=True)
    (raw / "humaid" / "ev" / "ev_test.tsv").write_text("id\ttext\n", encoding="utf-8")

    ready = setup_cli.dataset_status(tmp_path)
    assert all(ready.values())


def test_make_examples_sanitizes_handles_and_writes_guide(tmp_path: Path):
    root = tmp_path / "repo"
    cm_img = root / "data" / "raw" / "CrisisMMD_v2.0" / "data_image" / "hurricane_maria"
    cm_img.mkdir(parents=True)
    for i in range(1, 8):
        (cm_img / f"img_{i}.jpg").write_bytes(b"x" * 12_000)

    processed = root / "data" / "processed"
    (processed / "provenance").mkdir(parents=True)

    rows = [
        (
            "crisismmd:1_0",
            "hurricane_maria",
            "Flooded bridge in San Juan by @user1 https://t.co/abc123 urgent help",
            "data_image/hurricane_maria/img_1.jpg",
        ),
        (
            "crisismmd:2_0",
            "hurricane_maria",
            "Power lines down across Puerto Rico highway after Hurricane Maria winds",
            "data_image/hurricane_maria/img_2.jpg",
        ),
        (
            "crisismmd:3_0",
            "mexico_earthquake",
            "Collapsed building rescue teams searching rubble in Mexico City today",
            "data_image/hurricane_maria/img_3.jpg",
        ),
        (
            "crisismmd:4_0",
            "california_wildfires",
            "Wildfire flames spreading near Napa Valley homes and evacuation centers",
            "data_image/hurricane_maria/img_4.jpg",
        ),
        (
            "crisismmd:5_0",
            "srilanka_floods",
            "Volunteers distributing clean drinking water and food supplies to flood victims",
            "data_image/hurricane_maria/img_5.jpg",
        ),
        (
            "crisismmd:6_0",
            "srilanka_floods",
            "Watching a great cricket match tonight with friends and ordering pizza",
            "data_image/hurricane_maria/img_6.jpg",
        ),
        (
            "crisismmd:7_0",
            "california_wildfires",
            "Smoky skies over northern California towns after overnight wind shifts",
            "data_image/hurricane_maria/img_7.jpg",
        ),
    ]
    manifest = pd.DataFrame(
        [
            {
                "sample_id": sid,
                "dataset": "crisismmd",
                "event": ev,
                "text": txt,
                "image_path": path,
                "degenerate": False,
                "posted_at": pd.Timestamp("2017-09-25T12:00:00Z"),
            }
            for sid, ev, txt, path in rows
        ]
    )
    manifest.to_parquet(processed / "manifest.parquet")

    replay = pd.DataFrame(
        [
            {
                "post_id": "crisismmd:1_0",
                "status": "recycled",
                "origin_event": "hurricane_irma",
                "origin_post_id": "crisismmd:old_0",
                "phash_distance": 4,
            }
        ]
    )
    replay.to_parquet(processed / "provenance" / "replay_hurricane_maria.parquet")

    run = root / "runs" / "classifier" / "full-s0-20261204-223226"
    run.mkdir(parents=True)
    (run / "checkpoint.pt").write_bytes(b"ckpt")
    (run / "evaluation_complete.json").write_text(json.dumps({}), encoding="utf-8")
    preds = pd.DataFrame(
        [
            {
                "sample_id": "crisismmd:2_0",
                "abstain": False,
                "abstain_reason": None,
                "informative_label": "informative",
                "humanitarian_label": "infrastructure_and_utility_damage",
                "severity_label": "severe_damage",
                "disaster_type_label": "hurricane",
                "p_informative__informative": 0.98,
                "p_informative__not_informative": 0.02,
                "p_severity__severe_damage": 0.95,
                "p_humanitarian__rescue_volunteering_or_donation_effort": 0.05,
            },
            {
                "sample_id": "crisismmd:3_0",
                "abstain": False,
                "abstain_reason": None,
                "informative_label": "informative",
                "humanitarian_label": "infrastructure_and_utility_damage",
                "severity_label": "severe_damage",
                "disaster_type_label": "earthquake",
                "p_informative__informative": 0.97,
                "p_informative__not_informative": 0.03,
                "p_severity__severe_damage": 0.90,
                "p_humanitarian__rescue_volunteering_or_donation_effort": 0.05,
            },
            {
                "sample_id": "crisismmd:4_0",
                "abstain": False,
                "abstain_reason": None,
                "informative_label": "informative",
                "humanitarian_label": "other_relevant_information",
                "severity_label": "severe_damage",
                "disaster_type_label": "fire",
                "p_informative__informative": 0.96,
                "p_informative__not_informative": 0.04,
                "p_severity__severe_damage": 0.85,
                "p_humanitarian__rescue_volunteering_or_donation_effort": 0.05,
            },
            {
                "sample_id": "crisismmd:5_0",
                "abstain": False,
                "abstain_reason": None,
                "informative_label": "informative",
                "humanitarian_label": "rescue_volunteering_or_donation_effort",
                "severity_label": "mild_damage",
                "disaster_type_label": "flood",
                "p_informative__informative": 0.95,
                "p_informative__not_informative": 0.05,
                "p_severity__severe_damage": 0.20,
                "p_humanitarian__rescue_volunteering_or_donation_effort": 0.92,
            },
            {
                "sample_id": "crisismmd:6_0",
                "abstain": False,
                "abstain_reason": None,
                "informative_label": "not_informative",
                "humanitarian_label": "not_humanitarian",
                "severity_label": None,
                "disaster_type_label": "not_disaster",
                "p_informative__informative": 0.01,
                "p_informative__not_informative": 0.99,
                "p_severity__severe_damage": 0.01,
                "p_humanitarian__rescue_volunteering_or_donation_effort": 0.01,
            },
            {
                "sample_id": "crisismmd:7_0",
                "abstain": True,
                "abstain_reason": "low_confidence:humanitarian",
                "informative_label": "informative",
                "humanitarian_label": "other_relevant_information",
                "severity_label": "mild_damage",
                "disaster_type_label": "fire",
                "p_informative__informative": 0.91,
                "p_informative__not_informative": 0.09,
                "p_severity__severe_damage": 0.30,
                "p_humanitarian__rescue_volunteering_or_donation_effort": 0.20,
            },
        ]
    )
    preds.to_parquet(run / "predictions_official.parquet")

    out = tmp_path / "disaster_examples"
    setup_cli.build_demo_examples(out, root=root, run_dir=run, verify_live=False)

    assert (out / "DEMO_GUIDE.md").is_file()
    post1 = (out / "01_recycled_photo_maria_from_irma" / "post.txt").read_text(encoding="utf-8")
    assert "@user1" not in post1
    assert "https://t.co/" not in post1
    assert len(list(out.glob("0*_*/image.jpg"))) == 7


def test_install_demo_and_prepare_kaggle_require_raw_datasets(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Missing required raw datasets"):
        setup_cli.install_demo(tmp_path / "weights_drop", root=tmp_path)
    with pytest.raises(FileNotFoundError, match="Missing required raw datasets"):
        setup_cli.prepare_kaggle(root=tmp_path)
