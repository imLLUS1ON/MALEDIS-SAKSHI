"""The dashboard selects completed captioned research artifacts when available."""

import json

from maledis.app import data


def _artifact(root, folder, event, *, sitrep):
    directory = root / "runs" / folder / "model" / event
    directory.mkdir(parents=True)
    window = directory / "20170827T000000Z.json"
    window.write_text(json.dumps({"event": event, "model_id": "model", "models": {"classifier": "model"}}) + "\n")
    (directory / "complete.json").write_text(json.dumps({"windows": 1, "mode": "loeo", "evidence_ready": True}) + "\n")
    if not sitrep:
        (directory / "tweets.parquet").touch()
    return directory


def test_captioned_artifacts_take_priority(tmp_path):
    event = "hurricane_harvey"
    _artifact(tmp_path, "aggregate", event, sitrep=False)
    captioned_aggregate = _artifact(tmp_path, "aggregate_captioned", event, sitrep=False)
    _artifact(tmp_path, "sitreps_hf", event, sitrep=True)
    captioned_sitrep = _artifact(tmp_path, "sitreps_hf_captioned", event, sitrep=True)
    assert data.preferred_aggregates(tmp_path)[event].directory == captioned_aggregate
    assert data.sitreps(tmp_path)[event].directory == captioned_sitrep


def test_live_dashboard_selects_frozen_full_classifier(tmp_path):
    base = tmp_path / "runs" / "classifier"
    full = base / "full-s0-20261024-062724"
    full.mkdir(parents=True)
    (full / "checkpoint.pt").touch()
    (full / "evaluation_complete.json").touch()
    ablation = base / "b4_disaster_type-s2-20261026-103346"
    ablation.mkdir()
    (ablation / "checkpoint.pt").touch()
    incomplete = base / "full-s0-20261027-000000"
    incomplete.mkdir()
    (incomplete / "checkpoint.pt").touch()

    assert data.classifier_run(tmp_path) == full


def test_live_dashboard_falls_back_only_to_local_multimodal_checkpoint(tmp_path):
    base = tmp_path / "runs" / "classifier"
    local = base / "crisismmd-local-lr1e5-s0-20261031-065833"
    local.mkdir(parents=True)
    for name in ("checkpoint.pt", "config.yaml", "label_maps.json"):
        (local / name).touch()
    ablation = base / "single-humanitarian-s0-20261031-120000"
    ablation.mkdir()
    (ablation / "checkpoint.pt").touch()
    assert data.classifier_run(tmp_path) == local
    frozen = base / "full-s0-20261024-062724"
    frozen.mkdir()
    (frozen / "checkpoint.pt").touch()
    (frozen / "evaluation_complete.json").touch()
    assert data.classifier_run(tmp_path) == frozen
