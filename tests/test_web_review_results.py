"""Current local predictions feed review; dev scores stay separate from archives."""

import json

import pandas as pd
import pytest

from sakshi.app import data
from sakshi.app import web_server as web


def test_local_queue_decisions_roundtrip_and_validation(tmp_path, monkeypatch):
    run = tmp_path / "runs/classifier/crisismmd-local-s0-20261031-060721"
    run.mkdir(parents=True)
    for name in ("checkpoint.pt", "config.yaml", "label_maps.json"):
        (run / name).touch()
    (run / "env.json").write_text(json.dumps({"model_id": "local-model"}))
    prediction_path = tmp_path / "runs/local-generation" / run.name / "hurricane_maria/20170920/predictions.parquet"
    prediction_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "sample_id": ["one", "two"],
            "model_id": ["local-model"] * 2,
            "abstain": [True, False],
            "abstain_reason": ["low_confidence:informative", None],
        }
    ).to_parquet(prediction_path)
    monkeypatch.setattr(web, "ROOT", tmp_path)
    monkeypatch.setattr(web, "_predictions", lambda: data.classifier_predictions(tmp_path))
    monkeypatch.setattr(web, "_replay", lambda event: pd.DataFrame())
    monkeypatch.setattr(web, "_manifest", lambda: {"one": {"text": "Flood report by @someone", "event": "hurricane_maria"}})
    monkeypatch.setattr(web, "_thumbnail", lambda *args: None)
    queue = web._review_view("pending", True)
    assert queue["total"] == queue["pending"] == 1
    assert "local demo" in queue["source"] and "@someone" not in queue["items"][0]["text"]
    token = queue["items"][0]["token"]
    assert web._save_review(token, "confirm") == {"saved": True}
    assert web._review_view("pending", True)["pending"] == 0
    assert web._review_view("all", True)["items"][0]["decision"] == "confirm"
    web._save_review(token, "dismiss")
    assert web._decisions()["one"]["decision"] == "dismiss"
    assert len(web._decision_path().read_text().splitlines()) == 2
    with pytest.raises(ValueError, match="Invalid"):
        web._save_review(token, "wrong")
    with pytest.raises(ValueError, match="unavailable"):
        web._save_review("unknown-token", "confirm")


def test_current_local_dev_scores_and_archived_report_selection(tmp_path, monkeypatch):
    run = tmp_path / "local-run"
    run.mkdir()
    run = run.rename(tmp_path / "crisismmd-local-s0-20261031-060721")
    (run / "metrics_dev.json").write_text(json.dumps({"informative": 0.75, "humanitarian": 0.56, "severity": 0.59}))
    archive = tmp_path / "reports/results/classifier_three_seed.md"
    archive.parent.mkdir(parents=True)
    archive.write_text("# Archived official report\n")
    monkeypatch.setattr(web, "ROOT", tmp_path)
    monkeypatch.setattr(data, "classifier_run", lambda root: run)
    current = web._results_view(None, True)
    assert current["selected"] == "local_classifier_dev"
    assert "75.00" in current["content"] and "not official test" in current["content"]
    assert current["figures"] == []
    assert web._results_view("classifier_three_seed", True)["content"] == "# Archived official report"
