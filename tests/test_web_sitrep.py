"""The fieldroom displays real sitrep artifacts and preserves failure diagnostics."""

import json

import pandas as pd

from maledis.app import data
from maledis.app import web_server as web


def test_sitrep_pids_citations_demo_scope_and_failures(tmp_path, monkeypatch):
    directory = tmp_path / "runs/sitreps/model/hurricane_maria"
    directory.mkdir(parents=True)
    window = directory / "20170920T000000Z.json"
    window.write_text(
        json.dumps(
            {
                "event": "hurricane_maria",
                "window": {"start": "2017-09-20T00:00:00Z", "end": "2017-09-21T00:00:00Z"},
                "models": {"classifier": "model", "llm": "ollama:qwen", "nli": "nli"},
                "input": {"pids": {"P1": "sample"}},
                "system_lines": ["1 observed post."],
                "sentences": [
                    {
                        "id": "S1",
                        "text": "Road is flooded.",
                        "round": 0,
                        "accepted": False,
                        "citations": ["P1"],
                        "gates": {"entailment": {"passed": False, "detail": "unsupported"}},
                    }
                ],
                "generation_failures": 1,
                "generation_errors": ["backend timeout"],
                "verification_rate": {"initial": 0, "final": 0},
            }
        ),
        encoding="utf-8",
    )
    (directory / "complete.json").write_text(json.dumps({"windows": 1, "mode": "demo"}), encoding="utf-8")
    monkeypatch.setattr(web, "_sitreps", lambda: data.sitreps(tmp_path))
    monkeypatch.setattr(web, "_manifest", lambda: {"sample": {"sample_id": "sample", "text": "Road is flooded. @person"}})
    monkeypatch.setattr(web, "_thumbnail", lambda *args: None)
    report = web._sitrep_view("hurricane_maria", 99, True)
    assert report["available"] and report["window"] == 0
    assert "LOEO" in report["verification_note"] and report["mode"] == "demo"
    assert "@person" not in report["citations"]["P1"]["text"]
    assert report["sentences"][0]["failed_gates"][0]["name"] == "entailment"
    assert report["generation_errors"] == ["backend timeout"] and report["generation_failures"] == 1


def test_local_demo_replay_uses_its_bound_provenance(tmp_path):
    root = tmp_path / "runs/local-generation/job"
    directory = root / "aggregate/demo/model/hurricane_maria"
    directory.mkdir(parents=True)
    provenance = root / "provenance.parquet"
    pd.DataFrame({"post_id": ["sample"], "status": ["novel"]}).to_parquet(provenance)
    (directory / "20170920T000000Z.json").write_text(json.dumps({"model_id": "model", "event": "hurricane_maria"}))
    (directory / "complete.json").write_text(json.dumps({"windows": 1, "mode": "demo", "evidence_ready": True}))
    (directory / "tweets.parquet").touch()
    signature = directory / "inputs.json"
    signature.write_text(json.dumps({"provenance": {"path": str(provenance)}}))
    assert data.replay(tmp_path, "hurricane_maria").status.tolist() == ["novel"]
    # A local marker cannot redirect the app to files outside the demo directory.
    outside = tmp_path / "outside.parquet"
    pd.DataFrame({"status": ["recycled"]}).to_parquet(outside)
    signature.write_text(json.dumps({"provenance": {"path": str(outside)}}))
    assert data.replay(tmp_path, "hurricane_maria").empty
