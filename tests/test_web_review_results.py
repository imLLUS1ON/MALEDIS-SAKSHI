"""Current local predictions feed review; dev scores stay separate from archives."""

import base64
import io
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from PIL import Image

from maledis.app import data
from maledis.app import web_server as web
from maledis.types import HeadOutput, ProvenanceResult, ProvStatus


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


def test_live_review_queue_enqueue_decide_and_clear(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "ROOT", tmp_path)
    monkeypatch.setattr(web, "_predictions", lambda: (pd.DataFrame(), "empty"))
    monkeypatch.setattr(web, "_replay", lambda event: pd.DataFrame())
    monkeypatch.setattr(web, "_manifest", lambda: {})

    empty_live = web._review_view("pending", True, source="live")
    assert empty_live["mode"] == "live"
    assert empty_live["total"] == empty_live["pending"] == empty_live["live_review_pending"] == 0

    entry = {
        "token": "live_deadbeef0123456789abcd",
        "kind": "abstained",
        "reason": "low_confidence:humanitarian",
        "text": "Flooded road near San Juan bridge",
        "event": "Hurricane Maria",
        "image": None,
        "decision": None,
        "queued_at": "2026-12-08T12:00:00Z",
    }
    web._append_live_queue(entry)
    assert (tmp_path / "runs/review/live_queue.jsonl").is_file()

    live = web._review_view("pending", True, source="live")
    assert live["total"] == live["pending"] == live["live_review_pending"] == 1
    assert live["items"][0]["token"] == entry["token"]
    assert live["items"][0]["reason"] == "low_confidence:humanitarian"

    # Classifier archive preset stays completely isolated from live Check a Post items.
    classifier = web._review_view("pending", True)
    assert classifier["mode"] == "classifier"
    assert classifier["total"] == 0
    assert classifier["live_review_pending"] == 1

    # Saving a decision on a live token updates live_queue.jsonl and drops pending to 0.
    assert web._save_review(entry["token"], "confirm") == {"saved": True}
    after = web._review_view("pending", True, source="live")
    assert after["total"] == 1
    assert after["pending"] == 0
    assert after["reviewed"] == 1
    assert after["live_review_pending"] == 0
    all_live = web._review_view("all", True, source="live")
    assert all_live["items"][0]["decision"] == "confirm"

    # Clearing the live queue deletes live_queue.jsonl and resets counts.
    assert web._clear_live_queue() == {"cleared": True, "live_review_pending": 0}
    assert not (tmp_path / "runs/review/live_queue.jsonl").exists()
    assert web._review_view("all", True, source="live")["total"] == 0


def test_review_reviewed_approved_dismissed_lenses(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "ROOT", tmp_path)
    monkeypatch.setattr(
        web,
        "_predictions",
        lambda: (
            pd.DataFrame(
                {
                    "sample_id": ["a1", "a2", "a3"],
                    "model_id": ["local-model"] * 3,
                    "abstain": [True, True, True],
                    "abstain_reason": ["low_confidence:informative"] * 3,
                }
            ),
            "test-archive",
        ),
    )
    monkeypatch.setattr(web, "_replay", lambda event: pd.DataFrame())
    monkeypatch.setattr(
        web,
        "_manifest",
        lambda: {
            "a1": {"text": "Bridge collapsed", "event": "hurricane_maria"},
            "a2": {"text": "Fake storm photo", "event": "hurricane_maria"},
            "a3": {"text": "Pending post", "event": "hurricane_maria"},
        },
    )
    monkeypatch.setattr(web, "_thumbnail", lambda *args: None)

    # 1. Classifier preset: approve a1, dismiss a2, leave a3 pending.
    tok_a1, tok_a2 = web._token("a1"), web._token("a2")
    web._save_review(tok_a1, "confirm")
    web._save_review(tok_a2, "dismiss")

    clf_reviewed = web._review_view("reviewed", True, source="classifier")
    assert clf_reviewed["reviewed"] == 2
    assert clf_reviewed["approved"] == 1
    assert clf_reviewed["dismissed"] == 1
    assert [item["decision"] for item in clf_reviewed["items"]] == ["dismiss", "confirm"]

    clf_approved = web._review_view("approved", True, source="classifier")
    assert clf_approved["shown"] == 1
    assert clf_approved["items"][0]["token"] == tok_a1
    assert clf_approved["items"][0]["decision"] == "confirm"

    clf_dismissed = web._review_view("dismissed", True, source="classifier")
    assert clf_dismissed["shown"] == 1
    assert clf_dismissed["items"][0]["token"] == tok_a2
    assert clf_dismissed["items"][0]["decision"] == "dismiss"

    # 2. Live preset: enqueue 2 items, approve first, dismiss second.
    for tok, text in (("live_1111", "Live approved post"), ("live_2222", "Live dismissed post")):
        web._append_live_queue(
            {
                "token": tok,
                "kind": "abstained",
                "reason": "low_confidence:humanitarian",
                "text": text,
                "event": "Hurricane Maria",
                "image": None,
                "decision": None,
                "queued_at": "2026-12-08T12:00:00Z",
            }
        )
    web._save_review("live_1111", "confirm")
    web._save_review("live_2222", "dismiss")

    live_reviewed = web._review_view("reviewed", True, source="live")
    assert live_reviewed["reviewed"] == 2
    assert live_reviewed["approved"] == 1
    assert live_reviewed["dismissed"] == 1
    assert live_reviewed["live_review_pending"] == 0
    assert [item["token"] for item in live_reviewed["items"]] == ["live_2222", "live_1111"]

    live_approved = web._review_view("approved", True, source="live")
    assert [item["token"] for item in live_approved["items"]] == ["live_1111"]

    live_dismissed = web._review_view("dismissed", True, source="live")
    assert [item["token"] for item in live_dismissed["items"]] == ["live_2222"]


def test_parse_post_time_accepts_indian_and_iso_formats():
    assert web._parse_post_time("") is None
    assert web._parse_post_time("25/09/2017 12:00").strftime("%Y-%m-%d %H:%M") == "2017-09-25 12:00"
    assert web._parse_post_time("22-09-2017 14:30").strftime("%Y-%m-%d %H:%M") == "2017-09-22 14:30"
    assert web._parse_post_time("25/09/2017 02:30 PM").strftime("%Y-%m-%d %H:%M") == "2017-09-25 14:30"
    assert web._parse_post_time("25/09/2017").strftime("%Y-%m-%d %H:%M") == "2017-09-25 00:00"
    assert web._parse_post_time("2017-09-25T12:00").strftime("%Y-%m-%d %H:%M") == "2017-09-25 12:00"
    with pytest.raises(ValueError, match="Invalid post date/time"):
        web._parse_post_time("not-a-date")


def test_classify_enqueues_seen_before_origin_and_parses_time_without_event(tmp_path, monkeypatch):
    assert "seen_before" in web._LIVE_FLAGGED_ORIGINS

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(120, 140, 160)).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")

    head = HeadOutput(label="informative", probs={"informative": 0.95}, status="predicted")
    prediction = SimpleNamespace(
        informative=head,
        humanitarian=head,
        severity=head,
        disaster_type=head,
        abstain=False,
        abstain_reason=None,
        modality_weights={"text": 0.5, "image": 0.5},
        model_id="test-model",
    )
    fake_result = SimpleNamespace(prediction=prediction, text_clean="Flooded street")
    fake_predictor = SimpleNamespace(_live_clip=None, dashboard_calibrated=True)

    calls: list[tuple[str | None, datetime | None]] = []

    class FakeIndex:
        live_featurizer = None

        def check(self, *, image, event, time):
            calls.append((event, time))
            return ProvenanceResult(
                post_id="live-upload",
                status=ProvStatus.SEEN_BEFORE,
                tier="clip",
                similarity=0.98,
                phash_distance=None,
                origin_post_id=None,
                origin_event="hurricane_maria",
                origin_first_seen=datetime(2017, 9, 20, 12, 0, tzinfo=timezone.utc),
                top_match_post_id=None,
                query_time=time,
                query_is_graphic=False,
                index_size=100,
            )

    monkeypatch.setattr(web, "ROOT", tmp_path)
    monkeypatch.setattr(web, "_predictor", lambda: fake_predictor)
    monkeypatch.setattr(web, "_index", lambda *args, **kwargs: FakeIndex())
    monkeypatch.setattr("maledis.app.live.classify", lambda predictor, text, image: fake_result)

    # 1. Valid time with no event still parses time and enqueues seen_before to live review.
    response = web._classify({"text": "Flooded street", "image": encoded, "time": "25/09/2017 12:00"})
    assert calls[-1] == (None, datetime(2017, 9, 25, 12, 0, tzinfo=timezone.utc))
    assert response["origin"]["status"] == "seen_before"
    assert response["queued_for_review"] is True
    assert response["live_review_pending"] == 1

    pending = web._review_view("pending", True, source="live")
    assert pending["pending"] == 1
    assert pending["items"][0]["kind"] == "seen_before"
    assert "seen before" in pending["items"][0]["reason"].lower()

    # 2. Empty time with no event yields (None, None).
    web._classify({"text": "Flooded street", "image": encoded, "time": ""})
    assert calls[-1] == (None, None)

    # 3. Valid event with empty time keeps event=None when time is None.
    web._classify({"text": "Flooded street", "image": encoded, "event": "hurricane_maria", "time": ""})
    assert calls[-1] == (None, None)


def test_model_device_selection_and_live_clip_device_matching(tmp_path, monkeypatch):
    import numpy as np
    import torch

    from maledis.app import live
    from maledis.data.features import TOKEN_SHAPE
    from maledis.models.predict import Predictor

    # 1. web._model() defaults to "auto" and honors MALEDIS_DEVICE.
    run = tmp_path / "runs" / "classifier" / "full-s0-test"
    run.mkdir(parents=True)
    for name in ("temperatures.json", "thresholds.json"):
        (run / name).touch()
    seen_devices: list[str] = []

    def fake_from_run(path, *, device="auto"):
        seen_devices.append(device)
        return SimpleNamespace(device=torch.device("cpu"))

    monkeypatch.setattr(web, "ROOT", tmp_path)
    monkeypatch.setattr(data, "classifier_run", lambda root: run)
    monkeypatch.setattr(Predictor, "from_run", staticmethod(fake_from_run))

    monkeypatch.delenv("MALEDIS_DEVICE", raising=False)
    pred = web._model()
    assert seen_devices[-1] == "auto"
    assert pred.dashboard_calibrated is True

    monkeypatch.setenv("MALEDIS_DEVICE", "cpu")
    web._model()
    assert seen_devices[-1] == "cpu"

    # 2. web._classify() exposes predictor.device in the response payload.
    head = HeadOutput(label="informative", probs={"informative": 0.9}, status="predicted")
    fake_prediction = SimpleNamespace(
        informative=head,
        humanitarian=head,
        severity=head,
        disaster_type=head,
        abstain=False,
        abstain_reason=None,
        modality_weights={"text": 1.0, "image": 0.0},
        model_id="test-model",
    )
    fake_predictor = SimpleNamespace(device=torch.device("cuda", 0), _live_clip=None, dashboard_calibrated=True)
    with monkeypatch.context() as mp:
        mp.setattr(web, "_predictor", lambda: fake_predictor)
        mp.setattr(
            "maledis.app.live.classify",
            lambda p, text, img: SimpleNamespace(prediction=fake_prediction, text_clean="Alert"),
        )
        classified = web._classify({"text": "Alert"})
    assert classified["device"] == "cuda:0"

    # 3. live.classify() passes str(predictor.device) to ClipFeaturizer.
    clip_devices: list[str] = []

    class FakeClip:
        def __init__(self, *, device="auto"):
            clip_devices.append(device)

        def encode(self, images):
            return np.zeros((len(images), *TOKEN_SHAPE), dtype=np.float32), None

    monkeypatch.setattr(live, "ClipFeaturizer", FakeClip)
    img = Image.new("RGB", (16, 16), color=(10, 20, 30))
    dummy_pred = SimpleNamespace(
        device=torch.device("cuda", 0),
        _live_clip=None,
        _predict_batch=lambda items: [(fake_prediction, None)],
    )
    live.classify(dummy_pred, "Alert", img)
    assert clip_devices == ["cuda:0"]

    # 4. live.explain() calls torch.cuda.empty_cache() in finally for cuda devices only.
    cache_clears = 0

    def fake_empty_cache():
        nonlocal cache_clears
        cache_clears += 1

    monkeypatch.setattr(torch.cuda, "empty_cache", fake_empty_cache)
    monkeypatch.setattr(live, "example_for", lambda p, r: (None, None))

    live.explain(SimpleNamespace(device=torch.device("cpu")), SimpleNamespace(), "severity")
    assert cache_clears == 0

    live.explain(SimpleNamespace(device=torch.device("cuda", 0)), SimpleNamespace(), "severity")
    assert cache_clears == 1
