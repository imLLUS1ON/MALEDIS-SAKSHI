"""Dataset chronology remains usable before the research artifacts exist."""

import pandas as pd

from maledis.app import data
from maledis.app import web_server as web


def test_preview_utc_windows_tweet_rollup_and_unknown_results(monkeypatch):
    rows = {}
    for sample, tweet, time in (
        ("a", "tweet-one", "2017-09-20T23:59:59Z"),
        ("b", "tweet-one", "2017-09-20T23:59:59Z"),
        ("c", None, "2017-09-21T00:00:00Z"),
        ("d", None, "2017-09-23T00:00:00Z"),
        ("e", None, None),
    ):
        rows[sample] = dict(
            sample_id=sample,
            tweet_id=tweet,
            posted_at=time,
            dataset="crisismmd",
            event="hurricane_maria",
            text="Flood report by @person https://example.org",
        )
    with monkeypatch.context() as patch:
        patch.setattr(web, "_manifest", lambda: rows)
        patch.setattr(web, "_aggregates", lambda: {})
        patch.setattr(web, "_thumbnail", lambda *args: None)
        web._preview_windows.cache_clear()
        try:
            result = web._replay_view("hurricane_maria", 1, "all", True)
            assert result["available"] and not result["evidence_ready"]
            assert [w["count"] for w in result["timeline"]] == [1, 1, 0, 1]
            assert result["counts"] == {"posts": 2, "informative": None, "recycled": None, "review": None}
            assert len(result["feed"]) == 1
            assert "@person" not in result["feed"][0]["text"]
            assert "https://" not in result["feed"][0]["text"]
            assert web._replay_view("hurricane_maria", 2, "all", True)["feed"] == []
            assert web._replay_view("hurricane_maria", 0, "flagged", True)["feed"] == []
            assert web._replay_view("hurricane_maria", 0, "severe", True)["feed"] == []
            assert web._replay_view("hurricane_maria", 999, "all", True)["window"] == 3
            assert not web._replay_view("unknown", 0, "all", True)["available"]
        finally:
            web._preview_windows.cache_clear()


def test_preview_has_no_rows_without_dated_posts(monkeypatch):
    monkeypatch.setattr(web, "_manifest", lambda: {})
    web._preview_windows.cache_clear()
    try:
        assert not web._preview_replay("hurricane_maria", 0, "all", True)["available"]
    finally:
        web._preview_windows.cache_clear()


def test_preview_replay_replaces_single_day_local_demo_and_enriches_provenance_and_predictions(tmp_path, monkeypatch):
    rows = {
        "a": dict(
            sample_id="a",
            tweet_id="tweet-one",
            posted_at="2017-09-20T12:00:00Z",
            dataset="crisismmd",
            event="hurricane_maria",
            text="Collapsed bridge on Highway 2",
        ),
        "b": dict(
            sample_id="b",
            tweet_id="tweet-one",
            posted_at="2017-09-20T12:00:00Z",
            dataset="crisismmd",
            event="hurricane_maria",
            text="Collapsed bridge on Highway 2",
        ),
        "c": dict(
            sample_id="c",
            tweet_id="tweet-two",
            posted_at="2017-09-21T15:00:00Z",
            dataset="crisismmd",
            event="hurricane_maria",
            text="Uncertain storm update",
        ),
    }
    demo_dir = tmp_path / "runs/local-generation/full-s0/hurricane_maria/20170920/aggregate/demo/full-s0/hurricane_maria"
    demo_dir.mkdir(parents=True)
    demo_window = demo_dir / "20170920T000000Z.json"
    demo_window.write_text("{}")
    single_day_source = data.AggregateSource(
        directory=demo_dir,
        model_id="full-s0",
        event="hurricane_maria",
        mode="demo",
        evidence_ready=True,
        windows=(demo_window,),
    )
    replay_df = pd.DataFrame(
        [
            {
                "post_id": "b",
                "status": "recycled",
                "origin_post_id": "orig-1",
                "origin_event": "hurricane_irma",
                "origin_first_seen": pd.Timestamp("2017-09-07T12:00:00Z"),
            }
        ]
    )
    preds_df = pd.DataFrame(
        [
            {
                "sample_id": "a",
                "informative_label": "informative",
                "humanitarian_label": "infrastructure_and_utility_damage",
                "severity_label": "severe_damage",
                "abstain": False,
                "model_id": "full-s0",
            },
            {
                "sample_id": "c",
                "informative_label": "not_informative",
                "humanitarian_label": None,
                "severity_label": None,
                "abstain": True,
                "model_id": "full-s0",
            },
        ]
    )
    with monkeypatch.context() as patch:
        patch.setattr(web, "_manifest", lambda: rows)
        patch.setattr(web, "_aggregates", lambda: {"hurricane_maria": single_day_source})
        patch.setattr(web, "_replay", lambda event: replay_df if event == "hurricane_maria" else pd.DataFrame())
        patch.setattr(web, "_predictions", lambda: (preds_df, "test"))
        patch.setattr(web, "_thumbnail", lambda sid, *args, **kwargs: f"thumb:{sid}")
        web._preview_windows.cache_clear()
        web._prediction_lookup.cache_clear()
        try:
            assert web._use_preview_timeline("hurricane_maria", single_day_source) is True
            day0 = web._replay_view("hurricane_maria", 0, "all", True)
            assert day0["available"] is True
            assert day0["window_count"] == 2
            assert [w["recycled"] for w in day0["timeline"]] == [1, 0]
            assert day0["counts"] == {"posts": 1, "informative": 1, "recycled": 1, "review": 0}
            assert day0["model"] == "full-s0"

            flagged = web._replay_view("hurricane_maria", 0, "flagged", True)
            assert len(flagged["feed"]) == 1
            assert flagged["feed"][0]["origin_event"] == "Hurricane Irma"
            assert flagged["feed"][0]["origin_image"] == "thumb:orig-1"

            severe = web._replay_view("hurricane_maria", 0, "severe", True)
            assert len(severe["feed"]) == 1
            assert "severe" in str(severe["feed"][0]["severity"]).lower()

            day1 = web._replay_view("hurricane_maria", 1, "all", True)
            assert day1["counts"] == {"posts": 2, "informative": 1, "recycled": 1, "review": 1}
        finally:
            web._preview_windows.cache_clear()
            web._prediction_lookup.cache_clear()
