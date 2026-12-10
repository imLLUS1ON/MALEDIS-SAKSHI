"""Dataset chronology remains usable before the research artifacts exist."""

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
