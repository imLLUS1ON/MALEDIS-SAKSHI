"""Loopback-only, framework-free HTTP interface for the MALEDIS presentation app."""

from __future__ import annotations

import base64
import io
import json
import os
import secrets
import threading
from contextlib import suppress
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from maledis import paths
from maledis.app import data
from maledis.app.privacy import decode_upload, display_text, load_thumbnail, non_english_warning, presentation_image
from maledis.data.events import EVENTS

ROOT = Path(os.environ.get("MALEDIS_APP_ROOT", paths.REPO)).expanduser().resolve()
WEB = Path(__file__).with_name("web")
_KEY = secrets.token_bytes(32)
_INFERENCE_LOCK = threading.RLock()
_LIVE: dict[str, object] = {}
_LIVE_ORDER: list[str] = []
_FEATURED_QUERY = "crisismmd:912163976850690050_0"
_FEATURED_ORIGIN = "crisismmd:909769085721956352_0"


def _known(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    answer = str(value).strip()
    return answer if answer and answer.lower() not in {"nan", "none", "null"} else None


def _human(value: object) -> str:
    return (_known(value) or "not available").replace("_", " ").capitalize()


def _event_name(value: object) -> str:
    names = {
        "srilanka_floods": "Sri Lanka floods",
        "hurricane_harvey": "Hurricane Harvey",
        "hurricane_irma": "Hurricane Irma",
        "hurricane_maria": "Hurricane Maria",
        "mexico_earthquake": "Mexico earthquake",
        "iraq_iran_earthquake": "Iraq–Iran earthquake",
        "california_wildfires": "California wildfires",
    }
    return names.get(_known(value), _human(value))


@lru_cache(maxsize=1)
def _manifest() -> dict[str, dict]:
    frame = data.manifest(ROOT)
    return {str(row["sample_id"]): row for row in frame.to_dict("records")} if not frame.empty else {}


@lru_cache(maxsize=1)
def _aggregates() -> dict[str, data.AggregateSource]:
    return data.preferred_aggregates(ROOT)


@lru_cache(maxsize=1)
def _sitreps() -> dict[str, data.SitrepSource]:
    return data.sitreps(ROOT)


@lru_cache(maxsize=12)
def _tweets(directory: str) -> pd.DataFrame:
    return pd.read_parquet(Path(directory) / "tweets.parquet")


@lru_cache(maxsize=12)
def _windows(directory: str) -> tuple[dict, ...]:
    source = next((item for item in _aggregates().values() if str(item.directory) == directory), None)
    return tuple(data.read_json(path) for path in source.windows) if source else ()


@lru_cache(maxsize=12)
def _replay(event: str) -> pd.DataFrame:
    return data.replay(ROOT, event)


@lru_cache(maxsize=1)
def _predictions() -> tuple[pd.DataFrame, str]:
    return data.classifier_predictions(ROOT)


def _image_url(image, *, max_side: int = 512) -> str | None:
    if image is None:
        return None
    output = io.BytesIO()
    image.thumbnail((max_side, max_side))
    image.save(output, format="WEBP", quality=80)
    return "data:image/webp;base64," + base64.b64encode(output.getvalue()).decode("ascii")


@lru_cache(maxsize=1024)
def _thumbnail(sample_id: str, presentation: bool, max_side: int = 360) -> str | None:
    row = _manifest().get(sample_id)
    image = load_thumbnail(data.image_path(ROOT, row), presentation=presentation, max_side=max_side)
    return _image_url(image, max_side=max_side)


def _summary() -> dict:
    sources = _aggregates()
    reports = data.report_files(ROOT)
    checkpoint = data.classifier_run(ROOT)
    events = []
    for event, source in sources.items():
        if _use_preview_timeline(event, source):
            events.append(
                {
                    "id": event,
                    "name": _event_name(event),
                    "windows": len(_preview_windows(event)),
                    "evidence_ready": False,
                }
            )
        else:
            events.append(
                {
                    "id": event,
                    "name": _event_name(event),
                    "windows": len(source.windows),
                    "evidence_ready": source.evidence_ready,
                }
            )
    events.extend(
        {"id": event, "name": _event_name(event), "windows": len(_preview_windows(event)), "evidence_ready": False}
        for event in EVENTS
        if event not in sources and _preview_windows(event)
    )
    return {
        "classifier": bool(checkpoint),
        "events": events,
        "sitrep_events": [_event_name(event) for event in _sitreps()],
        "report_count": len(reports),
        "provenance_events": len(list((ROOT / "data" / "processed" / "provenance").glob("replay_*.parquet"))),
        "model_name": checkpoint.name if checkpoint else None,
        "headline_metrics": _headline_metrics(),
        "live_review_pending": _live_review_pending_count(),
    }


def _headline_metrics() -> list[dict]:
    """Read the frozen three-seed table so the presentation chart cannot drift."""
    path = ROOT / "reports" / "results" / "classifier_three_seed.md"
    if not path.is_file():
        return []
    labels = {
        "Informativeness": "Informativeness",
        "Humanitarian": "Humanitarian",
        "Disaster type, combined": "Disaster type",
        "Severity, DMD": "Severity · DMD",
    }
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 6 or cells[0] not in labels:
            continue
        try:
            mean = float(cells[-1].split("±", 1)[0].strip())
        except ValueError:
            continue
        if 0 <= mean <= 1:
            found[cells[0]] = {"label": labels[cells[0]], "value": mean}
    return [found[label] for label in labels if label in found]


def _featured_case() -> dict:
    """A frozen, face-blurred near-duplicate pair for the presentation cover."""
    replay = _replay("hurricane_maria")
    match = replay.loc[replay.post_id.eq(_FEATURED_QUERY)] if not replay.empty else replay
    if len(match) != 1:
        return {"available": False}
    row = match.iloc[0]
    if row["status"] != "recycled" or row["origin_post_id"] != _FEATURED_ORIGIN:
        return {"available": False}
    current = _thumbnail(_FEATURED_QUERY, True, max_side=740)
    earlier = _thumbnail(_FEATURED_ORIGIN, True, max_side=740)
    if not current or not earlier:
        return {"available": False}
    return {
        "available": True,
        "current_image": current,
        "origin_image": earlier,
        "current_event": "Hurricane Maria",
        "origin_event": "Hurricane Irma",
        "current_date": pd.Timestamp(row["posted_at"]).strftime("%d %b %Y").upper(),
        "origin_date": pd.Timestamp(row["origin_first_seen"]).strftime("%d %b %Y").upper(),
        "phash_distance": int(row["phash_distance"]),
        "status": "System-flagged image reuse; human review pending",
    }


def _featured_analysis(presentation: bool) -> dict:
    """Run the pinned case through the same live path as a user upload."""
    case = _featured_case()
    source = _manifest().get(_FEATURED_QUERY)
    if not case["available"] or source is None:
        raise ValueError("Featured case is unavailable on this laptop")
    replay = _replay("hurricane_maria")
    row = replay.loc[replay.post_id.eq(_FEATURED_QUERY)].iloc[0]
    return _classify(
        {
            "text": _known(source.get("text")) or "",
            "image": case["current_image"].split(",", 1)[1],
            "filename": "featured-case.webp",
            "event": "hurricane_maria",
            "time": pd.Timestamp(row["posted_at"]).isoformat(),
            "presentation": presentation,
        }
    )


def _use_preview_timeline(event: str, source: data.AggregateSource | None) -> bool:
    if source is None:
        return True
    if len(source.windows) <= 1 and "local-generation" in source.directory.parts:
        return len(_preview_windows(event)) > 1
    return False


@lru_cache(maxsize=1)
def _prediction_lookup() -> dict[str, dict]:
    frame, _ = _predictions()
    if frame.empty or "sample_id" not in frame:
        return {}
    cols = [
        c for c in ("sample_id", "informative_label", "humanitarian_label", "severity_label", "abstain", "model_id") if c in frame
    ]
    return {str(row["sample_id"]): row for row in frame[cols].to_dict("records")}


@lru_cache(maxsize=7)
def _preview_windows(event: str) -> tuple[tuple[pd.Timestamp, pd.DataFrame], ...]:
    """Build UTC chronology from dataset posts, without inventing model outputs."""
    if event not in EVENTS:
        return ()
    rows = [row for row in _manifest().values() if row.get("dataset") == "crisismmd" and row.get("event") == event]
    if not rows:
        return ()
    frame = pd.DataFrame(rows)
    frame["posted_at"] = pd.to_datetime(frame.posted_at, utc=True, errors="coerce")
    frame = frame.dropna(subset=["posted_at"]).sort_values(["posted_at", "sample_id"], kind="stable")
    # One observed post per tweet; missing tweet IDs remain independent samples.
    frame["post_key"] = frame.tweet_id.where(frame.tweet_id.notna(), frame.sample_id)
    grouped_ids = frame.groupby("post_key", sort=False)["sample_id"].apply(lambda s: [str(v) for v in s]).to_dict()
    frame = frame.drop_duplicates("post_key").copy()
    if frame.empty:
        return ()
    frame["sample_ids"] = frame["post_key"].map(grouped_ids)
    days = pd.date_range(frame.posted_at.min().floor("D"), frame.posted_at.max().floor("D"), freq="D")
    return tuple((day, frame.loc[(frame.posted_at >= day) & (frame.posted_at < day + pd.Timedelta(days=1))]) for day in days)


def _match_provenance(sample_ids: list[str], origins: dict[str, dict]) -> dict | None:
    matched = [origins[sid] for sid in sample_ids if sid in origins]
    if not matched:
        return None
    for row in matched:
        if row.get("status") == "recycled":
            return row
    for row in matched:
        if row.get("status") in _LIVE_FLAGGED_ORIGINS:
            return row
    return matched[0]


def _match_prediction(sample_ids: list[str], preds: dict[str, dict]) -> dict | None:
    for sid in sample_ids:
        if sid in preds:
            return preds[sid]
    return None


def _preview_replay(event: str, index: int, lens: str, presentation: bool) -> dict:
    windows = _preview_windows(event)
    if not windows:
        return {"available": False, "message": "No dated event posts are available locally.", "command": "maledis-data prepare"}
    index = min(max(index, 0), len(windows) - 1)
    replay_frame = _replay(event)
    origins = {str(row["post_id"]): row for row in replay_frame.to_dict("records")} if not replay_frame.empty else {}
    preds = _prediction_lookup()

    has_any_prov = False
    has_any_preds = False
    model_name = "Dataset chronology (analysis pending)"
    timeline = []
    day_totals: list[tuple[int, int, int, int]] = []
    current_enriched: list[tuple[dict, dict | None, dict | None]] = []

    for day_idx, (day, rows) in enumerate(windows):
        recycled_count = 0
        informative_count = 0
        review_count = 0
        records = rows.to_dict("records")
        for row in records:
            sids = [str(s) for s in (row.get("sample_ids") or [row["sample_id"]])]
            origin = _match_provenance(sids, origins) if origins else None
            pred = _match_prediction(sids, preds) if preds else None
            if origin is not None:
                has_any_prov = True
                if origin.get("status") == "recycled":
                    recycled_count += 1
            if pred is not None:
                has_any_preds = True
                if _known(pred.get("model_id")):
                    model_name = str(pred["model_id"])
                if pred.get("informative_label") == "informative":
                    informative_count += 1
                if bool(pred.get("abstain")):
                    review_count += 1
            if day_idx == index:
                current_enriched.append((row, origin, pred))
        timeline.append({"date": day.strftime("%Y-%m-%d"), "count": len(records), "recycled": recycled_count})
        day_totals.append((len(records), informative_count, recycled_count, review_count))

    begin, frame = windows[index]
    flagged_statuses = {"recycled", "cross_event_concurrent", "match_undated", "template_match"}
    if lens == "flagged":
        shown = [(r, o, p) for r, o, p in current_enriched if o is not None and o.get("status") in flagged_statuses]
    elif lens == "severe":
        shown = [(r, o, p) for r, o, p in current_enriched if p is not None and p.get("severity_label") == "severe_damage"]
    else:
        shown = current_enriched

    cards = []
    for row, origin, pred in shown[:8]:
        prov_status = _known(origin.get("status")) if origin else None
        is_recycled = prov_status == "recycled"
        origin_id = str(origin.get("origin_post_id")) if is_recycled and _known(origin.get("origin_post_id")) else ""
        status_text = (
            prov_status.replace("_", " ")
            if prov_status
            else (
                "Origin not assessed"
                if not has_any_prov
                else ("origin unassessed" if _known(row.get("image_path")) else "no image")
            )
        )
        cards.append(
            {
                "text": display_text(_known(row.get("text")) or "Image-only post"),
                "time": row["posted_at"].strftime("%Y-%m-%d %H:%M"),
                "category": _human(pred.get("humanitarian_label")) if pred else "Classification pending",
                "severity": _human(pred.get("severity_label")) if pred and _known(pred.get("severity_label")) else None,
                "status": status_text,
                "recycled": is_recycled,
                "image": _thumbnail(str(row["sample_id"]), presentation),
                "origin_image": _thumbnail(origin_id, presentation) if origin_id else None,
                "origin_event": _event_name(origin.get("origin_event")) if is_recycled else None,
                "origin_date": str(origin.get("origin_first_seen"))[:16] if is_recycled else None,
            }
        )

    cum = day_totals[: index + 1]
    return {
        "available": True,
        "event": _event_name(event),
        "model": model_name,
        "evidence_ready": False,
        "preview_kind": "dataset",
        "window": index,
        "window_count": len(windows),
        "start": begin.strftime("%d %b %Y · %H:%M UTC"),
        "end": (begin + pd.Timedelta(days=1)).strftime("%d %b %Y · %H:%M UTC"),
        "timeline": timeline,
        "counts": {
            "posts": sum(item[0] for item in cum),
            "informative": sum(item[1] for item in cum) if has_any_preds else None,
            "recycled": sum(item[2] for item in cum) if has_any_prov else None,
            "review": sum(item[3] for item in cum) if has_any_preds else None,
        },
        "window_posts": len(frame),
        "feed_count": len(shown),
        "feed": cards,
    }


def _replay_view(event: str, index: int, lens: str, presentation: bool) -> dict:
    source = _aggregates().get(event)
    if _use_preview_timeline(event, source):
        return _preview_replay(event, index, lens, presentation)
    index = min(max(index, 0), len(source.windows) - 1)
    all_windows = _windows(str(source.directory))
    current = all_windows[index]
    counts = current["counts"]
    begin = pd.Timestamp(current["window"]["start"])
    end = pd.Timestamp(current["window"]["end"])
    frame = _tweets(str(source.directory))
    posted = pd.to_datetime(frame["posted_at"], utc=True)
    feed = frame.loc[(posted >= begin) & (posted < end)].sort_values("posted_at", kind="stable")
    if lens == "flagged":
        feed = feed.loc[feed.provenance_status.isin(["recycled", "cross_event_concurrent", "match_undated", "template_match"])]
    elif lens == "severe":
        feed = feed.loc[feed.severity_label == "severe_damage"]
    origins = {str(row["post_id"]): row for row in _replay(event).to_dict("records")}
    cards = []
    for row in feed.head(8).to_dict("records"):
        ids = row.get("sample_ids")
        ids = list(ids) if ids is not None else []
        origin = next((origins.get(str(pid)) for pid in ids if origins.get(str(pid), {}).get("status") == "recycled"), None)
        original_id = str(origin.get("origin_post_id")) if origin else ""
        representative_id = str(row.get("representative_id"))
        representative = _manifest().get(representative_id, {})
        status = (
            _known(row.get("provenance_status"))
            or _known(origins.get(representative_id, {}).get("status"))
            or ("origin unassessed" if _known(representative.get("image_path")) else "no image")
        )
        cards.append(
            {
                "text": display_text(_known(row.get("text_clean")) or "Image-only post"),
                "time": str(row.get("posted_at"))[:16].replace("T", " "),
                "category": _human(row.get("humanitarian_label")),
                "severity": _human(row.get("severity_label")) if _known(row.get("severity_label")) else None,
                "status": status.replace("_", " "),
                "recycled": status == "recycled",
                "image": _thumbnail(representative_id, presentation),
                "origin_image": _thumbnail(original_id, presentation) if origin else None,
                "origin_event": _event_name(origin.get("origin_event")) if origin else None,
                "origin_date": str(origin.get("origin_first_seen"))[:16] if origin else None,
            }
        )
    cumulative = [item["counts"] for item in all_windows[: index + 1]]
    return {
        "available": True,
        "event": _event_name(event),
        "model": source.model_id,
        "evidence_ready": source.evidence_ready,
        "preview_kind": "local_demo" if source.mode == "demo" and "local-generation" in source.directory.parts else None,
        "window": index,
        "window_count": len(all_windows),
        "start": begin.strftime("%d %b %Y · %H:%M UTC"),
        "end": end.strftime("%d %b %Y · %H:%M UTC"),
        "timeline": [
            {
                "date": item["window"]["start"][:10],
                "count": item["counts"]["tweets"],
                "recycled": item["counts"]["excluded_provenance"]["recycled"],
            }
            for item in all_windows
        ],
        "counts": {
            "posts": sum(item["tweets"] for item in cumulative),
            "informative": sum(item["informative"] for item in cumulative),
            "recycled": sum(item["excluded_provenance"]["recycled"] for item in cumulative),
            "review": sum(item["abstained"] for item in cumulative),
        },
        "window_posts": counts["tweets"],
        "feed_count": len(feed),
        "feed": cards,
    }


def _sitrep_view(event: str, index: int, presentation: bool) -> dict:
    source = _sitreps().get(event)
    if source is None:
        preview = _aggregates().get(event)
        lines = []
        if preview:
            chosen = preview.windows[min(max(index, 0), len(preview.windows) - 1)]
            lines = [display_text(line) for line in data.read_json(chosen).get("system_lines", [])]
        return {
            "available": False,
            "system_lines": lines,
            "message": "Verified situation report pending",
            "command": (
                f"python scripts/prepare_local_sitrep.py --event {event} --generate"
                if event in EVENTS
                else "Choose a known event from the event selector."
            ),
        }
    index = min(max(index, 0), len(source.windows) - 1)
    report = data.read_json(source.windows[index])
    citations = {}
    inputs = report.get("input", {})
    sample_ids = inputs.get("sample_ids") or {pid: [sample_id] for pid, sample_id in inputs.get("pids", {}).items()}
    for pid, ids in sample_ids.items():
        row = next((_manifest().get(str(sample_id)) for sample_id in ids if _manifest().get(str(sample_id))), None)
        citations[pid] = {
            "text": display_text(row.get("text")) if row else "Cited post unavailable on this laptop",
            "image": _thumbnail(str(row["sample_id"]), presentation) if row else None,
        }
    sentences = []
    for sentence in report.get("sentences", []):
        sentences.append(
            {
                "id": sentence.get("id"),
                "round": sentence.get("round", 0),
                "text": display_text(sentence.get("text")),
                "accepted": bool(sentence.get("accepted")),
                "citations": sentence.get("citations", []),
                "failed_gates": [
                    {"name": name.replace("_", " "), "detail": display_text(value.get("detail"))}
                    for name, value in sentence.get("gates", {}).items()
                    if not value.get("passed")
                ],
            }
        )
    return {
        "available": True,
        "event": _event_name(event),
        "window": index,
        "window_count": len(source.windows),
        "date": report["window"]["start"][:16].replace("T", " ") + " UTC",
        "system_lines": [display_text(line) for line in report.get("system_lines", [])],
        "sentences": sentences,
        "citations": citations,
        "rates": report.get("verification_rate", {}),
        "models": report.get("models", {}),
        "model_display": (
            (
                "Qwen2.5-7B · Qwen2.5-VL captions · DeBERTa NLI · uncalibrated thresholds"
                if source.provenance.get("captioned")
                else "Qwen2.5-7B · DeBERTa NLI · uncalibrated thresholds"
            )
            if source.provenance and source.provenance.get("threshold_status") == "uncalibrated_default_no_human_review"
            else "Automated LLM and evidence verifier"
        ),
        "verification_note": (
            "Local demo; not LOEO evaluation. Automated checks against cited text; "
            "captions, explanations and human audit pending."
            if source.mode == "demo"
            else "Automated checks against cited posts; human audit pending"
        ),
        "generation_failures": report.get("generation_failures", 0),
        "generation_errors": [display_text(value) for value in report.get("generation_errors", [])],
        "mode": source.mode,
    }


def _review_items() -> tuple[list[dict], str]:
    predictions, source = _predictions()
    items: dict[str, dict] = {}
    if not predictions.empty and "abstain" in predictions:
        for row in predictions.loc[predictions.abstain].to_dict("records"):
            sample_id = str(row["sample_id"])
            items[sample_id] = {
                "id": sample_id,
                "kind": "abstained",
                "reason": _known(row.get("abstain_reason")) or "Low confidence",
            }
    for event in EVENTS:
        replay = _replay(event)
        if replay.empty:
            continue
        for row in replay.loc[replay.status.isin(["match_undated", "cross_event_concurrent"])].to_dict("records"):
            sample_id = str(row["post_id"])
            items.setdefault(
                sample_id, {"id": sample_id, "kind": str(row["status"]), "reason": "Image origin needs human review"}
            )
    return sorted(items.values(), key=lambda item: (item["kind"] != "abstained", item["kind"], item["id"])), source


_LIVE_FLAGGED_ORIGINS = {"recycled", "seen_before", "cross_event_concurrent", "match_undated", "template_match"}


def _decision_path() -> Path:
    return ROOT / "runs" / "review" / "decisions.jsonl"


def _live_queue_path() -> Path:
    return ROOT / "runs" / "review" / "live_queue.jsonl"


def _live_queue_items() -> list[dict]:
    path = _live_queue_path()
    if not path.exists():
        return []
    ordered: list[str] = []
    latest: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
            token = str(entry["token"])
        except (ValueError, KeyError, TypeError):
            continue
        if token not in latest:
            ordered.append(token)
        latest[token] = entry
    return [latest[token] for token in reversed(ordered)]


def _append_live_queue(entry: dict) -> None:
    path = _live_queue_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _clear_live_queue() -> dict:
    _live_queue_path().unlink(missing_ok=True)
    return {"cleared": True, "live_review_pending": 0}


def _live_review_pending_count() -> int:
    return sum(1 for item in _live_queue_items() if not item.get("decision"))


def _decisions() -> dict[str, dict]:
    path = _decision_path()
    if not path.exists():
        return {}
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
            result[str(entry["sample_id"])] = entry
        except (ValueError, KeyError, TypeError):
            continue
    return result


def _token(sample_id: str) -> str:
    return sha256(_KEY + sample_id.encode()).hexdigest()[:24]


def _review_view(lens: str, presentation: bool, source: str = "classifier") -> dict:
    if source == "live":
        items = _live_queue_items()
        pending = [item for item in items if not item.get("decision")]
        reviewed_items = [item for item in items if item.get("decision")]
        approved = [item for item in reviewed_items if item.get("decision") == "confirm"]
        dismissed = [item for item in reviewed_items if item.get("decision") == "dismiss"]
        if lens == "reviewed":
            shown = sorted(reviewed_items, key=lambda x: str(x.get("reviewed_at") or ""), reverse=True)
        elif lens == "approved":
            shown = sorted(approved, key=lambda x: str(x.get("reviewed_at") or ""), reverse=True)
        elif lens == "dismissed":
            shown = sorted(dismissed, key=lambda x: str(x.get("reviewed_at") or ""), reverse=True)
        elif lens == "abstained":
            shown = [item for item in items if item.get("kind") == "abstained"]
        elif lens == "origin":
            shown = [item for item in items if item.get("kind") != "abstained"]
        elif lens == "all":
            shown = items
        else:
            shown = pending
        return {
            "total": len(items),
            "pending": len(pending),
            "reviewed": len(reviewed_items),
            "approved": len(approved),
            "dismissed": len(dismissed),
            "source": "Check a Post (live uploads)",
            "mode": "live",
            "shown": len(shown),
            "items": shown[:24],
            "live_review_pending": len(pending),
        }
    items, archive_source = _review_items()
    decisions = _decisions()
    pending = [item for item in items if item["id"] not in decisions]
    reviewed_items = [item for item in items if item["id"] in decisions]
    approved = [item for item in reviewed_items if decisions[item["id"]].get("decision") == "confirm"]
    dismissed = [item for item in reviewed_items if decisions[item["id"]].get("decision") == "dismiss"]
    if lens == "reviewed":
        shown = reviewed_items
    elif lens == "approved":
        shown = approved
    elif lens == "dismissed":
        shown = dismissed
    elif lens == "abstained":
        shown = [item for item in items if item["kind"] == "abstained"]
    elif lens == "origin":
        shown = [item for item in items if item["kind"] != "abstained"]
    elif lens == "all":
        shown = items
    else:
        shown = pending
    manifest = _manifest()
    if lens in {"reviewed", "approved", "dismissed"}:
        shown = sorted(
            shown,
            key=lambda item: (str(decisions.get(item["id"], {}).get("reviewed_at") or ""), item["id"]),
            reverse=True,
        )
    else:
        shown = sorted(
            shown,
            key=lambda item: (
                item["kind"] != "abstained",
                _known(manifest.get(item["id"], {}).get("text")) is None,
                _known(manifest.get(item["id"], {}).get("event")) is None,
                item["id"],
            ),
        )
    cards = []
    for item in shown[:12]:
        row = manifest.get(item["id"], {})
        decision_entry = decisions.get(item["id"], {})
        cards.append(
            {
                "token": _token(item["id"]),
                "kind": item["kind"].replace("_", " "),
                "reason": display_text(item["reason"]),
                "text": display_text(_known(row.get("text"))) or "Image-only post",
                "event": _event_name(row.get("event")),
                "image": _thumbnail(item["id"], presentation),
                "decision": decision_entry.get("decision"),
                "reviewed_at": decision_entry.get("reviewed_at"),
            }
        )
    return {
        "total": len(items),
        "pending": len(pending),
        "reviewed": len(reviewed_items),
        "approved": len(approved),
        "dismissed": len(dismissed),
        "source": archive_source,
        "mode": "classifier",
        "shown": len(shown),
        "items": cards,
        "live_review_pending": _live_review_pending_count(),
    }


def _save_review(token: str, decision: str) -> dict:
    if decision not in {"confirm", "dismiss"}:
        raise ValueError("Invalid review decision")
    live_item = next((entry for entry in _live_queue_items() if entry.get("token") == token), None)
    if live_item is not None:
        updated = dict(live_item)
        updated["decision"] = decision
        updated["reviewed_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        _append_live_queue(updated)
        return {"saved": True}
    item = next((item for item in _review_items()[0] if _token(item["id"]) == token), None)
    if item is None:
        raise ValueError("Review record unavailable")
    path = _decision_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "sample_id": item["id"],
        "decision": decision,
        "reason": item["reason"],
        "reviewed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"saved": True}


def _results_view(name: str | None, presentation: bool) -> dict:
    reports = data.report_files(ROOT)
    run = data.classifier_run(ROOT)
    local_content = None
    if run is not None and not (run / "evaluation_complete.json").is_file() and (run / "metrics_dev.json").is_file():
        metrics = data.read_json(run / "metrics_dev.json")
        rows = [
            f"| {_human(head)} | {float(metrics[head]) * 100:.2f} |"
            for head in ("informative", "humanitarian", "severity", "disaster_type")
            if isinstance(metrics.get(head), (int, float))
        ]
        if isinstance(metrics.get("selection_score"), (int, float)):
            rows.append(f"| **Mean selection score** | **{float(metrics['selection_score']) * 100:.2f}** |")
        note = (
            "All four main heads are active on this run. Archived reports below use a different protocol."
            if isinstance(metrics.get("disaster_type"), (int, float))
            else "The CIB-free local model has no disaster-type head. Archived reports below use a different protocol."
        )
        sections = [
            "# Current local classifier — development scores",
            "",
            f"Run: `{run.name}`",
            "",
            "Development results used for checkpoint selection; these are not official test scores.",
            note,
            "",
            "## Checkpoint selection (dev macro-F1)",
            "",
            "| Head | Macro-F1 (%) |",
            "|---|---:|",
            *rows,
        ]
        if (run / "training_summary.json").is_file():
            summary = data.read_json(run / "training_summary.json")
            wall_min = float(summary.get("wall_seconds_this_session", 0)) / 60.0
            peak_gib = float(summary.get("peak_cuda_bytes", 0)) / (1024**3)
            sections.extend(
                [
                    "",
                    "## Training summary",
                    "",
                    f"- **Model:** `{summary.get('model_id', run.name)}` · "
                    f"**Device:** `{summary.get('device', 'unknown')}` (`{summary.get('precision', 'fp32')}`)",
                    f"- **Epochs:** {summary.get('epochs_completed', '—')} completed, "
                    f"**best epoch {summary.get('best_epoch', '—')}** "
                    f"(early stopped: `{summary.get('early_stopped', False)}`)",
                    f"- **Batch size:** {summary.get('effective_batch_size', '—')} · "
                    f"**Wall time:** {wall_min:.1f} min · **Peak GPU memory:** {peak_gib:.2f} GiB",
                ]
            )
        if (run / "train_log.jsonl").is_file():
            log_lines = (run / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
            log_rows = [json.loads(line) for line in log_lines if line.strip()]
            if log_rows:
                epoch_lines = []
                for entry in log_rows:
                    dev = entry.get("dev", {})
                    vals = [
                        f"{float(dev[h]) * 100:.2f}" if isinstance(dev.get(h), (int, float)) else "—"
                        for h in ("informative", "humanitarian", "severity", "disaster_type", "selection_score")
                    ]
                    epoch_lines.append(f"| {entry.get('epoch', '—')} | " + " | ".join(vals) + " |")
                sections.extend(
                    [
                        "",
                        "## Epoch progression (dev macro-F1 %)",
                        "",
                        "| Epoch | Informative | Humanitarian | Severity | Disaster type | Selection |",
                        "|---:|---:|---:|---:|---:|---:|",
                        *epoch_lines,
                    ]
                )
        if (run / "calibration_metrics.json").is_file():
            cal = data.read_json(run / "calibration_metrics.json")
            cal_lines = []
            for head in ("informative", "humanitarian", "severity", "disaster_type"):
                entry = cal.get(head)
                if not isinstance(entry, dict) or not entry.get("after"):
                    continue
                fit, before, after = entry.get("fit", {}), entry.get("before", {}), entry.get("after", {})
                cal_lines.append(
                    f"| {_human(head)} | {fit.get('labelled_rows', '—'):,} | {float(fit.get('temperature', 1.0)):.3f} "
                    f"| {float(before.get('ece', 0.0)):.3f} | {float(after.get('ece', 0.0)):.3f} "
                    f"| {float(after.get('brier', 0.0)):.3f} "
                    f"| {float(before.get('nll', 0.0)):.3f} | {float(after.get('nll', 0.0)):.3f} |"
                )
            if cal_lines:
                sections.extend(
                    [
                        "",
                        "## Dev calibration (temperature scaling)",
                        "",
                        "| Head | Rows | Temp (T) | ECE before | ECE after | Brier | NLL before | NLL after |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|",
                        *cal_lines,
                    ]
                )
        if (run / "thresholds.json").is_file():
            th = data.read_json(run / "thresholds.json")
            if isinstance(th.get("coverage"), (int, float)):
                sections.extend(
                    [
                        "",
                        "## Abstention and review thresholds (dev)",
                        "",
                        f"- **Thresholds:** `tau_inf = {th.get('tau_inf')}`, `tau_hum = {th.get('tau_hum')}`",
                        f"- **Retained coverage:** **{float(th['coverage']) * 100:.2f}%** · "
                        f"**Selective humanitarian macro-F1:** **{float(th.get('macro_f1', 0.0)) * 100:.2f}%**",
                    ]
                )
        local_content = "\n".join(sections)
    local_selected = local_content is not None and (not name or name == "local_classifier_dev")
    preferred = ("classifier_three_seed", "comparison_seed0_trained", "classifier")
    default = next((path for stem in preferred for path in reports if path.stem == stem), reports[0] if reports else None)
    selected = next((path for path in reports if path.stem == name), default)
    figure_names = {
        "classifier_three_seed": (
            ("classifier_seed2_reliability.png", "SEED 2 / OFFICIAL TEST CALIBRATION"),
            ("classifier_seed2_risk_coverage.png", "SEED 2 / REVIEW RISK AND COVERAGE"),
        ),
        "classifier_seed2": (
            ("classifier_seed2_reliability.png", "OFFICIAL TEST CALIBRATION"),
            ("classifier_seed2_risk_coverage.png", "REVIEW RISK AND COVERAGE"),
        ),
        "classifier_seed1": (
            ("classifier_seed1_reliability.png", "OFFICIAL TEST CALIBRATION"),
            ("classifier_seed1_risk_coverage.png", "REVIEW RISK AND COVERAGE"),
        ),
        "classifier": (
            ("classifier_seed0_reliability.png", "OFFICIAL TEST CALIBRATION"),
            ("classifier_seed0_risk_coverage.png", "REVIEW RISK AND COVERAGE"),
        ),
        "faithfulness_dev": (("faithfulness_curves_dev.png", "DEVELOPMENT CHECK / FAITHFULNESS"),),
    }
    figures = []
    for filename, label in figure_names.get(selected.stem if selected and not local_selected else "", ()):
        path = ROOT / "reports" / "figures" / filename
        if path.is_file():
            thumbnail = load_thumbnail(path, presentation=presentation, max_side=1600)
            figures.append({"label": label, "src": _image_url(thumbnail, max_side=1600), "alt": path.stem.replace("_", " ")})

    def kind(path: Path) -> str:
        if "dev" in path.stem:
            return "DEVELOPMENT CHECK"
        if "demo" in path.stem:
            return "DEMO RESULT"
        if "baseline" in path.stem:
            return "BASELINE RESULT"
        return "REPORTED RESULT"

    return {
        "reports": (
            [{"id": "local_classifier_dev", "title": "Current Local Classifier", "kind": "DEVELOPMENT CHECK"}]
            if local_content is not None
            else []
        )
        + [{"id": path.stem, "title": path.stem.replace("_", " ").title(), "kind": kind(path)} for path in reports],
        "selected": "local_classifier_dev" if local_selected else selected.stem if selected else None,
        "content": local_content
        if local_selected
        else "\n".join(display_text(line) for line in selected.read_text(encoding="utf-8").splitlines())
        if selected
        else "",
        "figures": figures,
    }


def _model():
    from maledis.models.predict import Predictor

    run = data.classifier_run(ROOT)
    if run is None:
        raise ValueError("Classifier checkpoint missing")
    device = os.environ.get("MALEDIS_DEVICE", "auto")
    predictor = Predictor.from_run(run, device=device)
    predictor.dashboard_calibrated = all((run / name).is_file() for name in ("temperatures.json", "thresholds.json"))
    return predictor


_predictor = lru_cache(maxsize=1)(_model)


def _parse_post_time(raw: str | None) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        parsed = None
        for fmt in (
            "%d/%m/%Y %H:%M",
            "%d/%m/%Y, %H:%M",
            "%d-%m-%Y %H:%M",
            "%d/%m/%Y %I:%M %p",
            "%d/%m/%Y",
            "%d-%m-%Y",
        ):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            raise ValueError("Invalid post date/time format") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _classify(payload: dict) -> dict:
    from maledis.app.live import classify

    text = str(payload.get("text") or "")[:5000]
    encoded = payload.get("image")
    presentation = payload.get("presentation", True) is not False
    image = None
    if encoded:
        content = base64.b64decode(str(encoded), validate=True)
        image = decode_upload(content, filename=str(payload.get("filename") or "upload.jpg"))
    with _INFERENCE_LOCK:
        predictor = _predictor()
        result = classify(predictor, text, image)
        origin = None
        if image is not None:
            try:
                from maledis.provenance.index import ClipGraphicScorer, ProvenanceIndex

                index = _index(ClipGraphicScorer, ProvenanceIndex)
                index.live_featurizer = predictor._live_clip
                event = payload.get("event") if payload.get("event") in EVENTS else None
                time = _parse_post_time(payload.get("time"))
                checked = index.check(image=image, event=event if time else None, time=time)
                origin = {
                    "status": checked.status.value,
                    "event": _event_name(checked.origin_event) if checked.origin_event else None,
                    "date": checked.origin_first_seen.strftime("%d %b %Y · %H:%M UTC") if checked.origin_first_seen else None,
                    "similarity": checked.similarity,
                    "image": _thumbnail(checked.origin_post_id, presentation) if checked.origin_post_id else None,
                }
            except Exception:
                origin = {"status": "unavailable", "event": None, "date": None, "similarity": None, "image": None}
        token = secrets.token_urlsafe(20)
        _LIVE[token] = result
        _LIVE_ORDER.append(token)
        while len(_LIVE_ORDER) > 8:
            _LIVE.pop(_LIVE_ORDER.pop(0), None)
    prediction = result.prediction
    heads = []
    for key, name in [
        ("informative", "Informative"),
        ("humanitarian", "Humanitarian signal"),
        ("severity", "Damage severity"),
        ("disaster_type", "Disaster type"),
    ]:
        output = getattr(prediction, key)
        heads.append(
            {
                "key": key,
                "name": name,
                "label": _human(output.label) if output.label else None,
                "status": output.status,
                "probability": output.probs.get(output.label) if output.label else None,
            }
        )
    abstained = bool(prediction.abstain)
    origin_status = (origin or {}).get("status")
    origin_flagged = origin_status in _LIVE_FLAGGED_ORIGINS
    queued_for_review = abstained or origin_flagged
    if queued_for_review:
        if abstained and origin_flagged:
            kind = "abstained"
            reason = f"{prediction.abstain_reason or 'Low confidence'} · Photo origin: {origin_status.replace('_', ' ')}"
        elif abstained:
            kind = "abstained"
            reason = prediction.abstain_reason or "Low confidence"
        else:
            kind = str(origin_status)
            suffix = f" ({origin['event']})" if origin and origin.get("event") else ""
            reason = f"Photo origin flagged: {origin_status.replace('_', ' ')}{suffix}"
        event_label = _event_name(payload.get("event")) if payload.get("event") in EVENTS else "Live upload"
        _append_live_queue(
            {
                "token": f"live_{secrets.token_hex(12)}",
                "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "kind": kind,
                "reason": display_text(reason),
                "text": result.text_clean or "Image-only post",
                "event": event_label,
                "image": _image_url(presentation_image(image, presentation=True, max_side=240)) if image else None,
                "decision": None,
            }
        )
    return {
        "token": token,
        "text": result.text_clean,
        "image": _image_url(presentation_image(image, presentation=presentation, max_side=640)) if image else None,
        "heads": heads,
        "abstain": prediction.abstain,
        "abstain_reason": prediction.abstain_reason,
        "modality": prediction.modality_weights,
        "model": prediction.model_id,
        "device": str(getattr(predictor, "device", "cpu")),
        "calibrated": getattr(predictor, "dashboard_calibrated", False),
        "origin": origin,
        "non_english": non_english_warning(text),
        "queued_for_review": queued_for_review,
        "live_review_pending": _live_review_pending_count(),
    }


@lru_cache(maxsize=1)
def _index(graphic_scorer, provenance_index):
    return provenance_index.load(
        index_path=ROOT / "data" / "processed" / "provenance" / "index.parquet",
        feature_dir=ROOT / "data" / "processed" / "features",
        manifest_path=ROOT / "data" / "processed" / "manifest.parquet",
        graphic_scorer=graphic_scorer(device="cpu"),
    )


def _explain(payload: dict) -> dict:
    from maledis.app.live import explain, overlay

    result = _LIVE.get(str(payload.get("token")))
    head = str(payload.get("head"))
    presentation = payload.get("presentation", True) is not False
    if result is None or head not in {"informative", "humanitarian", "severity", "disaster_type"}:
        raise ValueError("Explanation input expired or invalid")
    with _INFERENCE_LOCK:
        words, image = explain(_predictor(), result, head)
    return {
        "words": [{"text": display_text(word), "score": score} for word, score in words.words] if words else [],
        "steps": words.steps if words else None,
        "heatmap": _image_url(overlay(result.image, image.heatmap, presentation=presentation), max_side=800)
        if image and result.image
        else None,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def _send(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self' data:; img-src 'self' data:; "
            "style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        try:
            if url.path in {"/", "/app.css", "/app.js", "/favicon.svg"}:
                filename = {"/": "index.html", "/app.css": "app.css", "/app.js": "app.js", "/favicon.svg": "favicon.svg"}[
                    url.path
                ]
                content_type = {
                    "index.html": "text/html",
                    "app.css": "text/css",
                    "app.js": "text/javascript",
                    "favicon.svg": "image/svg+xml",
                }[filename]
                self._send((WEB / filename).read_bytes(), content_type + "; charset=utf-8")
            elif url.path == "/health":
                self._json({"status": "ok"})
            elif url.path == "/api/bootstrap":
                self._json(_summary())
            elif url.path == "/api/featured-case":
                self._json(_featured_case())
            elif url.path == "/api/replay":
                self._json(
                    _replay_view(
                        query.get("event", "hurricane_maria"),
                        int(query.get("window", "0")),
                        query.get("lens", "all"),
                        query.get("presentation", "true") != "false",
                    )
                )
            elif url.path == "/api/sitrep":
                self._json(
                    _sitrep_view(
                        query.get("event", "hurricane_maria"),
                        int(query.get("window", "0")),
                        query.get("presentation", "true") != "false",
                    )
                )
            elif url.path == "/api/review":
                self._json(
                    _review_view(
                        query.get("lens", "pending"),
                        query.get("presentation", "true") != "false",
                        query.get("source", "classifier"),
                    )
                )
            elif url.path == "/api/results":
                self._json(_results_view(query.get("report"), query.get("presentation", "true") != "false"))
            else:
                self._json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            self._json({"error": display_text(exc)}, HTTPStatus.BAD_REQUEST)

    def do_POST(self) -> None:
        if self.headers.get("X-Maledis-Client") != "fieldroom":
            self._json({"error": "Request rejected"}, HTTPStatus.FORBIDDEN)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length < 1 or length > 16 * 1024 * 1024:
            self._json({"error": "Request exceeds the 10 MB upload limit"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        try:
            payload = json.loads(self.rfile.read(length))
            if self.path == "/api/classify":
                answer = _classify(payload)
            elif self.path == "/api/featured-analysis":
                answer = _featured_analysis(payload.get("presentation", True) is not False)
            elif self.path == "/api/explain":
                answer = _explain(payload)
            elif self.path == "/api/review":
                answer = _save_review(str(payload.get("token")), str(payload.get("decision")))
            elif self.path == "/api/review/clear":
                answer = _clear_live_queue()
            else:
                self._json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            self._json(answer)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self._json({"error": display_text(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception:
            self._json(
                {"error": "The local model could not complete this request. Check the checkpoint and encoder cache."},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )


def main(port: int = 8501) -> None:
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"MALEDIS fieldroom: http://127.0.0.1:{port}", flush=True)
        with suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__ == "__main__":
    main()
