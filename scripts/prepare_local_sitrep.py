"""Prepare one real, explicitly non-evaluation sitrep window for the local website.

Run with the project environment. No training, test scoring, labels inferred from
events, synthetic predictions or fake verifier results are involved.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from dataclasses import asdict
from hashlib import sha256

import pandas as pd

from maledis import atomic, paths
from maledis.aggregate.workflow import AggregateConfig, run_aggregation
from maledis.app.data import classifier_run
from maledis.data.events import EVENTS
from maledis.explain.packets import validate_packet
from maledis.generate.verify import DebertaNLI
from maledis.generate.workflow import GenerateConfig, run_sitreps
from maledis.models.predict import Predictor
from maledis.provenance.index import ProvenanceIndex, build_index
from maledis.text import clean_for_display

log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", choices=tuple(EVENTS), default="hurricane_maria")
    parser.add_argument("--day", help="UTC date; defaults to the first collected day")
    parser.add_argument("--generate", action="store_true", help="also call local Ollama and the real NLI verifier")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run = classifier_run()
    if run is None:
        raise FileNotFoundError("Train or restore a classifier checkpoint first")
    manifest = pd.read_parquet(paths.PROCESSED / "manifest.parquet")
    rows = manifest.loc[(manifest.dataset == "crisismmd") & (manifest.event == args.event)].copy()
    day = pd.Timestamp(args.day, tz="UTC") if args.day else rows.posted_at.min().floor("D")
    rows = rows.loc[(rows.posted_at >= day) & (rows.posted_at < day + pd.Timedelta(days=1))]
    if rows.empty:
        raise ValueError("No collected posts in this UTC day")
    root = paths.REPO / "runs/local-generation" / run.name / args.event / day.strftime("%Y%m%d")
    root.mkdir(parents=True, exist_ok=True)
    source_hashes = {}
    for name in ("checkpoint.pt", "config.yaml", "label_maps.json", "temperatures.json", "thresholds.json"):
        path = run / name
        if path.is_file():
            with path.open("rb") as stream:
                digest = sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                source_hashes[name] = digest.hexdigest()
    request_path = root / "classifier_inputs.json"
    if request_path.exists() and json.loads(request_path.read_text(encoding="utf-8")) != source_hashes:
        raise FileExistsError("Classifier inputs changed; preserve this demo and use a new run/date")
    atomic.text(request_path, json.dumps(source_hashes, indent=2) + "\n")
    scope = root / "manifest.parquet"
    atomic.parquet(scope, rows)
    prediction_path = root / "predictions.parquet"
    if not prediction_path.exists():
        log.info("Predicting %d samples with %s on CPU", len(rows), run.name)
        predictor = Predictor.from_run(run, device="cpu")
        atomic.parquet(prediction_path, predictor.predict_rows(rows, batch_size=4))
        del predictor
        gc.collect()
    predictions = pd.read_parquet(prediction_path)
    model_id = str(predictions.model_id.iloc[0])
    index_path = paths.PROCESSED / "provenance/index.parquet"
    if not index_path.exists():
        build_index(manifest)
    provenance_path = root / "provenance" / f"replay_{args.event}.parquet"
    if not provenance_path.exists():
        index = ProvenanceIndex.load()
        records = []
        for row in rows.itertuples():
            result = index.check(str(row.sample_id))
            records.append({**asdict(result), "status": result.status.value, "event": args.event, "posted_at": row.posted_at})
        atomic.parquet(provenance_path, pd.DataFrame(records))
        del index
        gc.collect()
    provenance = pd.read_parquet(provenance_path).set_index("post_id")
    packet_path = root / "packets.jsonl"
    predicted = predictions.set_index("sample_id")
    packets = []
    for row in rows.itertuples():
        pred = predicted.loc[row.sample_id]
        origin = provenance.loc[row.sample_id]
        packet = {
            "schema_version": "1.0",
            "post_id": row.sample_id,
            "model_id": model_id,
            "event": args.event,
            "posted_at": row.posted_at.isoformat(),
            "has_text": bool(pred.has_text),
            "has_image": bool(pred.has_image),
            "predictions": {},
            "evidence": [],
            "image_caption": None,
            "provenance": {"status": origin.status},
            "modality_weights": {"text": float(pred.alpha_text), "image": float(pred.alpha_image)},
            "abstain": bool(pred.abstain),
            "abstain_reason": None if pd.isna(pred.abstain_reason) else pred.abstain_reason,
        }
        text = clean_for_display(row.text) if isinstance(row.text, str) else None
        if text is not None:
            packet["text_clean"] = text
        for head in ("informative", "humanitarian", "severity", "disaster_type"):
            label = pred[f"{head}_label"]
            label = None if pd.isna(label) else str(label)
            packet["predictions"][head] = {
                "label": label,
                "p": None if label is None else round(float(pred[f"p_{head}__{label}"]), 2),
                "status": pred.get(f"{head}_status", "predicted"),
            }
        validate_packet(packet)
        packets.append(packet)
    atomic.text(packet_path, "".join(json.dumps(packet, allow_nan=False) + "\n" for packet in packets))
    # This local demo has no audited explanations or generated image captions.
    # It is isolated from the formal LOEO evaluation and uses real model outputs.
    aggregate_root = root / "aggregate"
    complete = run_aggregation(
        AggregateConfig(
            model_id=model_id,
            event=args.event,
            mode="demo",
            classifier_run=str(run),
            predictions=str(prediction_path),
            manifest=str(scope),
            provenance_dir=str(provenance_path.parent),
            packets=str(packet_path),
            output_root=str(aggregate_root),
            report_dir=str(root / "reports"),
        )
    )
    if args.generate:
        generated = run_sitreps(
            GenerateConfig(
                aggregate_dir=str(complete.parent),
                packets=str(packet_path),
                mode="demo",
                output_root=str(paths.REPO / "runs/sitreps"),
                report_path=str(root / "generation_summary.md"),
            ),
            scorer=DebertaNLI(device="cpu"),
        )
        atomic.text(
            generated.parent / "model_provenance.json",
            json.dumps(
                {
                    "threshold_status": "uncalibrated_default_no_human_review",
                    "captioned": False,
                    "scope": "local single-window demo; not LOEO evaluation",
                    "explanations": "not generated",
                },
                indent=2,
            )
            + "\n",
        )
        log.info("Sitrep ready: %s", generated)
    log.info("Aggregate ready: %s", complete)


if __name__ == "__main__":
    main()
