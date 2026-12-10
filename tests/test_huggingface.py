import pandas as pd
import pytest

from maledis.data import crisismmd, humaid

_TWEET = "905960092822003712"
_IMAGE = f"{_TWEET}_0"
_METADATA = {
    "event_name": "hurricane_harvey",
    "tweet_id": _TWEET,
    "image_id": _IMAGE,
    "tweet_text": "Flooding near Houston",
    "image_path": f"data_image/hurricane_harvey/8_9_2017/{_IMAGE}.jpg",
}


def test_huggingface_crisismmd_exports_build_manifest(monkeypatch, tmp_path):
    monkeypatch.setattr(crisismmd.paths, "RAW", tmp_path)
    monkeypatch.setattr(crisismmd.paths, "CRISISMMD_SPLITS_ALL", tmp_path / "splits_all")
    monkeypatch.setattr(crisismmd.paths, "CRISISMMD_SPLITS_AGREED", tmp_path / "splits_agreed")
    root = tmp_path / "huggingface" / "crisismmd"
    root.mkdir(parents=True)
    values = {
        "informative": "informative",
        "humanitarian": "vehicle_damage",
        "damage": "little_or_no_damage",
    }
    for task, label in values.items():
        for split in crisismmd.SPLITS:
            row = {**_METADATA, "label": label}
            frame = pd.DataFrame([row] if split == "train" else [], columns=[*_METADATA, "label"])
            frame.to_parquet(root / f"{task}_{split}.parquet")

    manifest = crisismmd.build_manifest().set_index("image_id")

    assert manifest.loc[_IMAGE, "y_informative"] == "informative"
    assert manifest.loc[_IMAGE, "y_humanitarian"] == "infrastructure_and_utility_damage"
    assert manifest.loc[_IMAGE, "y_severity"] == "little_or_no_damage"
    assert manifest.loc[_IMAGE, "split_informative"] == "train"
    assert manifest.loc[_IMAGE, "label_source"] == "huggingface_task_export"
    assert pd.isna(manifest.loc[_IMAGE, "humanitarian_text"])
    assert crisismmd.check_consistency(manifest)["huggingface_export"] == 1


def test_huggingface_humaid_set1_files_are_selected(monkeypatch, tmp_path):
    monkeypatch.setattr(humaid.paths, "HUMAID_ROOT", tmp_path)
    root = tmp_path / "events_hf"
    for index, event in enumerate(sorted(humaid.HF_SET1_EVENTS)):
        event_dir = root / event
        event_dir.mkdir(parents=True)
        for split in ("train", "dev", "test"):
            pd.DataFrame(
                [
                    {
                        "tweet_id": str(index),
                        "tweet_text": 'A "verified"\tevent report',
                        "class_label": "other_relevant_information",
                    }
                ]
            ).to_csv(event_dir / f"{event}_{split}.tsv", sep="\t", index=False)

    tweets = humaid.read_tweets(tmp_path)

    assert len(tweets) == len(humaid.HF_SET1_EVENTS) * 3
    assert set(tweets.event) == humaid.HF_SET1_EVENTS
    assert humaid.event_directory(tmp_path) == root
    assert tweets.tweet_text.eq('A "verified"\tevent report').all()


def test_partial_huggingface_humaid_export_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setattr(humaid.paths, "HUMAID_ROOT", tmp_path)
    event_dir = tmp_path / "events_hf" / next(iter(humaid.HF_SET1_EVENTS))
    event_dir.mkdir(parents=True)
    (event_dir / "event_train.tsv").write_text("tweet_id\ttweet_text\tclass_label\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="incomplete Hugging Face HumAID export"):
        humaid.read_tweets(tmp_path)
