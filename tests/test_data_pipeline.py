from __future__ import annotations

import pandas as pd
import pytest

from scripts import data_pipeline
from scripts.data_pipeline import (
    TEST_SIZE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
    clean_text,
    create_balanced_subset,
    load_imdb_reviews,
    split_dataset,
    validate_dataset,
)
from scripts.train import prepare_tokenizer


def make_balanced_reviews(
    examples_per_class: int = 20,
    source: str = "review",
) -> pd.DataFrame:
    """Create unique synthetic reviews without using TensorFlow Datasets."""
    negative = [
        {"text": f"{source} negative review number {index}", "label": 0}
        for index in range(examples_per_class)
    ]
    positive = [
        {"text": f"{source} positive review number {index}", "label": 1}
        for index in range(examples_per_class)
    ]
    return pd.DataFrame(negative + positive)


def test_invalid_labels_are_rejected() -> None:
    data = pd.DataFrame({"text": ["valid", "invalid"], "label": [0, 2]})

    with pytest.raises(ValueError, match="Labels must be 0 or 1"):
        validate_dataset(data)


def test_missing_values_are_rejected() -> None:
    data = pd.DataFrame({"text": ["valid", None], "label": [0, 1]})

    with pytest.raises(ValueError, match="missing text or labels"):
        validate_dataset(data)


def test_empty_cleaned_text_is_rejected() -> None:
    data = pd.DataFrame({"text": ["valid", "!!!"], "label": [0, 1]})

    with pytest.raises(ValueError, match="empty after cleaning"):
        validate_dataset(data)


def test_same_label_duplicates_are_deduplicated_deterministically() -> None:
    data = pd.DataFrame(
        {
            "text": ["Same review!", "same review", "another review"],
            "label": [1, 1, 0],
        },
        index=[10, 11, 12],
    )

    first = validate_dataset(data)
    second = validate_dataset(data)

    pd.testing.assert_frame_equal(first, second)
    assert first.index.tolist() == [10, 12]
    assert first["text"].tolist() == ["same review", "another review"]


def test_conflicting_labels_are_rejected() -> None:
    data = pd.DataFrame({"text": ["Same review", "same review!"], "label": [0, 1]})

    with pytest.raises(ValueError, match="conflicting labels"):
        validate_dataset(data)


def test_balanced_subset_has_equal_class_counts() -> None:
    data = make_balanced_reviews(12)
    subset = create_balanced_subset(data, subset_size=16)
    repeated_subset = create_balanced_subset(data, subset_size=16)

    pd.testing.assert_frame_equal(subset, repeated_subset)
    assert subset["label"].value_counts().to_dict() == {0: 8, 1: 8}


def test_official_splits_are_loaded_separately_without_downloading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = {
        "train": [(b"official train negative", 0), (b"official train positive", 1)],
        "test": [(b"official test negative", 0), (b"official test positive", 1)],
    }
    load_calls: list[tuple[str, dict[str, object]]] = []

    def fake_load(
        name: str,
        **kwargs: object,
    ) -> list[tuple[bytes, int]]:
        split = str(kwargs["split"])
        load_calls.append((name, kwargs))
        return sources[split]

    monkeypatch.setattr(data_pipeline.tfds, "load", fake_load)
    monkeypatch.setattr(data_pipeline.tfds, "as_numpy", lambda dataset: dataset)

    official_train, official_test = load_imdb_reviews()

    assert [call[1]["split"] for call in load_calls] == ["train", "test"]
    assert all(call[0] == "imdb_reviews" for call in load_calls)
    assert all(call[1]["as_supervised"] is True for call in load_calls)
    assert all(call[1]["shuffle_files"] is False for call in load_calls)
    assert official_train["text"].tolist() == [
        "official train negative",
        "official train positive",
    ]
    assert official_test["text"].tolist() == [
        "official test negative",
        "official test positive",
    ]


def test_splits_preserve_sources_are_balanced_and_deterministic() -> None:
    official_train = pd.concat(
        [
            make_balanced_reviews(8, source="official_train"),
            pd.DataFrame(
                {
                    "text": ["Shared negative review", "Shared positive review"],
                    "label": [0, 1],
                }
            ),
        ],
        ignore_index=True,
    )
    official_test = pd.concat(
        [
            make_balanced_reviews(3, source="official_test"),
            pd.DataFrame(
                {
                    "text": [
                        "SHARED <b>negative</b> review!",
                        "shared positive review",
                    ],
                    "label": [0, 1],
                }
            ),
        ],
        ignore_index=True,
    )

    first = split_dataset(
        official_train,
        official_test,
        train_size=8,
        validation_size=4,
        test_size=8,
    )
    second = split_dataset(
        official_train,
        official_test,
        train_size=8,
        validation_size=4,
        test_size=8,
    )

    for first_split, second_split, expected_size in zip(
        first,
        second,
        (8, 4, 8),
        strict=True,
    ):
        pd.testing.assert_frame_equal(first_split, second_split)
        assert len(first_split) == expected_size
        assert first_split["label"].value_counts().to_dict() == {
            0: expected_size // 2,
            1: expected_size // 2,
        }

    train, validation, test = first
    split_texts = [set(split["text"]) for split in (train, validation, test)]
    assert split_texts[0].isdisjoint(split_texts[1])
    assert split_texts[0].isdisjoint(split_texts[2])
    assert split_texts[1].isdisjoint(split_texts[2])
    assert all(not split["text"].duplicated().any() for split in first)
    assert {"shared negative review", "shared positive review"} <= split_texts[2]
    assert "shared negative review" not in split_texts[0] | split_texts[1]
    assert "shared positive review" not in split_texts[0] | split_texts[1]
    assert (TRAIN_SIZE, VALIDATION_SIZE, TEST_SIZE) == (7_000, 1_500, 1_500)


def test_clean_text_removes_html_without_merging_numeric_tokens() -> None:
    text = "<br /> Rating: 8/10. I wasn't impressed."

    assert clean_text(text) == "rating 8 10 i wasnt impressed"
    assert clean_text("<p>Hello</p><div>world</div>") == "hello world"


def test_tokenizer_is_fitted_only_on_training_text() -> None:
    training_text = pd.Series(["trainingword useful", "trainingword reliable"])
    tokenizer = prepare_tokenizer(training_text)

    assert "trainingword" in tokenizer.word_index
    assert "validationword" not in tokenizer.word_index
    assert "testword" not in tokenizer.word_index
