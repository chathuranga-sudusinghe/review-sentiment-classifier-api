from __future__ import annotations

import random
import re

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_datasets as tfds

SEED = 42
DEFAULT_SUBSET_SIZE = 10_000
TRAIN_SIZE = 7_000
VALIDATION_SIZE = 1_500
TEST_SIZE = 1_500


def set_global_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and TensorFlow for reproducible execution."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def clean_text(text: str) -> str:
    """Apply lowercase, HTML removal, and token-preserving punctuation cleanup."""
    cleaned = re.sub(r"<[^>]*>", " ", str(text))
    cleaned = cleaned.lower()
    cleaned = re.sub(r"['’]", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _dataset_to_frame(dataset: tf.data.Dataset) -> pd.DataFrame:
    """Convert one TFDS source split into text/label columns."""
    records: list[dict[str, object]] = []
    for text, label in tfds.as_numpy(dataset):
        decoded_text = text.decode("utf-8") if isinstance(text, bytes) else str(text)
        records.append({"text": decoded_text, "label": int(label)})

    return pd.DataFrame.from_records(records, columns=["text", "label"])


def load_imdb_reviews() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the official TFDS IMDb train and test sources separately."""
    load_options = {"as_supervised": True, "shuffle_files": False}
    official_train = tfds.load("imdb_reviews", split="train", **load_options)
    official_test = tfds.load("imdb_reviews", split="test", **load_options)
    return _dataset_to_frame(official_train), _dataset_to_frame(official_test)


def validate_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Validate review data and return a cleaned text/label copy."""
    required_columns = {"text", "label"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    validated = data.loc[:, ["text", "label"]].copy()
    if validated[["text", "label"]].isna().any().any():
        raise ValueError("Dataset contains missing text or labels.")

    invalid_labels = set(validated["label"].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"Labels must be 0 or 1; found: {sorted(invalid_labels)}")

    validated["label"] = validated["label"].astype(int)
    validated["text"] = validated["text"].map(clean_text)
    if validated["text"].eq("").any():
        raise ValueError("Dataset contains text that is empty after cleaning.")

    conflicting = validated.groupby("text")["label"].nunique()
    if conflicting.gt(1).any():
        raise ValueError("Dataset contains identical reviews with conflicting labels.")

    return validated.drop_duplicates(subset="text", keep="first")


def create_balanced_subset(
    data: pd.DataFrame,
    subset_size: int = DEFAULT_SUBSET_SIZE,
    seed: int = SEED,
) -> pd.DataFrame:
    """Select equal positive and negative examples reproducibly."""
    if subset_size <= 0 or subset_size % 2:
        raise ValueError("subset_size must be a positive even number.")

    validated = validate_dataset(data)
    examples_per_class = subset_size // 2
    class_counts = validated["label"].value_counts()
    if any(class_counts.get(label, 0) < examples_per_class for label in (0, 1)):
        raise ValueError("Dataset does not contain enough examples for each class.")

    subset = pd.concat(
        [
            validated.loc[validated["label"] == label].sample(
                n=examples_per_class,
                random_state=seed,
            )
            for label in (0, 1)
        ]
    )
    return subset.sample(frac=1, random_state=seed)


def split_dataset(
    official_train: pd.DataFrame,
    official_test: pd.DataFrame,
    train_size: int = TRAIN_SIZE,
    validation_size: int = VALIDATION_SIZE,
    test_size: int = TEST_SIZE,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build balanced splits while preserving the official test boundary."""
    if any(size <= 0 or size % 2 for size in (train_size, validation_size, test_size)):
        raise ValueError("Split sizes must be positive even numbers.")

    train_source = validate_dataset(official_train)
    test_source = validate_dataset(official_test)
    overlapping_texts = set(train_source["text"]) & set(test_source["text"])
    train_source = train_source.loc[
        ~train_source["text"].isin(overlapping_texts)
    ].copy()
    train_validation_pool = create_balanced_subset(
        train_source,
        subset_size=train_size + validation_size,
        seed=seed,
    )

    train_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    for label in (0, 1):
        class_rows = train_validation_pool.loc[
            train_validation_pool["label"] == label
        ].sample(frac=1, random_state=seed)
        train_class_size = train_size // 2
        train_parts.append(class_rows.iloc[:train_class_size])
        validation_parts.append(
            class_rows.iloc[train_class_size : train_class_size + validation_size // 2]
        )

    train = pd.concat(train_parts).sample(frac=1, random_state=seed)
    validation = pd.concat(validation_parts).sample(frac=1, random_state=seed)
    test = create_balanced_subset(test_source, subset_size=test_size, seed=seed)

    split_texts = [set(split["text"]) for split in (train, validation, test)]
    if (
        split_texts[0] & split_texts[1]
        or split_texts[0] & split_texts[2]
        or split_texts[1] & split_texts[2]
    ):
        raise RuntimeError("Dataset splits overlap by cleaned text.")

    if any(split["text"].duplicated().any() for split in (train, validation, test)):
        raise RuntimeError("Dataset split contains duplicate reviews.")

    return train.copy(), validation.copy(), test.copy()


def load_imdb_splits(
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load IMDb and return source-preserving train/validation/test splits."""
    set_global_seed(seed)
    official_train, official_test = load_imdb_reviews()
    return split_dataset(official_train, official_test, seed=seed)
