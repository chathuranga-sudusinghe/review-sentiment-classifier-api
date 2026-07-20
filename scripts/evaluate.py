from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from scripts.data_pipeline import SEED, load_imdb_splits, set_global_seed
from scripts.train import (
    BATCH_SIZE,
    EMBEDDING_DIM,
    EPOCHS,
    MAX_LEN,
    VOCAB_SIZE,
    build_model,
    encode_texts,
    prepare_tokenizer,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
CANDIDATES_DIR = EVALUATION_DIR / "candidates"
BASELINE_MAX_FEATURES = 5_000
LABEL_NAMES = {0: "negative", 1: "positive"}


def fit_baseline(
    training_text: pd.Series,
    training_labels: pd.Series,
    vectorizer: TfidfVectorizer | None = None,
    classifier: LogisticRegression | None = None,
) -> tuple[TfidfVectorizer, LogisticRegression]:
    """Fit a fixed TF-IDF and Logistic Regression baseline on training data."""
    vectorizer = vectorizer or TfidfVectorizer(
        max_features=BASELINE_MAX_FEATURES,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    classifier = classifier or LogisticRegression(
        max_iter=1_000,
        random_state=SEED,
    )
    training_features = vectorizer.fit_transform(training_text)
    classifier.fit(training_features, training_labels)
    return vectorizer, classifier


def fit_cnn(
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    verbose: int = 1,
) -> tuple[tf.keras.Model, Any, Any]:
    """Fit the existing CNN using training data and validation data only."""
    tokenizer = prepare_tokenizer(training_data["text"])
    training_features = encode_texts(tokenizer, training_data["text"])
    validation_features = encode_texts(tokenizer, validation_data["text"])
    model = build_model()
    history = model.fit(
        training_features,
        training_data["label"],
        validation_data=(validation_features, validation_data["label"]),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=verbose,
    )
    return model, tokenizer, history


def calculate_metrics(
    true_labels: pd.Series | np.ndarray,
    predicted_labels: pd.Series | np.ndarray,
    test_loss: float | None = None,
) -> dict[str, Any]:
    """Calculate reproducible binary-classification evaluation metrics."""
    precision, recall, f1_score, support = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=[0, 1],
        zero_division=0,
    )
    matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "precision": float(precision[1]),
        "recall": float(recall[1]),
        "f1_score": float(f1_score[1]),
        "averaging": "binary_positive_class",
        "confusion_matrix": matrix.astype(int).tolist(),
        "class_support": {
            LABEL_NAMES[label]: int(support[label]) for label in (0, 1)
        },
    }
    if test_loss is not None:
        metrics["test_loss"] = float(test_loss)
    return metrics


def build_run_metadata(
    train_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    test_data: pd.DataFrame,
    cnn_parameter_count: int,
) -> dict[str, Any]:
    """Build versioned metadata for a completed evaluation run."""
    splits = {
        "train": train_data,
        "validation": validation_data,
        "test": test_data,
    }
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "imdb_reviews",
        "split_sizes": {name: len(data) for name, data in splits.items()},
        "class_counts": {
            name: {
                LABEL_NAMES[label]: int(data["label"].value_counts().get(label, 0))
                for label in (0, 1)
            }
            for name, data in splits.items()
        },
        "random_seed": SEED,
        "versions": {
            "tensorflow": tf.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "cnn_parameter_count": int(cnn_parameter_count),
        "training_configuration": {
            "baseline": {
                "vectorizer": "TfidfVectorizer",
                "max_features": BASELINE_MAX_FEATURES,
                "ngram_range": [1, 2],
                "sublinear_tf": True,
                "classifier": "LogisticRegression",
                "max_iter": 1_000,
            },
            "cnn": {
                "vocabulary_size": VOCAB_SIZE,
                "maximum_sequence_length": MAX_LEN,
                "embedding_dimension": EMBEDDING_DIM,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
            },
        },
    }


def save_evaluation_evidence(
    output_dir: Path,
    metrics: dict[str, dict[str, Any]],
    history: Any,
    metadata: dict[str, Any],
) -> None:
    """Persist metrics, confusion matrices, history, and run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    confusion_rows: list[dict[str, Any]] = []
    for model_name, model_metrics in metrics.items():
        matrix = model_metrics["confusion_matrix"]
        for actual_label, row in zip(("negative", "positive"), matrix, strict=True):
            confusion_rows.append(
                {
                    "model": model_name,
                    "actual_label": actual_label,
                    "predicted_negative": row[0],
                    "predicted_positive": row[1],
                }
            )
    pd.DataFrame(confusion_rows).to_csv(
        output_dir / "confusion_matrix.csv",
        index=False,
    )

    history_frame = pd.DataFrame(history.history)
    history_frame.insert(0, "epoch", np.arange(1, len(history_frame) + 1))
    history_frame.to_csv(output_dir / "training_history.csv", index=False)


def save_candidate_models(
    model: tf.keras.Model,
    tokenizer: Any,
    vectorizer: TfidfVectorizer,
    classifier: LogisticRegression,
    output_dir: Path = CANDIDATES_DIR,
) -> None:
    """Save candidates without modifying the API's current artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(output_dir / "cnn_model.keras")
    for filename, candidate in (
        ("tokenizer.pkl", tokenizer),
        ("tfidf_vectorizer.pkl", vectorizer),
        ("logistic_regression.pkl", classifier),
    ):
        with (output_dir / filename).open("wb") as file_handle:
            pickle.dump(candidate, file_handle)


def main() -> None:
    """Train both candidates, then evaluate the untouched final test split once."""
    set_global_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    train_data, validation_data, test_data = load_imdb_splits(seed=SEED)

    vectorizer, classifier = fit_baseline(train_data["text"], train_data["label"])
    cnn_model, tokenizer, history = fit_cnn(train_data, validation_data)

    baseline_test_features = vectorizer.transform(test_data["text"])
    baseline_predictions = classifier.predict(baseline_test_features)

    cnn_test_features = encode_texts(tokenizer, test_data["text"])
    cnn_test_loss, _ = cnn_model.evaluate(
        cnn_test_features,
        test_data["label"],
        verbose=0,
    )
    cnn_probabilities = cnn_model.predict(cnn_test_features, verbose=0).reshape(-1)
    cnn_predictions = (cnn_probabilities >= 0.5).astype(int)

    metrics = {
        "tfidf_logistic_regression": calculate_metrics(
            test_data["label"],
            baseline_predictions,
        ),
        "cnn": calculate_metrics(
            test_data["label"],
            cnn_predictions,
            test_loss=float(cnn_test_loss),
        ),
    }
    metadata = build_run_metadata(
        train_data,
        validation_data,
        test_data,
        cnn_parameter_count=cnn_model.count_params(),
    )
    save_evaluation_evidence(EVALUATION_DIR, metrics, history, metadata)
    save_candidate_models(cnn_model, tokenizer, vectorizer, classifier)


if __name__ == "__main__":
    main()
