from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts import evaluate
from scripts.evaluate import (
    build_run_metadata,
    calculate_metrics,
    fit_baseline,
    save_evaluation_evidence,
)


def test_baseline_vectorizer_and_classifier_fit_only_training_data() -> None:
    training_text = pd.Series(["trainingword useful", "trainingword poor"])
    training_labels = pd.Series([1, 0])

    vectorizer, classifier = fit_baseline(training_text, training_labels)

    assert "trainingword" in vectorizer.vocabulary_
    assert "validationword" not in vectorizer.vocabulary_
    assert "testword" not in vectorizer.vocabulary_
    assert classifier.classes_.tolist() == [0, 1]


def test_metric_calculation_includes_required_binary_evidence() -> None:
    metrics = calculate_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 1, 1]),
        test_loss=0.25,
    )

    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 2 / 3
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 0.8
    assert metrics["test_loss"] == 0.25
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["class_support"] == {"negative": 2, "positive": 2}


def test_evaluation_files_contain_required_fields(tmp_path) -> None:
    train = pd.DataFrame({"text": ["train negative", "train positive"], "label": [0, 1]})
    validation = pd.DataFrame(
        {"text": ["validation negative", "validation positive"], "label": [0, 1]}
    )
    test = pd.DataFrame({"text": ["test negative", "test positive"], "label": [0, 1]})
    baseline_metrics = calculate_metrics(test["label"], np.array([0, 1]))
    cnn_metrics = calculate_metrics(test["label"], np.array([0, 1]), test_loss=0.1)
    metrics = {"tfidf_logistic_regression": baseline_metrics, "cnn": cnn_metrics}
    metadata = build_run_metadata(train, validation, test, cnn_parameter_count=123)
    history = SimpleNamespace(
        history={
            "loss": [0.6],
            "accuracy": [0.7],
            "val_loss": [0.5],
            "val_accuracy": [0.8],
        }
    )

    save_evaluation_evidence(tmp_path, metrics, history, metadata)

    assert {
        "metrics.json",
        "confusion_matrix.csv",
        "training_history.csv",
        "run_metadata.json",
    } == {path.name for path in tmp_path.iterdir()}
    saved_metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    saved_metadata = json.loads(
        (tmp_path / "run_metadata.json").read_text(encoding="utf-8")
    )
    required_metrics = {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "confusion_matrix",
        "class_support",
    }
    assert required_metrics <= saved_metrics["tfidf_logistic_regression"].keys()
    assert required_metrics | {"test_loss"} <= saved_metrics["cnn"].keys()
    assert saved_metadata["dataset_name"] == "imdb_reviews"
    assert saved_metadata["split_sizes"] == {"train": 2, "validation": 2, "test": 2}
    assert saved_metadata["random_seed"] == 42
    assert saved_metadata["cnn_parameter_count"] == 123


def test_main_defers_test_use_until_after_both_models_are_fitted(monkeypatch) -> None:
    train = pd.DataFrame({"text": ["train negative", "train positive"], "label": [0, 1]})
    validation = pd.DataFrame(
        {"text": ["validation negative", "validation positive"], "label": [0, 1]}
    )
    test = pd.DataFrame({"text": ["test negative", "test positive"], "label": [0, 1]})
    events: list[str] = []

    class FakeVectorizer:
        def transform(self, texts):
            assert events == ["baseline_fit", "cnn_fit"]
            assert texts.tolist() == test["text"].tolist()
            events.append("baseline_test_transform")
            return np.zeros((len(texts), 1))

    class FakeClassifier:
        def predict(self, features):
            return np.array([0, 1])

    class FakeModel:
        def evaluate(self, features, labels, verbose):
            assert events[-1] == "cnn_test_encode"
            events.append("cnn_test_evaluate")
            return 0.2, 1.0

        def predict(self, features, verbose):
            return np.array([[0.1], [0.9]])

        def count_params(self):
            return 123

    def fake_fit_baseline(texts, labels):
        assert texts.tolist() == train["text"].tolist()
        assert labels.tolist() == train["label"].tolist()
        events.append("baseline_fit")
        return FakeVectorizer(), FakeClassifier()

    def fake_fit_cnn(training_data, validation_data):
        pd.testing.assert_frame_equal(training_data, train)
        pd.testing.assert_frame_equal(validation_data, validation)
        events.append("cnn_fit")
        return FakeModel(), object(), SimpleNamespace(history={"loss": [0.1]})

    def fake_encode_texts(tokenizer, texts):
        assert texts.tolist() == test["text"].tolist()
        events.append("cnn_test_encode")
        return np.zeros((len(texts), 1))

    monkeypatch.setattr(evaluate, "set_global_seed", lambda seed: None)
    monkeypatch.setattr(
        evaluate,
        "load_imdb_splits",
        lambda seed: (train, validation, test),
    )
    monkeypatch.setattr(evaluate, "fit_baseline", fake_fit_baseline)
    monkeypatch.setattr(evaluate, "fit_cnn", fake_fit_cnn)
    monkeypatch.setattr(evaluate, "encode_texts", fake_encode_texts)
    monkeypatch.setattr(evaluate, "save_evaluation_evidence", lambda *args: None)
    monkeypatch.setattr(evaluate, "save_candidate_models", lambda *args: None)

    evaluate.main()

    assert events[:2] == ["baseline_fit", "cnn_fit"]
    assert events[2:] == [
        "baseline_test_transform",
        "cnn_test_encode",
        "cnn_test_evaluate",
    ]
