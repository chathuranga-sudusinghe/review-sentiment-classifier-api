from __future__ import annotations

import pickle

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from app.predictor import (
    ArtifactLoadError,
    EmptyTextError,
    SentimentPredictor,
    clean_text,
)


class ReversedClassLogisticRegression(LogisticRegression):
    def predict_proba(self, features):
        return np.array([[0.8, 0.2]])


@pytest.fixture
def predictor_artifacts(tmp_path):
    training_text = [
        "excellent wonderful enjoyable film",
        "great positive delightful movie",
        "awful terrible boring film",
        "bad negative disappointing movie",
    ]
    training_labels = [1, 1, 0, 0]
    vectorizer = TfidfVectorizer().fit(training_text)
    model = LogisticRegression(random_state=42).fit(
        vectorizer.transform(training_text),
        training_labels,
    )
    vectorizer_path = tmp_path / "tfidf_vectorizer.pkl"
    model_path = tmp_path / "logistic_regression.pkl"
    with vectorizer_path.open("wb") as file_handle:
        pickle.dump(vectorizer, file_handle)
    with model_path.open("wb") as file_handle:
        pickle.dump(model, file_handle)
    return vectorizer_path, model_path


def test_predictor_returns_positive_and_negative_probabilities(
    predictor_artifacts,
) -> None:
    predictor = SentimentPredictor(*predictor_artifacts)

    positive = predictor.predict("Excellent, wonderful film!")
    negative = predictor.predict("Awful, terrible film!")

    assert positive["sentiment"] == "positive"
    assert negative["sentiment"] == "negative"
    for result in (positive, negative):
        assert 0.0 <= result["confidence"] <= 1.0
        assert 0.0 <= result["probability"] <= 1.0


def test_predictor_uses_training_preprocessing(predictor_artifacts) -> None:
    predictor = SentimentPredictor(*predictor_artifacts)

    assert clean_text("<br /> Rating: 8/10. I wasn't impressed.") == (
        "rating 8 10 i wasnt impressed"
    )
    with pytest.raises(EmptyTextError, match="empty after preprocessing"):
        predictor.predict("<br /> !!!")


def test_missing_artifact_is_reported(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Required sentiment artifacts"):
        SentimentPredictor(
            tmp_path / "missing-vectorizer.pkl",
            tmp_path / "missing-model.pkl",
        )


def test_invalid_artifact_type_is_rejected(tmp_path) -> None:
    vectorizer_path = tmp_path / "tfidf_vectorizer.pkl"
    model_path = tmp_path / "logistic_regression.pkl"
    with vectorizer_path.open("wb") as file_handle:
        pickle.dump({"not": "a vectorizer"}, file_handle)
    with model_path.open("wb") as file_handle:
        pickle.dump({"not": "a model"}, file_handle)

    with pytest.raises(ArtifactLoadError, match="expected TfidfVectorizer"):
        SentimentPredictor(vectorizer_path, model_path)


def test_corrupted_artifact_is_reported(tmp_path) -> None:
    vectorizer_path = tmp_path / "tfidf_vectorizer.pkl"
    model_path = tmp_path / "logistic_regression.pkl"
    vectorizer_path.write_bytes(b"not a pickle")
    model_path.write_bytes(b"not a pickle")

    with pytest.raises(ArtifactLoadError, match="Failed to load sentiment artifact"):
        SentimentPredictor(vectorizer_path, model_path)


def test_invalid_model_type_is_rejected(tmp_path) -> None:
    vectorizer_path = tmp_path / "tfidf_vectorizer.pkl"
    model_path = tmp_path / "logistic_regression.pkl"
    with vectorizer_path.open("wb") as file_handle:
        pickle.dump(TfidfVectorizer(), file_handle)
    with model_path.open("wb") as file_handle:
        pickle.dump({"not": "a model"}, file_handle)

    with pytest.raises(ArtifactLoadError, match="expected LogisticRegression"):
        SentimentPredictor(vectorizer_path, model_path)


def test_positive_probability_uses_model_class_order(tmp_path) -> None:
    vectorizer = TfidfVectorizer().fit(["good review", "bad review"])
    model = ReversedClassLogisticRegression()
    model.classes_ = np.array([1, 0])
    vectorizer_path = tmp_path / "tfidf_vectorizer.pkl"
    model_path = tmp_path / "logistic_regression.pkl"
    with vectorizer_path.open("wb") as file_handle:
        pickle.dump(vectorizer, file_handle)
    with model_path.open("wb") as file_handle:
        pickle.dump(model, file_handle)

    predictor = SentimentPredictor(vectorizer_path, model_path)
    result = predictor.predict("good review")

    assert predictor.positive_class_index == 0
    assert result == {
        "sentiment": "positive",
        "confidence": 0.8,
        "probability": 0.8,
    }