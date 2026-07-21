from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "production"
VECTORIZER_PATH = PRODUCTION_ARTIFACTS_DIR / "tfidf_vectorizer.pkl"
MODEL_PATH = PRODUCTION_ARTIFACTS_DIR / "logistic_regression.pkl"


class ArtifactLoadError(RuntimeError):
    """Raised when sentiment artifacts cannot be loaded or validated."""


class EmptyTextError(ValueError):
    """Raised when preprocessing removes all usable text."""


def clean_text(text: str) -> str:
    """Apply the exact text cleaning used by the training pipeline."""
    cleaned = re.sub(r"<[^>]*>", " ", str(text))
    cleaned = cleaned.lower()
    cleaned = re.sub(r"['’]", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class SentimentPredictor:
    """Load evaluated artifacts once and serve sentiment predictions."""

    def __init__(
        self,
        vectorizer_path: Path = VECTORIZER_PATH,
        model_path: Path = MODEL_PATH,
    ) -> None:
        self.vectorizer_path = Path(vectorizer_path)
        self.model_path = Path(model_path)
        self.vectorizer: TfidfVectorizer
        self.model: LogisticRegression
        self.positive_class_index: int
        self._load_artifacts()

    @staticmethod
    def _load_pickle(path: Path) -> object:
        try:
            with path.open("rb") as file_handle:
                return pickle.load(file_handle)
        except Exception as exc:
            raise ArtifactLoadError(
                f"Failed to load sentiment artifact: {path.name}"
            ) from exc

    def _load_artifacts(self) -> None:
        missing_files = [
            path
            for path in (self.vectorizer_path, self.model_path)
            if not path.is_file()
        ]
        if missing_files:
            missing_names = ", ".join(path.name for path in missing_files)
            raise FileNotFoundError(
                f"Required sentiment artifacts are missing: {missing_names}"
            )

        logger.info("Loading production sentiment artifacts...")
        vectorizer = self._load_pickle(self.vectorizer_path)
        model = self._load_pickle(self.model_path)

        if not isinstance(vectorizer, TfidfVectorizer):
            raise ArtifactLoadError(
                "Invalid vectorizer artifact: expected TfidfVectorizer."
            )
        if not isinstance(model, LogisticRegression):
            raise ArtifactLoadError(
                "Invalid model artifact: expected LogisticRegression."
            )
        if not callable(getattr(model, "predict_proba", None)):
            raise ArtifactLoadError(
                "Invalid model artifact: predict_proba is not supported."
            )

        classes = np.asarray(getattr(model, "classes_", []))
        if classes.ndim != 1 or set(classes.tolist()) != {0, 1}:
            raise ArtifactLoadError(
                "Invalid model artifact: expected binary classes 0 and 1."
            )
        positive_indices = np.flatnonzero(classes == 1)
        if len(positive_indices) != 1:
            raise ArtifactLoadError(
                "Invalid model artifact: positive class 1 is unavailable."
            )

        self.vectorizer = vectorizer
        self.model = model
        self.positive_class_index = int(positive_indices[0])
        logger.info("Production sentiment artifacts loaded successfully.")

    def predict(self, text: str) -> dict[str, float | str]:
        """Predict sentiment using positive-class probability."""
        cleaned_text = clean_text(text)
        if not cleaned_text:
            raise EmptyTextError("Review text is empty after preprocessing.")

        features = self.vectorizer.transform([cleaned_text])
        probabilities = np.asarray(self.model.predict_proba(features), dtype=float)
        expected_shape = (1, len(self.model.classes_))
        if probabilities.shape != expected_shape:
            raise RuntimeError(
                "The sentiment model returned an invalid probability shape."
            )

        probability = float(probabilities[0, self.positive_class_index])
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise RuntimeError("The sentiment model returned an invalid probability.")

        sentiment = "positive" if probability >= 0.5 else "negative"
        confidence = probability if sentiment == "positive" else 1.0 - probability
        return {
            "sentiment": sentiment,
            "confidence": round(confidence, 4),
            "probability": round(probability, 4),
        }


predictor = SentimentPredictor()
