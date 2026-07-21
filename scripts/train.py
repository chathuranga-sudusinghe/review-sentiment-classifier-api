from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path

# Configure device visibility before TensorFlow is imported, including through
# scripts.data_pipeline.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras.layers import Conv1D, Dense, Embedding, GlobalMaxPooling1D
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from scripts.data_pipeline import SEED, load_imdb_splits, set_global_seed

# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
VOCAB_SIZE = 5000
MAX_LEN = 100
EMBEDDING_DIM = 64
EPOCHS = 5
BATCH_SIZE = 16

# ---------------------------------------------------------
# Logging
# ---------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def prepare_tokenizer(texts: pd.Series) -> Tokenizer:
    """Fit a tokenizer on training text only."""
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    return tokenizer


def encode_texts(tokenizer: Tokenizer, texts: pd.Series) -> np.ndarray:
    """
    Convert text to padded sequences.
    """
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=MAX_LEN, padding="post", truncating="post")
    return padded


def build_model() -> keras.Model:
    """
    Build a simple 1D CNN model for binary sentiment classification.
    """
    model = keras.Sequential(
        [
            Embedding(input_dim=VOCAB_SIZE, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
            Conv1D(filters=64, kernel_size=3, activation="relu"),
            GlobalMaxPooling1D(),
            Dense(32, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_artifacts(model: keras.Model, tokenizer: Tokenizer) -> None:
    """
    Save trained model, tokenizer, and label config.
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = ARTIFACTS_DIR / "model.keras"
    tokenizer_path = ARTIFACTS_DIR / "tokenizer.pkl"
    label_config_path = ARTIFACTS_DIR / "label_config.json"

    model.save(model_path)

    with tokenizer_path.open("wb") as f:
        pickle.dump(tokenizer, f)

    label_config = {
        "negative": 0,
        "positive": 1,
        "max_len": MAX_LEN,
        "vocab_size": VOCAB_SIZE,
    }
    with label_config_path.open("w", encoding="utf-8") as f:
        json.dump(label_config, f, indent=2)

    logger.info("Artifacts saved successfully in %s", ARTIFACTS_DIR)


def main() -> None:
    """
    Run the full training pipeline.
    """
    logger.info("Training configured to use CPU only.")
    logger.info("Starting training pipeline...")
    set_global_seed(SEED)
    train_data, validation_data, test_data = load_imdb_splits(seed=SEED)

    tokenizer = prepare_tokenizer(train_data["text"])

    X_train_padded = encode_texts(tokenizer, train_data["text"])
    X_validation_padded = encode_texts(tokenizer, validation_data["text"])
    X_test_padded = encode_texts(tokenizer, test_data["text"])

    model = build_model()

    logger.info("Training model...")
    model.fit(
        X_train_padded,
        train_data["label"],
        validation_data=(X_validation_padded, validation_data["label"]),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
    )

    loss, accuracy = model.evaluate(X_test_padded, test_data["label"], verbose=0)
    logger.info("Test loss: %.4f", loss)
    logger.info("Test accuracy: %.4f", accuracy)

    save_artifacts(model, tokenizer)
    logger.info("Training pipeline completed successfully.")


if __name__ == "__main__":
    main()
