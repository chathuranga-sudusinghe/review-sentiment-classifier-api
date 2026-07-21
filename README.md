# Review Sentiment Classifier API

A small, reproducible NLP evidence project that serves binary IMDb review
sentiment predictions through FastAPI.

## Selected model

The production API uses a TF-IDF vectorizer and Logistic Regression classifier.
The 1D CNN remains an evaluated comparison model and is not used for API
inference.

The selected serving artifacts are:

- `artifacts/production/tfidf_vectorizer.pkl`
- `artifacts/production/logistic_regression.pkl`

Evaluation candidates remain under `evaluation/candidates/`. Legacy CNN
artifacts remain under `artifacts/` for project history, but neither location is
loaded by the API.

## API inference flow

1. FastAPI validates the review text.
2. The API applies the same HTML removal, lowercasing, punctuation replacement,
   apostrophe handling, and whitespace normalization used during training.
3. The production TF-IDF vectorizer transforms the cleaned review.
4. Logistic Regression returns class probabilities.
5. The API returns the sentiment, predicted-class confidence, and positive-class
   probability.

Available endpoints:

- `GET /health`
- `POST /predict`
- Interactive documentation at `/docs`

Example request:

```json
{
  "text": "This film was thoughtful and enjoyable."
}
```

Example response shape:

```json
{
  "sentiment": "positive",
  "confidence": 0.91,
  "probability": 0.91
}
```

`probability` always means positive-class probability. `confidence` means the
probability of the returned sentiment class.

## Data and evaluation

IMDb Reviews are loaded through TensorFlow Datasets. The official train and
test sources remain separate. The reproducible balanced subsets contain 7,000
training reviews, 1,500 validation reviews, and 1,500 final test reviews.
Cleaned duplicates and cross-split text overlap are removed before sampling.

TF-IDF + Logistic Regression is the selected serving model. The existing 1D CNN
was trained and evaluated as a comparison model. Durable comparison evidence is
stored under `evaluation/`.

## Local setup and commands

Create a virtual environment and install the full development and training
dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the API:

```powershell
python -m uvicorn app.main:app --reload
```

Run all tests:

```powershell
python -m pytest -q
```

Run the CNN training entry point:

```powershell
python -m scripts.train
```

The training entry point sets `CUDA_VISIBLE_DEVICES=-1` before TensorFlow is
imported, so CNN comparison training runs on CPU by default. This avoids local
CUDA compatibility being a prerequisite for this small dataset.

## Docker

The Docker image is inference-only. It installs `requirements-api.txt` and
contains only the application package plus the two production Logistic
Regression artifacts. Training scripts, evaluation files, dataset caches, local
environments, tests, and legacy CNN artifacts are excluded from the build
context and image.

Build and run:

```powershell
docker build -t review-sentiment-classifier-api .
docker run --rm --name review-sentiment-api -p 8000:8000 review-sentiment-classifier-api
```

Check health:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Request a prediction:

```powershell
$body = @{ text = "This film was thoughtful and enjoyable." } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```

## Project layout

```text
app/                         FastAPI application and Logistic Regression inference
artifacts/production/        Selected production-serving artifacts
artifacts/                   Legacy CNN artifacts retained in the repository
evaluation/                  Metrics, history, metadata, and candidate artifacts
scripts/data_pipeline.py     Reproducible IMDb preparation
scripts/evaluate.py          Baseline and CNN comparison workflow
scripts/train.py             CPU-only CNN training entry point
tests/                       Data, evaluation, predictor, API, and device tests
Dockerfile                   Inference-only container definition
requirements-api.txt         Runtime-only container dependencies
requirements.txt             Development, testing, and training dependencies
```
