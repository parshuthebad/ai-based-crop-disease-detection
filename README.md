# AI-Based Crop Disease Detection

An image-classification project that predicts a crop/plant label and a likely disease class from a leaf photo. The prediction API returns the top class, confidence, alternative classes, and general guidance.

> **Important:** This is a machine-learning prototype, not a definitive plant diagnosis. Image quality, lighting, field conditions, and dataset bias can affect predictions. Confirm suspected disease with a qualified local agricultural expert before treatment decisions.

## Features

- FastAPI prediction endpoint and optional Flask alternative.
- Shared OpenCV preprocessing and TensorFlow/Keras inference.
- MobileNetV2 transfer-learning training script.
- Top-k class probabilities and a remedy guidance lookup.
- React + Vite image-upload interface.
- Model-independent API tests.
- Dockerfile for deployment after model artifacts are supplied.

## Repository layout

```text
backend/       FastAPI and Flask APIs
ml/            preprocessing, training, evaluation, inference, remedy text
frontend/      React/Vite upload and prediction interface
tests/         API validation tests
deployment/    Docker and cloud deployment examples
docs/          project, architecture, and dataset notes
```

## Requirements

- Python 3.10
- Node.js 18+ and npm
- A PlantVillage-style dataset arranged in one folder per class for training
- TensorFlow-compatible environment for model training/inference

Install Python dependencies from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the model

The repository does not include trained model weights or the PlantVillage image dataset. Download the dataset from its official source and arrange it like:

```text
data/PlantVillage/
  Apple___Apple_scab/
  Apple___Black_rot/
  Apple___healthy/
  ...
```

Then train from the repository root:

```bash
python ml/train_tensorflow.py --data data/PlantVillage --epochs 15 --batch-size 32 --out ml/models
```

This creates:
- `ml/models/crop_model.keras`
- `ml/models/class_names.json`

Evaluate the model:

```bash
python ml/evaluate.py --data data/PlantVillage --model ml/models/crop_model.keras
```

Do not publish dataset files or model weights unless their licenses permit redistribution.

## Run the API

After training or installing both model artifacts:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

- Health: http://127.0.0.1:8000/api/health
- Interactive API docs: http://127.0.0.1:8000/docs

The API expects multipart form data with a file field named `file`. Accepted formats are JPEG, PNG, and WebP; maximum size is 10 MB.

## Run the frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL (normally http://localhost:5173). To use a different API host, create `frontend/.env`:

```env
VITE_API_URL=http://localhost:8000
```

For a deployed frontend, set `VITE_API_URL` to the public API URL at build time and configure backend `CORS_ORIGINS` to the exact frontend origin(s), comma-separated.

## Tests

```bash
pytest -q
```

Tests cover API health and unsupported file types without requiring model weights. A real prediction requires both model files and the Python ML dependencies.

## Docker

Build from the repository root so the Dockerfile can copy the backend and ML package:

```bash
docker build -f deployment/Dockerfile -t crop-disease-api .
docker run --rm -p 8080:8080 crop-disease-api
```

Ensure `ml/models/crop_model.keras` and `ml/models/class_names.json` are present in the build context before building. For production, use a non-root container user, pin and scan dependencies, and keep model artifacts in a controlled artifact store.

## Model and dataset notes

- Training uses MobileNetV2 with ImageNet weights and a validation split.
- Class names are derived from dataset folder names and saved alongside the model.
- Inference uses the saved class-name order; do not reorder or edit it independently of the trained model.
- Dataset performance may not generalize to images from different cameras, farms, regions, or disease stages.

## Safety and limitations

Remedy text is generic educational information, not pesticide instructions or a substitute for local label requirements. Always follow local agricultural regulations and product labels; consult an agronomist for treatment decisions.

## License

MIT. See [LICENSE](LICENSE).
