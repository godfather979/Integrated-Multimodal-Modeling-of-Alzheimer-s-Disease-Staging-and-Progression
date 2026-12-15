# Alzheimer's Digital Twin

Code, data, and reproducible experiments accompanying the journal paper on the **Alzheimer's Digital Twin** — a longitudinal staging, progression forecasting, counterfactual simulation, and explainability framework.

## Repository Structure

```text
.
├── client/        # Frontend web application (React / Next.js)
├── server/        # FastAPI backend, ML inference package (ml/twin/), and pytest suite
├── data/          # Aggregated tabular datasets, sample inputs, and class-wise MRI images
└── experiments/   # Reproducible training, evaluation, paper tables, and figure scripts
```

## Quickstart

### 1. Backend Server (`server/`)
```bash
cd server
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
See [server/API_CONTRACT.md](server/API_CONTRACT.md) for the full REST API specification.

### 2. Frontend Client (`client/`)
```bash
cd client
npm install
npm run dev
```
The app runs at `http://localhost:3000` by default.

### 3. Standalone ML Inference (No Server Required)
The core Digital Twin ML package (`server/ml/twin/`) has no web-server dependencies and can be called directly from Python:

```python
import sys
sys.path.insert(0, "server")

from ml.twin.stager import get_stager
from ml.twin.progression import get_progression

stager = get_stager()
progression = get_progression()
```

### 3. Running Backend Tests
```bash
cd server
pytest tests/
```

### 4. Reproducing Paper Experiments & Figures
See [experiments/README.md](experiments/README.md) for the full list of experiment modules (`01_cohort_freeze` through `08_network_analysis` and `figures/`). Shared paths are configured in [experiments/common/config.yaml](experiments/common/config.yaml).
