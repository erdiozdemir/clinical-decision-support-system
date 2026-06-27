# 🧬 Clinical Decision Support System

#####

> **AI-powered drug response prediction platform** using genomic biomarkers (gene expression + mutation profiles), XGBoost classification, SHAP explainability, FastAPI backend, and a clinical-grade dashboard frontend.

---

## 🏗 Architecture

```
React Frontend (SPA)
       ↓
FastAPI Backend  (/predict, /report, /patients, /health)
       ↓
ML Pipeline  (XGBoost + SHAP)
       ↓
PostgreSQL / SQLite (predictions, patients, reports)
       ↓
PDF + HTML Clinical Reports
```

## 📁 Project Structure

```
clinical-decision-system/
├── data/
│   ├── raw/                    # CSV inputs (expression, mutation, labels)
│   └── processed/              # Feature matrix, SHAP plots, metrics
├── src/
│   ├── data/                   # load_data.py, preprocess.py
│   ├── features/               # build_features.py
│   ├── models/                 # train.py, predict.py
│   ├── explainability/         # shap_analysis.py
│   ├── report/                 # generate_report.py (PDF + HTML)
│   ├── db/                     # models.py, database.py, crud.py
│   └── pipeline.py             # Master runner
├── api/
│   ├── main.py                 # FastAPI app
│   ├── schemas.py              # Pydantic models
│   └── routes/                 # predict.py, report.py, patients.py
├── frontend/
│   ├── index.html              # SPA shell
│   ├── style.css               # Full design system
│   └── app.js                  # Application logic + Chart.js
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the ML Pipeline (generates model.pkl + SHAP plots)

```bash
python src/pipeline.py
```

### 3. Start the API

```bash
uvicorn api.main:app --reload
```

API docs → http://localhost:8000/docs

### 4. Open the Frontend

Simply open `frontend/index.html` in your browser. Or serve it:

```bash
# Python built-in server
python -m http.server 3000 --directory frontend
```

Frontend → http://localhost:3000

---

## 🗄 Database

**Default**: SQLite (`clinical.db`) — zero config, works immediately.

**PostgreSQL** (production): set environment variable:

```bash
DATABASE_URL=postgresql://postgres:password@localhost:5432/clinical_db
```

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/health` | API + model status |
| `GET`  | `/model/info` | Model metadata + top features |
| `POST` | `/predict` | Drug response prediction |
| `POST` | `/predict/batch` | Batch prediction |
| `POST` | `/report/pdf` | Download PDF report |
| `POST` | `/report/html` | Download HTML report |
| `GET`  | `/patients` | List all patients |
| `GET`  | `/patients/{id}/predictions` | Patient history |
| `GET`  | `/docs` | Swagger UI |

---

## 🔬 Prediction API Example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "P001",
    "cancer_type": "LUAD",
    "stage": "II",
    "features": {
      "EGFR": 5.64, "TP53": -0.23, "KRAS": 1.2,
      "EGFR_mut": 0, "TP53_mut": 1, "KRAS_mut": 1
    }
  }'
```

Response:
```json
{
  "patient_id": "P001",
  "prediction": 1,
  "label": "Responder",
  "confidence": 87.4,
  "probabilities": { "responder": 87.4, "non_responder": 12.6 },
  "top_features": [{ "feature": "EGFR", "importance": 0.312 }]
}
```

---

## 🐳 Docker

```bash
# Build
docker build -t clinical-ai .

# Run with SQLite
docker run -p 8000:8000 clinical-ai

# Run with PostgreSQL
docker run -p 8000:8000 \
  -e DATABASE_URL="postgresql://user:pass@host:5432/clinical_db" \
  clinical-ai
```

---

## 🔭 Phase 2 — TCGA Integration

The pipeline interface is stable — swap data source without changing ML code:

```python
# Phase 1 (current)
load_all("data/raw/expression_sample.csv", ...)

# Phase 2 (TCGA)
load_all("tcga/TCGA-LUAD.htseq_counts.tsv", ...)
```

---

## ⚠️ Disclaimer

This system is for **research and decision support** only. It does not constitute a medical diagnosis. Clinical decisions must be reviewed by qualified healthcare professionals.
