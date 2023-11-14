# ChurnShield

Predicts customer churn probability using a Random Forest classifier trained
on real telecom data. Returns churn probability, risk level, top 3 reasons
driving the prediction, and a recommended retention action.

Built to show how ML models get trained, evaluated, serialized, and served
in production — not just in a Jupyter notebook.

## What it does

- Trains Random Forest on 7,043 real telecom customer records
- 77% accuracy, 0.84 ROC-AUC across 19 features
- FastAPI REST endpoint — POST customer profile, get churn prediction
- Explains predictions — top 3 reasons with business context
- Web UI for manual predictions
- Auto-generated API docs at /docs
- Fully Dockerized — one command to run

## Run with Docker
```bash
git clone https://github.com/chayvarmaa/churn-shield
cd churn-shield
docker-compose up --build
```

Open http://localhost:8000

Model trains automatically on startup inside the container.

## Run locally
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 train.py
uvicorn app:app --reload --port 8000
```

## API
```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 3,
    "monthly_charges": 89.50,
    "total_charges": 268.50,
    "contract": "Month-to-month",
    "payment_method": "Electronic check",
    "internet_service": "Fiber optic",
    "tech_support": "No",
    "online_security": "No"
  }'
```

Response:
```json
{
  "churn_probability": 0.8341,
  "churn_risk": "CRITICAL",
  "prediction": "LIKELY TO CHURN",
  "confidence": "83.4%",
  "top_reasons": [
    {
      "rank": 1,
      "feature": "Contract Type",
      "value": "Month-to-month",
      "insight": "No long-term contract — zero penalty to leave"
    }
  ],
  "recommendation": "Immediate intervention needed — offer a discounted annual contract"
}
```

## What I learned

- Random Forest classifier with scikit-learn
- ColumnTransformer + Pipeline — preprocessing and model as one object
- OneHotEncoder for categorical features
- Feature importance extraction and explainability
- joblib model serialization
- FastAPI + Pydantic — typed API with auto-validation
- ROC-AUC, precision, recall, F1 evaluation
- Docker single-container deployment