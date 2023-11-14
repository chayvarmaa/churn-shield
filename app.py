import json
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from predictor import predict, feature_info

app = FastAPI(
    title="ChurnShield API",
    description="Predicts customer churn probability using Random Forest",
    version="1.0.0"
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# ── REST API endpoint ──────────────────────────────────────────────

from pydantic import BaseModel
from typing import Optional

class CustomerInput(BaseModel):
    tenure:            int
    monthly_charges:   float
    total_charges:     float
    contract:          str
    payment_method:    str
    internet_service:  str
    tech_support:      str
    online_security:   str
    online_backup:     Optional[str] = "No"
    device_protection: Optional[str] = "No"
    streaming_tv:      Optional[str] = "No"
    streaming_movies:  Optional[str] = "No"
    phone_service:     Optional[str] = "Yes"
    multiple_lines:    Optional[str] = "No"
    paperless_billing: Optional[str] = "Yes"
    senior_citizen:    Optional[int] = 0
    partner:           Optional[str] = "No"
    dependents:        Optional[str] = "No"
    gender:            Optional[str] = "Male"


@app.post("/api/predict")
def api_predict(customer: CustomerInput):
    result = predict(customer.dict())
    return JSONResponse(content=result)


@app.get("/api/model-info")
def model_info():
    return JSONResponse(content={
        "accuracy":   feature_info["accuracy"],
        "roc_auc":    feature_info["roc_auc"],
        "train_size": feature_info["train_size"],
        "churn_rate": feature_info["churn_rate"],
        "top_features": feature_info["feature_importances"][:10]
    })


# ── Web UI ─────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "model_info": feature_info
    })


@app.post("/predict", response_class=HTMLResponse)
def predict_form(
    request: Request,
    tenure:            int   = Form(...),
    monthly_charges:   float = Form(...),
    total_charges:     float = Form(...),
    contract:          str   = Form(...),
    payment_method:    str   = Form(...),
    internet_service:  str   = Form(...),
    tech_support:      str   = Form(...),
    online_security:   str   = Form(...),
    online_backup:     str   = Form("No"),
    device_protection: str   = Form("No"),
    streaming_tv:      str   = Form("No"),
    streaming_movies:  str   = Form("No"),
    phone_service:     str   = Form("Yes"),
    multiple_lines:    str   = Form("No"),
    paperless_billing: str   = Form("Yes"),
    senior_citizen:    int   = Form(0),
    partner:           str   = Form("No"),
    dependents:        str   = Form("No"),
    gender:            str   = Form("Male"),
):
    customer = {
        "tenure":            tenure,
        "monthly_charges":   monthly_charges,
        "total_charges":     total_charges,
        "contract":          contract,
        "payment_method":    payment_method,
        "internet_service":  internet_service,
        "tech_support":      tech_support,
        "online_security":   online_security,
        "online_backup":     online_backup,
        "device_protection": device_protection,
        "streaming_tv":      streaming_tv,
        "streaming_movies":  streaming_movies,
        "phone_service":     phone_service,
        "multiple_lines":    multiple_lines,
        "paperless_billing": paperless_billing,
        "senior_citizen":    senior_citizen,
        "partner":           partner,
        "dependents":        dependents,
        "gender":            gender,
    }
    result = predict(customer)
    return templates.TemplateResponse("result.html", {
        "request": request,
        "result":  result,
        "customer": customer
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)