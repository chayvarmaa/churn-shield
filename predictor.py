import joblib
import json
import numpy as np
import pandas as pd

MODEL_PATH = "models/churn_model.pkl"
FEATURES_PATH = "models/feature_info.json"

# load once at startup
pipeline = joblib.load(MODEL_PATH)
with open(FEATURES_PATH) as f:
    feature_info = json.load(f)

NUM_FEATURES = feature_info["num_features"]
CAT_FEATURES = feature_info["cat_features"]
FEATURE_IMPORTANCES = {
    item["feature"]: item["importance"]
    for item in feature_info["feature_importances"]
}

# average values from training data — used to explain deviations
AVERAGES = {
    "tenure":         32.4,
    "MonthlyCharges": 64.8,
    "TotalCharges":   2283.3,
    "SeniorCitizen":  0.16,
}

# human readable explanations for high-churn feature values
INSIGHTS = {
    "tenure": {
        "high_churn": "Very new customer — low loyalty, easy to leave",
        "low_churn":  "Long-term customer — high switching cost"
    },
    "MonthlyCharges": {
        "high_churn": "High monthly bill — price sensitivity risk",
        "low_churn":  "Affordable plan — less price pressure"
    },
    "TotalCharges": {
        "high_churn": "High total spend — may feel they've paid too much",
        "low_churn":  "Low total investment — still early relationship"
    },
    "Contract_Month-to-month": {
        "high_churn": "No long-term contract — zero penalty to leave"
    },
    "Contract_Two year": {
        "low_churn": "Two-year contract — strong commitment"
    },
    "Contract_One year": {
        "low_churn": "One-year contract — moderate commitment"
    },
    "OnlineSecurity_No": {
        "high_churn": "No online security — missing key protection service"
    },
    "OnlineSecurity_Yes": {
        "low_churn": "Has online security — more invested in the service"
    },
    "TechSupport_No": {
        "high_churn": "No tech support — unresolved issues drive churn"
    },
    "TechSupport_Yes": {
        "low_churn": "Has tech support — issues get resolved, stays happy"
    },
    "InternetService_Fiber optic": {
        "high_churn": "Fiber optic users churn more — high cost, high expectations"
    },
    "InternetService_DSL": {
        "low_churn": "DSL users tend to be more stable"
    },
    "PaymentMethod_Electronic check": {
        "high_churn": "Electronic check — least committed payment method"
    },
    "PaymentMethod_Credit card (automatic)": {
        "low_churn": "Auto credit card payment — set-and-forget, less likely to cancel"
    },
    "OnlineBackup_No": {
        "high_churn": "No online backup — not deeply integrated with services"
    },
    "DeviceProtection_No": {
        "high_churn": "No device protection — lower service dependency"
    },
    "PaperlessBilling_Yes": {
        "high_churn": "Paperless billing correlates with higher churn"
    },
    "SeniorCitizen": {
        "high_churn": "Senior citizen — often on fixed income, price sensitive"
    },
}


def get_risk_label(prob):
    if prob >= 0.75:
        return "CRITICAL"
    elif prob >= 0.55:
        return "HIGH"
    elif prob >= 0.35:
        return "MEDIUM"
    else:
        return "LOW"


def get_recommendation(prob, reasons):
    if prob >= 0.75:
        return "Immediate intervention needed — offer a discounted annual contract or premium add-on"
    elif prob >= 0.55:
        return "Proactive outreach recommended — highlight value of security and support services"
    elif prob >= 0.35:
        return "Monitor closely — consider a loyalty reward or service upgrade offer"
    else:
        return "Low risk — standard engagement is sufficient"


def build_feature_vector(customer: dict) -> pd.DataFrame:
    row = {
        "tenure":           customer.get("tenure", 0),
        "MonthlyCharges":   customer.get("monthly_charges", 0),
        "TotalCharges":     customer.get("total_charges", 0),
        "SeniorCitizen":    customer.get("senior_citizen", 0),
        "gender":           customer.get("gender", "Male"),
        "Partner":          customer.get("partner", "No"),
        "Dependents":       customer.get("dependents", "No"),
        "PhoneService":     customer.get("phone_service", "Yes"),
        "MultipleLines":    customer.get("multiple_lines", "No"),
        "InternetService":  customer.get("internet_service", "Fiber optic"),
        "OnlineSecurity":   customer.get("online_security", "No"),
        "OnlineBackup":     customer.get("online_backup", "No"),
        "DeviceProtection": customer.get("device_protection", "No"),
        "TechSupport":      customer.get("tech_support", "No"),
        "StreamingTV":      customer.get("streaming_tv", "No"),
        "StreamingMovies":  customer.get("streaming_movies", "No"),
        "Contract":         customer.get("contract", "Month-to-month"),
        "PaperlessBilling": customer.get("paperless_billing", "Yes"),
        "PaymentMethod":    customer.get("payment_method", "Electronic check"),
    }
    return pd.DataFrame([row])


def get_top_reasons(customer: dict, churn_direction: str) -> list:
    reasons = []

    # check numerical features
    tenure = customer.get("tenure", 0)
    if tenure <= 6:
        reasons.append({
            "feature": "Tenure",
            "value": f"{tenure} months",
            "insight": INSIGHTS["tenure"]["high_churn"],
            "score": FEATURE_IMPORTANCES.get("tenure", 0) * 1.5
        })
    elif tenure >= 48:
        reasons.append({
            "feature": "Tenure",
            "value": f"{tenure} months",
            "insight": INSIGHTS["tenure"]["low_churn"],
            "score": FEATURE_IMPORTANCES.get("tenure", 0) * 1.5
        })

    monthly = customer.get("monthly_charges", 0)
    if monthly > 75:
        reasons.append({
            "feature": "Monthly Charges",
            "value": f"${monthly:.2f}",
            "insight": INSIGHTS["MonthlyCharges"]["high_churn"],
            "score": FEATURE_IMPORTANCES.get("MonthlyCharges", 0) * 1.2
        })
    elif monthly < 40:
        reasons.append({
            "feature": "Monthly Charges",
            "value": f"${monthly:.2f}",
            "insight": INSIGHTS["MonthlyCharges"]["low_churn"],
            "score": FEATURE_IMPORTANCES.get("MonthlyCharges", 0)
        })

    # check categorical features
    contract = customer.get("contract", "")
    contract_key = f"Contract_{contract}"
    if contract_key in INSIGHTS:
        direction = "high_churn" if "Month-to-month" in contract else "low_churn"
        if direction in INSIGHTS[contract_key]:
            reasons.append({
                "feature": "Contract Type",
                "value": contract,
                "insight": INSIGHTS[contract_key][direction],
                "score": FEATURE_IMPORTANCES.get(contract_key, 0) * 2.0
            })

    security = customer.get("online_security", "")
    security_key = f"OnlineSecurity_{security}"
    if security_key in INSIGHTS:
        direction = "high_churn" if security == "No" else "low_churn"
        if direction in INSIGHTS[security_key]:
            reasons.append({
                "feature": "Online Security",
                "value": security,
                "insight": INSIGHTS[security_key][direction],
                "score": FEATURE_IMPORTANCES.get(security_key, 0)
            })

    support = customer.get("tech_support", "")
    support_key = f"TechSupport_{support}"
    if support_key in INSIGHTS:
        direction = "high_churn" if support == "No" else "low_churn"
        if direction in INSIGHTS[support_key]:
            reasons.append({
                "feature": "Tech Support",
                "value": support,
                "insight": INSIGHTS[support_key][direction],
                "score": FEATURE_IMPORTANCES.get(support_key, 0)
            })

    internet = customer.get("internet_service", "")
    internet_key = f"InternetService_{internet}"
    if internet_key in INSIGHTS:
        direction = "high_churn" if internet == "Fiber optic" else "low_churn"
        if direction in INSIGHTS.get(internet_key, {}):
            reasons.append({
                "feature": "Internet Service",
                "value": internet,
                "insight": INSIGHTS[internet_key][direction],
                "score": FEATURE_IMPORTANCES.get(internet_key, 0)
            })

    payment = customer.get("payment_method", "")
    payment_key = f"PaymentMethod_{payment}"
    if payment_key in INSIGHTS:
        direction = "high_churn" if "Electronic check" in payment else "low_churn"
        if direction in INSIGHTS.get(payment_key, {}):
            reasons.append({
                "feature": "Payment Method",
                "value": payment,
                "insight": INSIGHTS[payment_key][direction],
                "score": FEATURE_IMPORTANCES.get(payment_key, 0)
            })

    # sort by importance score and return top 3
    reasons = sorted(reasons, key=lambda x: x["score"], reverse=True)[:3]

    for i, r in enumerate(reasons):
        r["rank"] = i + 1
        del r["score"]

    return reasons


def predict(customer: dict) -> dict:
    df = build_feature_vector(customer)
    prob = float(pipeline.predict_proba(df)[0][1])
    prediction = "LIKELY TO CHURN" if prob >= 0.5 else "LIKELY TO STAY"
    risk = get_risk_label(prob)
    churn_direction = "high_churn" if prob >= 0.5 else "low_churn"
    reasons = get_top_reasons(customer, churn_direction)
    recommendation = get_recommendation(prob, reasons)

    # count risk factors
    high_risk = sum(1 for r in reasons if "high_churn" in str(r))
    low_risk = sum(1 for r in reasons if "low_churn" in str(r))

    return {
        "churn_probability": round(prob, 4),
        "churn_risk": risk,
        "prediction": prediction,
        "confidence": f"{round(max(prob, 1-prob) * 100, 1)}%",
        "top_reasons": reasons,
        "risk_breakdown": {
            "high_risk_factors": high_risk,
            "low_risk_factors":  low_risk,
        },
        "recommendation": recommendation,
        "model_info": {
            "accuracy":  feature_info["accuracy"],
            "roc_auc":   feature_info["roc_auc"],
            "trained_on": feature_info["train_size"]
        }
    }