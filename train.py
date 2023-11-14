import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
import joblib
import os
import json

DATA_PATH = "data/Telco-Customer-Churn.csv"
MODEL_PATH = "models/churn_model.pkl"
FEATURES_PATH = "models/feature_info.json"


def load_and_clean(path):
    df = pd.read_csv(path)

    # drop customerID — not a feature
    df.drop("customerID", axis=1, inplace=True)

    # TotalCharges has spaces — convert to float
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # fill nulls with median (only 11 rows)
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    # target: Churn → binary
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    print(f"dataset shape: {df.shape}")
    print(f"churn rate: {df['Churn'].mean():.1%}")
    print(f"nulls: {df.isnull().sum().sum()}")

    return df


def build_pipeline(num_features, cat_features):
    # numerical: just scale
    num_transformer = StandardScaler()

    # categorical: one-hot encode
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(transformers=[
        ("num", num_transformer, num_features),
        ("cat", cat_transformer, cat_features),
    ])

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",  # handles class imbalance
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline


def get_feature_importances(pipeline, num_features, cat_features):
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # get feature names after one-hot encoding
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_feature_names = cat_encoder.get_feature_names_out(cat_features).tolist()
    all_feature_names = num_features + cat_feature_names

    importances = classifier.feature_importances_
    feature_imp = sorted(
        zip(all_feature_names, importances),
        key=lambda x: x[1],
        reverse=True
    )

    print("\ntop 15 feature importances:")
    for name, imp in feature_imp[:15]:
        bar = "█" * int(imp * 100)
        print(f"  {name:<35} {imp:.4f} {bar}")

    return feature_imp


def evaluate(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\naccuracy:  {acc:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print("\nclassification report:")
    print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"]))

    return acc, auc


def main():
    print("=== ChurnShield Training ===\n")

    df = load_and_clean(DATA_PATH)

    num_features = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

    cat_features = [
        "gender", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod"
    ]

    X = df[num_features + cat_features]
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\ntrain: {len(X_train)} rows | test: {len(X_test)} rows")

    print("\ntraining random forest (200 trees)...")
    pipeline = build_pipeline(num_features, cat_features)
    pipeline.fit(X_train, y_train)
    print("training complete.")

    acc, auc = evaluate(pipeline, X_test, y_test)

    feature_imp = get_feature_importances(pipeline, num_features, cat_features)

    # save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nmodel saved → {MODEL_PATH}")

    # save feature metadata
    feature_info = {
        "num_features": num_features,
        "cat_features": cat_features,
        "feature_importances": [
            {"feature": f, "importance": round(float(i), 6)}
            for f, i in feature_imp[:20]
        ],
        "accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "churn_rate": round(float(y.mean()), 4)
    }

    with open(FEATURES_PATH, "w") as f:
        json.dump(feature_info, f, indent=2)
    print(f"feature info saved → {FEATURES_PATH}")

    print("\n=== done ===")


if __name__ == "__main__":
    main()