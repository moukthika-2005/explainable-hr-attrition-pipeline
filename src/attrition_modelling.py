import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import precision_recall_curve, classification_report

os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

def run_modeling(filepath: str):
    df = pd.read_csv(filepath)

    # Drop target, raw string target, and identifier
    drop_cols = ["Attrition", "Attrition_Flag", "EmployeeNumber"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df["Attrition_Flag"]

    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "string"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, eval_metric="logloss", random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["precision", "recall", "f1", "roc_auc"]

    print("--- 5-Fold Stratified Cross-Validation Results (with SMOTE) ---")
    for name, clf in models.items():
        # SMOTE inside ImbPipeline prevents validation fold leakage
        pipeline = ImbPipeline(steps=[
            ("prep", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", clf)
        ])
        scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring)
        print(
            f"{name:20s} | Precision: {scores['test_precision'].mean():.3f} | "
            f"Recall: {scores['test_recall'].mean():.3f} | "
            f"F1: {scores['test_f1'].mean():.3f} | "
            f"ROC-AUC: {scores['test_roc_auc'].mean():.3f}"
        )

    # Fit XGBoost on train/test split for SHAP explainability & high-risk employee export
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    neg, pos = np.bincount(y_train)
    scale_weight = neg / pos

    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=42
    )
    xgb_model.fit(X_train_proc, y_train)

    probs = xgb_model.predict_proba(X_test_proc)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    f2_scores = (5 * precisions * recalls) / (4 * precisions + recalls + 1e-8)
    best_thresh = thresholds[np.argmax(f2_scores)]

    print(f"\n[XGBoost Tuned Threshold = {best_thresh:.2f}]")
    print(classification_report(y_test, (probs >= best_thresh).astype(int), digits=3))

    # Compute SHAP values
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test_proc)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_proc, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig("outputs/figures/shap_summary.png", dpi=150)
    plt.close()
    print("Saved SHAP summary plot to outputs/figures/shap_summary.png")

    # Export Top 20 High-Risk Employees with their top 3 SHAP drivers for GenAI module
    top_indices = np.argsort(probs)[::-1][:20]

    high_risk_records = []
    for idx in top_indices:
        row_shap = shap_values[idx]
        top_feat_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        drivers = [
            f"{feature_names[i].split('__')[-1]} (impact: {row_shap[i]:+.2f})"
            for i in top_feat_idx
        ]
        high_risk_records.append({
            "Employee_Index": int(X_test.index[idx]),
            "Attrition_Risk_Prob": round(float(probs[idx]), 3),
            "Department": X_test.iloc[idx]["Department"],
            "JobRole": X_test.iloc[idx]["JobRole"],
            "MonthlyIncome": int(X_test.iloc[idx]["MonthlyIncome"]),
            "OverTime": X_test.iloc[idx]["OverTime"],
            "Top_SHAP_Drivers": "; ".join(drivers)
        })

    pd.DataFrame(high_risk_records).to_csv("data/processed/high_risk_employees.csv", index=False)
    print("Exported top 20 high-risk employees to data/processed/high_risk_employees.csv")

if __name__ == "__main__":
    run_modeling("data/processed/segmented_hr_data.csv")