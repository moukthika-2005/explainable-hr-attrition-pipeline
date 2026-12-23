# Explainable Employee Attrition & Retention Copilot

An end-to-end HR People Analytics and Applied AI pipeline built on the IBM HR Analytics dataset `N = 1,470` to statistically validate attrition drivers, segment workforce personas, predict employee flight risk with SHAP explainability, extract exit-interview themes via NLP, and validate structured retention prompts through an automated evaluation harness.

---

## Business Problem & Pipeline Architecture

Employee turnover carries high replacement and onboarding costs, yet traditional HR reporting relies on lagging averages rather than actionable individual risk drivers. This pipeline bridges structured HR tabular analytics with unstructured exit feedback across four modular stages:

```text
[IBM HR Dataset (1,470 x 35)]
       │
       ▼
1. Statistical Audit & Cleaning (src/eda_cleaning.py)
   ├── Drop zero-variance features & verify data integrity
   └── Chi-Square & Mann-Whitney U hypothesis testing
       │
       ▼
2. Unsupervised Workforce Segmentation (src/employee_segmentation.py)
   └── K-Means clustering (Elbow & Silhouette validated) -> 3 Employee Personas
       │
       ▼
3. Imbalanced Attrition Modeling & Explainability (src/attrition_modelling.py)
   ├── Leak-free Stratified 5-Fold CV with SMOTE + F2 threshold tuning
   └── TreeSHAP global & local explanations -> Top 20 High-Risk Employees
       │
       ▼
4. Exit-Interview NLP & Prompt Evaluation Harness (src/exit_interview.py)
   ├── TF-IDF + NMF unsupervised topic extraction (500 exit comments)
   └── Structured JSON prompt builder + deterministic schema/grounding audit
```

---

## Key Analytical Findings & Results

### 1. Statistical Hypothesis Testing (`src/eda_cleaning.py`)
* **Data Hygiene:** Verified zero missing or duplicate records across 1,470 rows, removed 3 zero-variance columns (`EmployeeCount`, `Over18`, `StandardHours`), and flagged 114 upper-tail compensation outliers (retained for tree-model robustness).
* **Overtime Impact (Chi-Square Test):** `χ² = 87.56, p = 8.16 × 10⁻²¹` — Overtime is the strongest categorical driver of employee attrition.
* **Compensation Gap (Mann-Whitney U):** Retained employees earn a median monthly income of **$5,204** compared to **$3,202** for churned employees (`U = 191,600.5, p = 2.95 × 10⁻¹⁴`)—a ~38% median pay gap.

---

### 2. Unsupervised Workforce Personas (`src/employee_segmentation.py`)
Standardized 7 tenure, satisfaction, workload, and compensation features and validated `k = 3` via Inertia (Elbow) and Silhouette analysis (`outputs/figures/kmeans_validation.png`):

| Cluster | Workforce Persona | Avg Age | Tenure | Monthly Income | Job Satisfaction | Attrition Rate |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | **Tenured & Stable** | 47.6 yrs | 14.5 yrs | $14,554 | 2.70 / 4.0 | **8%** |
| **1** | **Mid-Career Satisfied** | 34.8 yrs | 5.5 yrs | $4,820 | 3.52 / 4.0 | **15%** |
| **2** | **Early-Career Flight Risks** | 34.6 yrs | 5.3 yrs | $4,781 | 1.48 / 4.0 | **22%** |

> **Key Insight:** Clusters 1 and 2 have nearly identical age, tenure, and compensation—low job satisfaction (1.48 vs. 3.52) is the primary separator driving attrition from 15% to 22%.

---

### 3. Imbalanced Classification & SHAP Explainability (`src/attrition_modelling.py`)
Because attrition represents ~16% of the workforce, models were evaluated inside leak-free `imblearn` Stratified 5-Fold Cross-Validation pipelines using **Precision, Recall, F1-Score, and ROC-AUC** rather than raw accuracy:

| Model | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (SMOTE)** | 0.370 | **0.709** | **0.486** | **0.821** |
| **Random Forest (SMOTE)** | **0.693** | 0.299 | 0.415 | 0.813 |
| **XGBoost (SMOTE)** | 0.679 | 0.350 | 0.458 | 0.808 |

* **Recall-Oriented Threshold Optimization:** Applied native `scale_pos_weight` and Precision-Recall F2-score threshold tuning on XGBoost to prioritize catching true flight risks over false positives.
* **Local & Global Interpretability:** Generated TreeSHAP summary explanations and exported the **top 20 highest-risk employees** alongside their top three individual SHAP attrition drivers (`data/processed/high_risk_employees.csv`).

![SHAP Summary Plot](outputs/figures/shap_summary.png)

---

### 4. Exit-Interview NLP & Prompt Evaluation Harness (`src/exit_interview.py`)
* **Unsupervised Theme Extraction (TF-IDF + NMF):** Decomposed 500 exit-interview comments into three recurring turnover themes:
  1. *Leadership & Autonomy:* `leadership, ownership, difficult, micromanagement, work`
  2. *Organizational Alignment:* `constant, upper, management, caused, priorities`
  3. *Career Progression & Pay:* `stagnant, transparent, criteria, forced, promotion`
* **Prompt Testing & Guardrail Validation:** Built a structured JSON prompt generator combining each high-risk employee's SHAP drivers with exit-interview context, paired with an automated evaluation harness (`outputs/llm_eval_logs.csv`) verifying **100% JSON schema compliance** and **100% context grounding** across 20 test cases using an offline deterministic inference stub (ready to swap for any live LLM provider).

---

## Repository Structure

```text
HR_People/
├── data/
│   ├── WA_Fn-UseC_-HR-Employee-Attrition.csv   # IBM HR Analytics dataset
│   └── processed/
│       ├── cleaned_hr_data.csv                 # Cleaned dataset post hypothesis testing
│       ├── segmented_hr_data.csv               # Dataset enriched with K-Means personas
│       └── high_risk_employees.csv             # Top 20 flight risks + top 3 SHAP drivers
├── src/
│   ├── eda_cleaning.py                         # Data audit & statistical tests
│   ├── employee_segmentation.py                # K-Means clustering & persona profiling
│   ├── attrition_modelling.py                  # Stratified CV, threshold tuning & SHAP
│   └── exit_interview.py                       # TF-IDF/NMF topics & prompt eval harness
├── outputs/
│   ├── figures/
│   │   ├── kmeans_validation.png               # Elbow & Silhouette validation chart
│   │   └── shap_summary.png                    # Global SHAP feature impact summary
│   └── llm_eval_logs.csv                       # 20-case JSON schema & grounding audit
├── requirements.txt
└── README.md
```

---

## How to Run Locally

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone https://github.com/<your-username>/explainable-hr-attrition-pipeline.git
   cd explainable-hr-attrition-pipeline
   python -m venv venv
   source venv/bin/activate        # Windows Git Bash: source venv/Scripts/activate
   pip install -r requirements.txt
   ```

2. **Place the dataset:**
   Download `WA_Fn-UseC_-HR-Employee-Attrition.csv` from Kaggle and place it in `data/`.

3. **Execute the pipeline in sequence:**
   ```bash
   python src/eda_cleaning.py
   python src/employee_segmentation.py
   python src/attrition_modelling.py
   python src/exit_interview.py
   ```
