import os
import pandas as pd
import numpy as np
from scipy import stats

os.makedirs("data/processed", exist_ok=True)

def run_eda_and_cleaning(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print(f"Initial Shape: {df.shape}")

    # 1. Missing values & Duplicates
    missing = df.isnull().sum().sum()
    duplicates = df.duplicated().sum()
    print(f"Missing Values: {missing} | Duplicate Rows: {duplicates}")
    df = df.drop_duplicates()

    # 2. Drop Zero-Variance Columns (e.g., EmployeeCount, StandardHours, Over18)
    zero_var_cols = [col for col in df.columns if df[col].nunique() <= 1]
    print(f"Dropping Zero-Variance Columns: {zero_var_cols}")
    df = df.drop(columns=zero_var_cols)

    # 3. Outlier Detection (IQR method on MonthlyIncome)
    Q1 = df["MonthlyIncome"].quantile(0.25)
    Q3 = df["MonthlyIncome"].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df["MonthlyIncome"] < (Q1 - 1.5 * IQR)) | (df["MonthlyIncome"] > (Q3 + 1.5 * IQR))]
    print(f"MonthlyIncome IQR Outliers detected: {len(outliers)} (Retained for tree robustness)")

    # Encode target binary
    df["Attrition_Flag"] = (df["Attrition"] == "Yes").astype(int)

    # 4. Hypothesis Test A: Chi-Square Test (OverTime vs. Attrition)
    contingency_table = pd.crosstab(df["OverTime"], df["Attrition"])
    chi2, p_chi2, dof, _ = stats.chi2_contingency(contingency_table)
    print(f"\n[Chi-Square Test] OverTime vs Attrition: chi2={chi2:.4f}, p-value={p_chi2:.4e}")

    # 5. Hypothesis Test B: Mann-Whitney U Test (MonthlyIncome: Retained vs. Churned)
    # Using Mann-Whitney U because salary distributions are right-skewed
    retained_income = df[df["Attrition_Flag"] == 0]["MonthlyIncome"]
    churned_income = df[df["Attrition_Flag"] == 1]["MonthlyIncome"]
    u_stat, p_mwu = stats.mannwhitneyu(retained_income, churned_income, alternative="two-sided")
    print(f"[Mann-Whitney U] MonthlyIncome (Retained Median: ${retained_income.median():,.0f} vs "
          f"Churned Median: ${churned_income.median():,.0f}): U={u_stat:.1f}, p-value={p_mwu:.4e}")

    df.to_csv("data/processed/cleaned_hr_data.csv", index=False)
    print("\nSaved cleaned dataset to data/processed/cleaned_hr_data.csv")
    return df

if __name__ == "__main__":
    run_eda_and_cleaning("data/WA_Fn-UseC_-HR-Employee-Attrition.csv")