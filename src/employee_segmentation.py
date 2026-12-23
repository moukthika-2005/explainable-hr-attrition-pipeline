import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

os.makedirs("outputs/figures", exist_ok=True)

def run_segmentation(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)

    # Select behavioral, tenure, and compensation features
    cluster_features = [
        "Age",
        "MonthlyIncome",
        "YearsAtCompany",
        "JobSatisfaction",
        "WorkLifeBalance",
        "EnvironmentSatisfaction",
        "TotalWorkingYears"
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[cluster_features])

    # Evaluate k = 2 to 7 using Inertia (Elbow) & Silhouette Score
    inertias, silhouettes = [], []
    k_range = range(2, 8)

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))

    # Plot Elbow & Silhouette curves
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(k_range, inertias, "bo-", label="Inertia (Elbow)")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia", color="b")

    ax2 = ax1.twinx()
    ax2.plot(k_range, silhouettes, "rs--", label="Silhouette Score")
    ax2.set_ylabel("Silhouette Score", color="r")
    plt.title("K-Means Validation: Elbow Method & Silhouette Score")
    plt.tight_layout()
    plt.savefig("outputs/figures/kmeans_validation.png", dpi=150)
    plt.close()

    # Fit final segmentation model (e.g., k=3 personas)
    optimal_k = 3
    final_km = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df["Workforce_Cluster"] = final_km.fit_predict(X_scaled)

    # Profile clusters to assign business personas
    profile = df.groupby("Workforce_Cluster")[cluster_features + ["Attrition_Flag"]].mean()
    print("\n--- Workforce Persona Profiles (Cluster Means) ---")
    print(profile.round(2))

    df.to_csv("data/processed/segmented_hr_data.csv", index=False)
    return df

if __name__ == "__main__":
    run_segmentation("data/processed/cleaned_hr_data.csv")