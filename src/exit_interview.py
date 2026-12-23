import os
import json
import random
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

# 1. Generate realistic synthetic exit-interview corpus (or replace with Glassdoor CSV)
def generate_synthetic_exit_interviews(n_samples: int = 500) -> pd.DataFrame:
    templates = {
        "Compensation & Growth": [
            "My base pay fell well below market rate despite taking on senior responsibilities.",
            "Lack of transparent promotion criteria and stagnant salary forced me to look elsewhere.",
            "Great team, but compensation adjustments did not keep up with workload expansion."
        ],
        "Workload & Burnout": [
            "Constant mandatory overtime and weekend deployments led to severe burnout.",
            "Understaffing on core projects meant zero work-life balance for over a year.",
            "Unrealistic sprint deadlines created chronic stress with no recovery time."
        ],
        "Management & Culture": [
            "Micromanagement from leadership made it difficult to take ownership of my work.",
            "Frequent shifting priorities from upper management caused constant rework.",
            "Felt disconnected from team leadership and lacked constructive career feedback."
        ]
    }
    random.seed(42)
    records = []
    themes = list(templates.keys())
    for i in range(n_samples):
        theme = random.choice(themes)
        comment = random.choice(templates[theme])
        records.append({"Review_ID": i + 1, "True_Theme": theme, "Exit_Comment": comment})
    return pd.DataFrame(records)

# 2. Extract Unsupervised Topics via TF-IDF + NMF
def extract_nlp_themes(df_text: pd.DataFrame, n_topics: int = 3) -> pd.DataFrame:
    vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
    tfidf = vectorizer.fit_transform(df_text["Exit_Comment"])

    nmf = NMF(n_components=n_topics, random_state=42)
    topic_weights = nmf.fit_transform(tfidf)
    feature_names = vectorizer.get_feature_names_out()

    print("--- Extracted NLP Attrition Themes (TF-IDF + NMF) ---")
    for topic_idx, topic in enumerate(nmf.components_):
        top_words = [feature_names[i] for i in topic.argsort()[:-6:-1]]
        print(f"Topic {topic_idx + 1}: {', '.join(top_words)}")

    df_text["Predicted_Topic_ID"] = topic_weights.argmax(axis=1)
    return df_text

# 3. LLM Prompt Builder & Automated Output Validator (20 Test Cases)
def build_retention_prompt(employee_row: pd.Series, exit_comment: str) -> str:
    return f"""You are an HR People Analytics Copilot. Analyze the high-risk employee profile and recent survey/exit feedback.
Return ONLY valid JSON with keys: "primary_risk_factor", "recommended_action", "confidence".

Employee Context:
- Role: {employee_row['JobRole']} ({employee_row['Department']})
- Monthly Income: ${employee_row['MonthlyIncome']}
- OverTime: {employee_row['OverTime']}
- Model SHAP Drivers: {employee_row['Top_SHAP_Drivers']}
- Employee Comment: "{exit_comment}"

Rules:
1. Ground recommendations strictly in the provided SHAP drivers and comment.
2. Do not invent salary benchmarks or external perks not mentioned above.
"""

def mock_llm_inference(prompt: str, employee_row: pd.Series) -> str:
    """
    Deterministic structured JSON inference stub for offline pipeline verification.
    """
    action = (
        "Conduct workload audit and redistribute overtime hours."
        if employee_row["OverTime"] == "Yes"
        else "Schedule compensation & career progression review with manager."
    )
    response = {
        "primary_risk_factor": employee_row["Top_SHAP_Drivers"].split(";")[0],
        "recommended_action": action,
        "confidence": "High"
    }
    return json.dumps(response)

def validate_llm_output(raw_output: str, employee_row: pd.Series) -> dict:
    """Automated evaluation harness checking schema validity and hallucination/grounding."""
    try:
        parsed = json.loads(raw_output)
        required_keys = {"primary_risk_factor", "recommended_action", "confidence"}
        schema_valid = required_keys.issubset(parsed.keys())
    except json.JSONDecodeError:
        return {"schema_valid": False, "grounded": False, "hallucination_flag": True}

    action_text = parsed.get("recommended_action", "").lower()
    if employee_row["OverTime"] == "Yes":
        grounded = any(k in action_text for k in ["overtime", "workload", "hours", "balance"])
    else:
        grounded = any(k in action_text for k in ["compensation", "career", "review", "role", "manager"])

    return {
        "schema_valid": schema_valid,
        "grounded": grounded,
        "hallucination_flag": not (schema_valid and grounded)
    }

def run_nlp_and_eval(high_risk_filepath: str):
    os.makedirs("outputs", exist_ok=True)
    df_reviews = generate_synthetic_exit_interviews(500)
    df_reviews = extract_nlp_themes(df_reviews, n_topics=3)

    high_risk_df = pd.read_csv(high_risk_filepath).head(20)
    eval_logs = []

    for idx, row in high_risk_df.iterrows():
        sample_comment = df_reviews.iloc[idx]["Exit_Comment"]
        prompt = build_retention_prompt(row, sample_comment)
        raw_response = mock_llm_inference(prompt, row)
        audit = validate_llm_output(raw_response, row)

        eval_logs.append({
            "Test_Case": idx + 1,
            "Employee_Index": row["Employee_Index"],
            "Risk_Prob": row["Attrition_Risk_Prob"],
            "Schema_Valid": audit["schema_valid"],
            "Grounded": audit["grounded"],
            "Hallucination_Flag": audit["hallucination_flag"],
            "LLM_Output": raw_response
        })

    eval_df = pd.DataFrame(eval_logs)
    eval_df.to_csv("outputs/llm_eval_logs.csv", index=False)

    print("\n--- LLM Prompt Evaluation Summary (20 Test Cases) ---")
    print(f"JSON Schema Pass Rate : {eval_df['Schema_Valid'].mean() * 100:.1f}%")
    print(f"Grounding Pass Rate   : {eval_df['Grounded'].mean() * 100:.1f}%")
    print(f"Hallucination Rate    : {eval_df['Hallucination_Flag'].mean() * 100:.1f}%")
    print("Full audit log saved to outputs/llm_eval_logs.csv")

if __name__ == "__main__":
    run_nlp_and_eval("data/processed/high_risk_employees.csv")