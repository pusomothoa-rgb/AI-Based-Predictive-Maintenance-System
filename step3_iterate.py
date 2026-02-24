"""
PA0703 — Iterate the Steps for the Next Version
=================================================
Collects feedback from the maintenance team, updates the model
with new data, and tracks performance improvements across versions.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')

CONFIG = {
    "model_path"   : "pm_artifacts/predictive_model.pkl",
    "data_log_path": "pm_artifacts/machine_data_log.csv",
    "version_dir"  : "pm_artifacts/model_versions",
    "feedback_log" : "pm_artifacts/feedback_log.json",
    "version_log"  : "pm_artifacts/version_history.json",
    "random_state" : 42,
}

FEATURE_COLS = [
    "temperature_c", "vibration_mm_s", "pressure_bar",
    "rpm", "current_amp", "runtime_hours", "oil_quality_pct", "noise_db"
]

os.makedirs(CONFIG["version_dir"], exist_ok=True)

# ─────────────────────────────────────────────────────────────
# 1. SIMULATE MAINTENANCE TEAM FEEDBACK
# ─────────────────────────────────────────────────────────────
def collect_feedback():
    """Simulate structured feedback from the maintenance team."""
    print("\n[Iteration] Collecting Maintenance Team Feedback")
    print("─" * 55)

    # Simulated feedback entries
    feedback = [
        {
            "reviewer"   : "Chief Engineer",
            "date"       : datetime.now().isoformat(),
            "machine_id" : 3,
            "issue"      : "Model missed early bearing wear — vibration threshold too high",
            "type"       : "false_negative",
            "priority"   : "HIGH",
            "suggestion" : "Lower vibration alert threshold; add vibration trend feature",
        },
        {
            "reviewer"   : "Floor Supervisor",
            "date"       : datetime.now().isoformat(),
            "machine_id" : 2,
            "issue"      : "Too many false alarms overnight — operators ignoring warnings",
            "type"       : "false_positive",
            "priority"   : "MEDIUM",
            "suggestion" : "Require 3 consecutive high readings before alerting",
        },
        {
            "reviewer"   : "Maintenance Lead",
            "date"       : datetime.now().isoformat(),
            "machine_id" : 5,
            "issue"      : "Oil quality degradation is leading indicator not captured well",
            "type"       : "feature_gap",
            "priority"   : "MEDIUM",
            "suggestion" : "Add oil_change_days_overdue feature; reduce oil sample interval",
        },
        {
            "reviewer"   : "Data Engineer",
            "date"       : datetime.now().isoformat(),
            "machine_id" : None,
            "issue"      : "Seasonal temperature effects causing drift in winter months",
            "type"       : "data_quality",
            "priority"   : "LOW",
            "suggestion" : "Add ambient_temperature_c and season_flag features",
        },
    ]

    for fb in feedback:
        print(f"  [{fb['priority']:6s}] {fb['reviewer']:20s}: {fb['issue'][:55]}")

    with open(CONFIG["feedback_log"], "w") as f:
        json.dump(feedback, f, indent=2)
    print(f"\n  ✓ {len(feedback)} feedback items saved → {CONFIG['feedback_log']}")
    return feedback

# ─────────────────────────────────────────────────────────────
# 2. ENGINEER IMPROVED FEATURES FROM FEEDBACK
# ─────────────────────────────────────────────────────────────
def engineer_v2_features(df):
    """
    Apply improvements based on maintenance team feedback:
    - vibration trend (rate of change)
    - rolling mean vibration (3-reading window)
    - oil degradation score
    - temperature anomaly score
    """
    print("\n[Iteration] Engineering v2 Features from Feedback")
    print("─" * 55)

    df = df.sort_values(["machine_id", "timestamp"]).copy()

    # Feature 1: Vibration trend (rolling delta per machine)
    df["vibration_trend"] = df.groupby("machine_id")["vibration_mm_s"].diff().fillna(0)
    print("  + vibration_trend (rate of change per machine)")

    # Feature 2: Rolling 3-reading mean (reduces false alarms)
    df["vibration_rolling3"] = (
        df.groupby("machine_id")["vibration_mm_s"]
        .transform(lambda x: x.rolling(3, min_periods=1).mean())
    )
    print("  + vibration_rolling3 (3-reading rolling mean)")

    # Feature 3: Oil degradation score (composite)
    df["oil_degradation_score"] = (100 - df["oil_quality_pct"]) * (df["runtime_hours"] / 8760)
    print("  + oil_degradation_score (composite oil health metric)")

    # Feature 4: Temperature anomaly
    temp_mean = df["temperature_c"].mean()
    temp_std  = df["temperature_c"].std()
    df["temp_zscore"] = (df["temperature_c"] - temp_mean) / (temp_std + 1e-9)
    print("  + temp_zscore (temperature anomaly score)")

    v2_features = FEATURE_COLS + [
        "vibration_trend", "vibration_rolling3",
        "oil_degradation_score", "temp_zscore"
    ]
    print(f"\n  Total features: {len(FEATURE_COLS)} (v1) → {len(v2_features)} (v2)")
    return df, v2_features

# ─────────────────────────────────────────────────────────────
# 3. GENERATE NEW TRAINING DATA (simulates 30 days of fresh data)
# ─────────────────────────────────────────────────────────────
def generate_new_data(n=1000):
    np.random.seed(99)
    periods = n
    data = {
        "machine_id"     : np.random.randint(1, 6, periods),
        "temperature_c"  : np.random.normal(76, 11, periods),
        "vibration_mm_s" : np.random.exponential(2.6, periods),
        "pressure_bar"   : np.random.normal(119, 14, periods),
        "rpm"            : np.random.normal(1498, 105, periods),
        "current_amp"    : np.random.normal(22.5, 3.2, periods),
        "runtime_hours"  : np.random.uniform(100, 9000, periods),
        "oil_quality_pct": np.random.uniform(35, 100, periods),
        "noise_db"       : np.random.normal(66, 9, periods),
        "failure_in_24h" : np.zeros(periods, dtype=int),
        "timestamp"      : [(datetime.now() - timedelta(hours=periods - i)).isoformat()
                           for i in range(periods)],
    }
    df = pd.DataFrame(data)
    fail_idx = np.random.choice(periods, size=int(periods * 0.22), replace=False)
    df.loc[fail_idx, "temperature_c"]   += np.random.uniform(20, 55, len(fail_idx))
    df.loc[fail_idx, "vibration_mm_s"]  += np.random.uniform(7, 18, len(fail_idx))
    df.loc[fail_idx, "oil_quality_pct"] -= np.random.uniform(15, 40, len(fail_idx))
    df.loc[fail_idx, "failure_in_24h"]   = 1
    print(f"  Generated {n} new records | Failure rate: {df['failure_in_24h'].mean()*100:.1f}%")
    return df

# ─────────────────────────────────────────────────────────────
# 4. RETRAIN AND COMPARE VERSIONS
# ─────────────────────────────────────────────────────────────
def retrain_and_compare(old_df, new_df, v2_features):
    print("\n[Iteration] Retraining Model (v2)")
    print("─" * 55)

    # Combine old + new data
    combined = pd.concat([old_df, new_df], ignore_index=True)
    combined, _ = engineer_v2_features(combined)

    X = combined[v2_features]
    y = combined["failure_in_24h"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train v2 model with tuned hyperparameters (from feedback)
    v2_model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.06,
            max_depth=5, subsample=0.85, random_state=42
        ))
    ])
    v2_model.fit(X_train, y_train)

    # Evaluate v2
    y_pred_v2 = v2_model.predict(X_test)
    acc_v2 = accuracy_score(y_test, y_pred_v2)
    f1_v2  = f1_score(y_test, y_pred_v2)

    print(f"\n  v2 Test Accuracy: {acc_v2:.4f}")
    print(f"  v2 F1-Score     : {f1_v2:.4f}")
    print(classification_report(y_test, y_pred_v2, target_names=["Normal", "Failure"]))

    # Evaluate v1 on same test set (using common features only)
    v1_model = joblib.load(CONFIG["model_path"])
    X_test_v1 = X_test[FEATURE_COLS]
    acc_v1 = accuracy_score(y_test, v1_model.predict(X_test_v1))
    f1_v1  = f1_score(y_test, v1_model.predict(X_test_v1))

    improvement = (acc_v2 - acc_v1) / acc_v1 * 100
    print(f"\n  VERSION COMPARISON")
    print(f"  {'Metric':<20} {'v1':>10} {'v2':>10} {'Change':>10}")
    print(f"  {'─'*50}")
    print(f"  {'Accuracy':<20} {acc_v1:>10.4f} {acc_v2:>10.4f} {improvement:>+9.1f}%")
    print(f"  {'F1-Score':<20} {f1_v1:>10.4f} {f1_v2:>10.4f}")
    print(f"  {'Features':<20} {len(FEATURE_COLS):>10d} {len(v2_features):>10d}")

    if acc_v2 > acc_v1:
        v2_path = os.path.join(CONFIG["version_dir"], "predictive_model_v2.pkl")
        joblib.dump(v2_model, v2_path)
        # Also update production model
        joblib.dump(v2_model, CONFIG["model_path"])
        print(f"\n  ✅ v2 deployed → {v2_path} (and updated production)")
    else:
        print("\n  ⚠️  v2 not deployed — no improvement detected.")

    # Save version history
    history = []
    if os.path.exists(CONFIG["version_log"]):
        with open(CONFIG["version_log"]) as f:
            history = json.load(f)
    history.append({
        "version"    : "v2",
        "date"       : datetime.now().isoformat(),
        "accuracy"   : acc_v2,
        "f1_score"   : f1_v2,
        "n_features" : len(v2_features),
        "improvements": [fb["suggestion"] for fb in json.load(open(CONFIG["feedback_log"]))],
    })
    with open(CONFIG["version_log"], "w") as f:
        json.dump(history, f, indent=2)

    return v2_model, {"v1": {"accuracy": acc_v1, "f1": f1_v1},
                      "v2": {"accuracy": acc_v2, "f1": f1_v2}}

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  PA0703 — Iterate for Next Version: Feedback-Driven Improvement")
    print("=" * 65)

    # 1. Collect feedback
    feedback = collect_feedback()

    # 2. Load existing data
    old_df = pd.read_csv(CONFIG["data_log_path"])
    print(f"\n  Existing data: {len(old_df):,} records")

    # 3. Generate new data (simulate 30 days of fresh readings)
    print("\n[Iteration] Simulating 30 Days of New Machine Data")
    print("─" * 55)
    new_df = generate_new_data(n=1000)

    # 4. Engineer v2 features
    _, v2_features = engineer_v2_features(old_df.copy())

    # 5. Retrain and compare
    v2_model, comparison = retrain_and_compare(old_df, new_df, v2_features)

    print("\n" + "=" * 65)
    print("  ITERATION COMPLETE")
    print(f"  Accuracy improvement : {(comparison['v2']['accuracy'] - comparison['v1']['accuracy'])*100:+.2f}%")
    print(f"  Feedback items applied: {len(feedback)}")
    print(f"  New features added    : {len(v2_features) - len(FEATURE_COLS)}")
    print("=" * 65)

if __name__ == "__main__":
    main()
